#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;
use tauri::{AppHandle, Manager, State, WindowEvent};

const MAX_PROMPT_BYTES: usize = 16 * 1024;
const MAX_RESPONSE_BYTES: usize = 64 * 1024;

struct LabSession {
    broker: Child,
    service: Child,
    api_port: u16,
}

impl LabSession {
    fn stop(&mut self) {
        request_service_shutdown(self.api_port);
        for _ in 0..50 {
            if self.service.try_wait().ok().flatten().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        stop_child(&mut self.service);
        stop_child(&mut self.broker);
    }
}

#[derive(Default)]
struct LabProcessState(Mutex<Option<LabSession>>);

impl LabProcessState {
    fn stop(&self) -> Result<(), String> {
        let mut session = self
            .0
            .lock()
            .map_err(|_| "Laboratory process state is unavailable".to_string())?;
        if let Some(mut session) = session.take() {
            session.stop();
        }
        Ok(())
    }
}

fn stop_child(child: &mut Child) {
    if child.try_wait().ok().flatten().is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn request_service_shutdown(port: u16) {
    let Ok(mut stream) = TcpStream::connect_timeout(
        &(Ipv4Addr::LOCALHOST, port).into(),
        Duration::from_millis(500),
    ) else {
        return;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    let _ = write!(
        stream,
        "POST /api/lab/shutdown HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://tauri.localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    let mut response = [0u8; 256];
    let _ = stream.read(&mut response);
}

fn free_loopback_ports() -> Result<(u16, u16), String> {
    let mqtt_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|error| format!("Could not reserve an MQTT port: {error}"))?;
    let api_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|error| format!("Could not reserve a local service port: {error}"))?;
    let mqtt_port = mqtt_listener
        .local_addr()
        .map_err(|error| format!("Could not read the MQTT port: {error}"))?
        .port();
    let api_port = api_listener
        .local_addr()
        .map_err(|error| format!("Could not read the local service port: {error}"))?
        .port();
    Ok((mqtt_port, api_port))
}

fn open_log(path: &Path) -> Result<std::fs::File, String> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| format!("Could not open laboratory log {}: {error}", path.display()))
}

fn lab_source_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../src")
}

fn runtime_command(app: &AppHandle) -> Result<(Command, PathBuf, PathBuf), String> {
    #[cfg(debug_assertions)]
    {
        let python = std::env::var_os("KAVRAM_PYTHON").unwrap_or_else(|| "python".into());
        let mut command = Command::new(python);
        command.args(["-m", "kavram.lab_service"]);
        command.env("PYTHONPATH", lab_source_root());
        let broker = std::env::var_os("KAVRAM_MOSQUITTO")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("mosquitto"));
        Ok((command, broker, lab_source_root()))
    }

    #[cfg(not(debug_assertions))]
    {
        let resources = app
            .path()
            .resource_dir()
            .map_err(|error| format!("Could not locate bundled laboratory resources: {error}"))?
            .join("resources/lab");
        let python = resources.join("python/python.exe");
        let broker = resources.join("mosquitto/mosquitto.exe");
        let mut command = Command::new(&python);
        command.args(["-m", "kavram.lab_service"]);
        command.env("PYTHONPATH", resources.join("app/src"));
        Ok((command, broker, resources.join("app/src")))
    }
}

fn start_lab_processes(app: &AppHandle) -> Result<LabSession, String> {
    let data_dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not locate Kavram data directory: {error}"))?;
    let log_dir = data_dir.join("logs");
    fs::create_dir_all(&log_dir)
        .map_err(|error| format!("Could not create Kavram data directory: {error}"))?;

    let (mqtt_port, api_port) = free_loopback_ports()?;
    let broker_log = open_log(&log_dir.join("mosquitto.log"))?;
    let broker_error_log = broker_log
        .try_clone()
        .map_err(|error| format!("Could not prepare MQTT broker logging: {error}"))?;
    let service_stdout = open_log(&log_dir.join("lab-service.log"))?;
    let service_stderr = service_stdout
        .try_clone()
        .map_err(|error| format!("Could not prepare Python service logging: {error}"))?;
    let broker_config = data_dir.join("mosquitto-lab.conf");
    fs::write(
        &broker_config,
        format!("listener {mqtt_port} 127.0.0.1\nallow_anonymous true\npersistence false\n"),
    )
    .map_err(|error| format!("Could not write local MQTT configuration: {error}"))?;

    let (mut service_command, broker_path, runtime_root) = runtime_command(app)?;
    let mut broker_command = Command::new(broker_path);
    broker_command
        .arg("-c")
        .arg(&broker_config)
        .current_dir(&data_dir)
        .stdout(Stdio::from(broker_log))
        .stderr(Stdio::from(broker_error_log));
    let mut broker = broker_command
        .spawn()
        .map_err(|error| format!("Could not start bundled MQTT broker: {error}"))?;

    let broker_ready = (0..50).any(|_| {
        if TcpStream::connect((Ipv4Addr::LOCALHOST, mqtt_port)).is_ok() {
            true
        } else if broker.try_wait().ok().flatten().is_some() {
            false
        } else {
            thread::sleep(Duration::from_millis(100));
            false
        }
    });
    if !broker_ready {
        stop_child(&mut broker);
        return Err("Local MQTT broker did not start; see mosquitto.log".to_string());
    }

    service_command
        .env("KAVRAM_LAB_API_PORT", api_port.to_string())
        .env("KAVRAM_MQTT_PORT", mqtt_port.to_string())
        .env("KAVRAM_DATA_DIR", &data_dir)
        .env("KAVRAM_DB_PATH", data_dir.join("facility.db"))
        .env("KAVRAM_OUTPUTS_DIR", data_dir.join("outputs"))
        .env("KAVRAM_LOGS_DIR", &log_dir)
        .env(
            "KAVRAM_MODELS_DIR",
            runtime_root.join("kavram/defender/models/checkpoints"),
        )
        .env("SAFE_MODE", "true")
        .current_dir(&data_dir)
        .stdout(Stdio::from(service_stdout))
        .stderr(Stdio::from(service_stderr));

    let service = match service_command.spawn() {
        Ok(service) => service,
        Err(error) => {
            stop_child(&mut broker);
            return Err(format!(
                "Could not start the bundled Python service: {error}"
            ));
        }
    };

    Ok(LabSession {
        broker,
        service,
        api_port,
    })
}

#[tauri::command]
fn start_lab(app: AppHandle, state: State<'_, LabProcessState>) -> Result<String, String> {
    let mut current = state
        .0
        .lock()
        .map_err(|_| "Laboratory process state is unavailable".to_string())?;
    if let Some(session) = current.as_mut() {
        let broker_running = session.broker.try_wait().ok().flatten().is_none();
        let service_running = session.service.try_wait().ok().flatten().is_none();
        if broker_running && service_running {
            return Ok(format!("http://127.0.0.1:{}", session.api_port));
        }
        session.stop();
        *current = None;
    }

    let session = start_lab_processes(&app)?;
    let api_url = format!("http://127.0.0.1:{}", session.api_port);
    *current = Some(session);
    Ok(api_url)
}

#[tauri::command]
fn stop_lab(state: State<'_, LabProcessState>) -> Result<(), String> {
    state.stop()
}

#[tauri::command]
async fn ollama_recap(prompt: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        if prompt.len() > MAX_PROMPT_BYTES {
            return Err("Local summary prompt exceeds the size limit".to_string());
        }
        let address = ("127.0.0.1", 11434)
            .to_socket_addrs()
            .map_err(|error| format!("Cannot resolve local Ollama: {error}"))?
            .next()
            .ok_or_else(|| "Local Ollama address is unavailable".to_string())?;
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(3))
            .map_err(|error| format!("Local Ollama is not reachable: {error}"))?;
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .map_err(|error| format!("Could not configure Ollama connection: {error}"))?;
        stream
            .set_write_timeout(Some(Duration::from_secs(10)))
            .map_err(|error| format!("Could not configure Ollama connection: {error}"))?;

        let request_body = serde_json::to_vec(&serde_json::json!({
            "model": "qwen2.5:7b",
            "prompt": prompt,
            "stream": false
        }))
        .map_err(|error| format!("Could not encode Ollama request: {error}"))?;
        write!(
            stream,
            "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            request_body.len()
        )
        .and_then(|_| stream.write_all(&request_body))
        .map_err(|error| format!("Could not send request to local Ollama: {error}"))?;

        let mut response = Vec::new();
        stream
            .take((MAX_RESPONSE_BYTES + 1) as u64)
            .read_to_end(&mut response)
            .map_err(|error| format!("Could not read local Ollama response: {error}"))?;
        if response.len() > MAX_RESPONSE_BYTES {
            return Err("Local Ollama response exceeds the size limit".to_string());
        }
        let separator = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .ok_or_else(|| "Local Ollama returned an invalid HTTP response".to_string())?;
        let headers = std::str::from_utf8(&response[..separator])
            .map_err(|_| "Local Ollama returned invalid response headers".to_string())?;
        if !headers.lines().next().unwrap_or_default().contains(" 200 ") {
            return Err(format!("Local Ollama request failed: {}", headers.lines().next().unwrap_or_default()));
        }
        let body = &response[separator + 4..];
        let decoded: serde_json::Value = serde_json::from_slice(body)
            .map_err(|error| format!("Could not decode local Ollama response: {error}"))?;
        decoded
            .get("response")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
            .ok_or_else(|| "Local Ollama returned no summary".to_string())
    })
    .await
    .map_err(|error| format!("Local Ollama task failed: {error}"))?
}

fn main() {
    tauri::Builder::default()
        .manage(LabProcessState::default())
        .invoke_handler(tauri::generate_handler![ollama_recap, start_lab, stop_lab])
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::CloseRequested { .. }) {
                let _ = window.state::<LabProcessState>().stop();
            }
        })
        .run(tauri::generate_context!())
        .expect("failed to start Kavram");
}
