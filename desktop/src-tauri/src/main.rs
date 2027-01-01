#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

#[tauri::command]
async fn ollama_recap(prompt: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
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
            .read_to_end(&mut response)
            .map_err(|error| format!("Could not read local Ollama response: {error}"))?;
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
        .invoke_handler(tauri::generate_handler![ollama_recap])
        .run(tauri::generate_context!())
        .expect("failed to start Kavram");
}
