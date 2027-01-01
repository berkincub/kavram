"""Local simulation service for the Kavram desktop laboratory workflow."""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import os
import queue
import socket
import threading
import time
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

logger = logging.getLogger("kavram.lab")

_MAX_EVENTS = 2_000
_EVENTS: deque[dict[str, Any]] = deque(maxlen=_MAX_EVENTS)
_EVENT_LOCK = threading.Condition()
_NEXT_EVENT_ID = 1
_RUNTIME: "LabRuntime | None" = None
_API_PORT = int(os.environ.get("KAVRAM_LAB_API_PORT", "8765"))
_ALLOWED_ORIGINS = {
    "http://127.0.0.1:1420",
    "http://localhost:1420",
    "http://tauri.localhost",
    "https://tauri.localhost",
}


def _publish_event(event_type: str, payload: dict[str, Any]) -> None:
    global _NEXT_EVENT_ID
    with _EVENT_LOCK:
        _EVENTS.append({
            "id": _NEXT_EVENT_ID,
            "type": event_type,
            "timestamp": time.time(),
            "payload": payload,
        })
        _NEXT_EVENT_ID += 1
        _EVENT_LOCK.notify_all()


def _event_after(event_id: int, timeout: float) -> list[dict[str, Any]]:
    with _EVENT_LOCK:
        _EVENT_LOCK.wait_for(
            lambda: any(event["id"] > event_id for event in _EVENTS),
            timeout=timeout,
        )
        return [event for event in _EVENTS if event["id"] > event_id]


def _read_queue(source: str, event_queue: Any, stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            message = event_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        except (EOFError, OSError, ValueError):
            logger.exception("Lab event queue %s stopped unexpectedly", source)
            _publish_event("runtime_error", {"component": source, "message": "Event queue stopped"})
            return

        try:
            if source == "inference" and isinstance(message, tuple):
                event_type, payload = message
                _publish_event(str(event_type), _json_safe(payload))
            elif source == "alerts":
                _publish_event("alert", _alert_payload(message))
        except Exception:
            logger.exception("Could not relay %s event", source)
            _publish_event("runtime_error", {"component": source, "message": "Event could not be relayed"})


def _json_safe(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _alert_payload(packet: Any) -> dict[str, Any]:
    if not hasattr(packet, "to_dict"):
        raise TypeError("Inference alert does not support serialization")
    payload = packet.to_dict()
    payload["simulation_only"] = True
    payload["physical_action_enabled"] = False
    return payload


class ExplainRequest(BaseModel):
    event_id: int


def _check_local_request(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin not in _ALLOWED_ORIGINS:
        raise HTTPException(status_code=403, detail="Origin is not allowed")

    if request.headers.get("host") not in {
        f"127.0.0.1:{_API_PORT}",
        f"localhost:{_API_PORT}",
    }:
        raise HTTPException(status_code=403, detail="Local requests only")


def _event_cursor(request: Request, after: int) -> int:
    try:
        return max(0, after, int(request.headers.get("last-event-id", "0")))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid Last-Event-ID header") from exc


class LabRuntime:
    def __init__(self) -> None:
        self.context = multiprocessing.get_context("spawn")
        self.stop_event = self.context.Event()
        self.friday_queue = self.context.Queue(maxsize=500)
        self.app_queue = self.context.Queue(maxsize=2_000)
        self.validation_queue = self.context.Queue(maxsize=2_000)
        self.command_queue = self.context.Queue(maxsize=100)
        self.processes: list[multiprocessing.Process] = []
        self.reader_stop = threading.Event()
        self.readers: list[threading.Thread] = []
        self.shutdown_lock = threading.Lock()
        self.stopped = False
        self.mqtt_port = int(os.environ.get("KAVRAM_MQTT_PORT", "1883"))

    def start(self) -> None:
        from kavram.core.config import mas_cfg
        from kavram.defender.backend.db import initialize_schema, set_system_flag

        if mas_cfg.mocker.mqtt_broker not in {"127.0.0.1", "localhost", "::1"}:
            raise RuntimeError("Laboratory simulation requires a loopback MQTT broker")
        mas_cfg.acps_v5.sim_mode = True
        mas_cfg.app.safe_mode = True
        initialize_schema()
        set_system_flag("safe_mode", 1)
        self._prepare_demo_topology()

        from kavram.inference.engine import run_inference_engine
        from kavram.simulator.mocker_process import run_adversarial_simulator

        targets = [
            ("KavramInference", run_inference_engine, (
                self.friday_queue,
                self.app_queue,
                self.validation_queue,
                self.command_queue,
                self.stop_event,
                False,
            )),
            ("KavramSimulator", run_adversarial_simulator, (self.stop_event,)),
        ]
        for name, target, args in targets:
            process = self.context.Process(name=name, target=target, args=args, daemon=True)
            process.start()
            self.processes.append(process)

        for source, event_queue in (
            ("inference", self.app_queue),
            ("alerts", self.friday_queue),
        ):
            reader = threading.Thread(
                target=_read_queue,
                args=(source, event_queue, self.reader_stop),
                name=f"Kavram-{source}-events",
                daemon=True,
            )
            reader.start()
            self.readers.append(reader)

    @staticmethod
    def _prepare_demo_topology() -> None:
        import numpy as np

        from kavram.core.config import SESSION_OUTPUTS_DIR, mas_cfg

        node_ids = [f"SPACE_{index:03d}" for index in range(mas_cfg.mocker.node_count)]
        adjacency = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
        for index in range(len(node_ids) - 1):
            adjacency[index, index + 1] = 1.0
            adjacency[index + 1, index] = 1.0

        SESSION_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        (SESSION_OUTPUTS_DIR / "mapped_nodes.json").write_text(
            json.dumps(node_ids),
            encoding="utf-8",
        )
        np.save(SESSION_OUTPUTS_DIR / "adjacency_matrix.npy", adjacency)
        np.save(
            SESSION_OUTPUTS_DIR / "node_features.npy",
            np.zeros((len(node_ids), 64), dtype=np.float32),
        )

    def status(self) -> dict[str, Any]:
        broker_connected = False
        try:
            with socket.create_connection(("127.0.0.1", self.mqtt_port), timeout=0.25):
                broker_connected = True
        except OSError:
            pass
        return {
            "mode": "simulation",
            "safe_mode": True,
            "physical_action_enabled": False,
            "mqtt": "connected" if broker_connected else "disconnected",
            "inference": "running" if self.processes and self.processes[0].is_alive() else "stopped",
            "simulator": "running" if len(self.processes) > 1 and self.processes[1].is_alive() else "stopped",
        }

    def stop(self) -> None:
        with self.shutdown_lock:
            if self.stopped:
                return
            self.stopped = True
        self.stop_event.set()
        for process in self.processes:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        self.reader_stop.set()
        for event_queue in (
            self.friday_queue,
            self.app_queue,
            self.validation_queue,
            self.command_queue,
        ):
            event_queue.close()
            event_queue.join_thread()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _RUNTIME
    _RUNTIME = LabRuntime()
    try:
        _RUNTIME.start()
    except Exception:
        _RUNTIME.stop()
        _RUNTIME = None
        logger.exception("Could not start the Kavram laboratory runtime")
        raise
    try:
        yield
    finally:
        _RUNTIME.stop()
        _RUNTIME = None


app = FastAPI(
    title="Kavram Local Laboratory Service",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(_ALLOWED_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/lab/health")
async def lab_health(request: Request) -> JSONResponse:
    _check_local_request(request)
    if _RUNTIME is None:
        raise HTTPException(status_code=503, detail="Laboratory runtime is not running")
    return JSONResponse(_RUNTIME.status())


async def _event_stream(request: Request, after: int):
    cursor = _event_cursor(request, after)
    while not await request.is_disconnected():
        events = await asyncio.to_thread(_event_after, cursor, 10.0)
        if not events:
            yield {"event": "heartbeat", "data": "{}"}
            continue
        for event in events:
            cursor = event["id"]
            yield {
                "id": str(cursor),
                "event": event["type"],
                "data": json.dumps(event, ensure_ascii=False),
            }


@app.get("/api/lab/events")
async def lab_events(request: Request, after: int = 0) -> EventSourceResponse:
    _check_local_request(request)
    return EventSourceResponse(_event_stream(request, after))


@app.post("/api/lab/explain")
async def explain_alert(request: Request, body: ExplainRequest) -> dict[str, str]:
    _check_local_request(request)
    with _EVENT_LOCK:
        event = next(
            (candidate for candidate in _EVENTS if candidate["id"] == body.event_id),
            None,
        )
    if event is None or event["type"] != "alert":
        raise HTTPException(status_code=404, detail="Alert is no longer available")

    payload = event["payload"]
    prompt = (
        "Explain this simulated facility alert to an engineering operator in three "
        "concise sentences. Use only the supplied measurements and fields. Separate "
        "observations from possible interpretations, state uncertainty, and suggest "
        "verification steps. Do not diagnose a real fault, claim a physical action "
        "occurred, or issue control instructions.\n\n"
        f"Alert data: {json.dumps(payload, ensure_ascii=False)}"
    )
    try:
        request_body = json.dumps({
            "model": "qwen2.5:7b",
            "prompt": prompt,
            "stream": False,
        }).encode("utf-8")
        response = await asyncio.to_thread(
            urllib.request.urlopen,
            urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=request_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            ),
            timeout=45,
        )
        with response:
            summary = json.loads(response.read()).get("response")
    except Exception as exc:
        logger.warning("Local Ollama explanation failed: %s", exc)
        raise HTTPException(status_code=503, detail="Local Ollama is unavailable") from exc

    if not isinstance(summary, str) or not summary.strip():
        raise HTTPException(status_code=502, detail="Local Ollama returned no explanation")
    return {"explanation": summary.strip()}


@app.post("/api/lab/shutdown")
async def shutdown_lab(request: Request) -> dict[str, bool]:
    _check_local_request(request)
    if _RUNTIME is not None:
        await asyncio.to_thread(_RUNTIME.stop)
    server = getattr(request.app.state, "uvicorn_server", None)
    if server is not None:
        server.should_exit = True
    return {"stopping": True}


def main() -> None:
    import uvicorn

    multiprocessing.freeze_support()
    server = uvicorn.Server(uvicorn.Config(
        app,
        host="127.0.0.1",
        port=_API_PORT,
        log_level="warning",
    ))
    app.state.uvicorn_server = server
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
