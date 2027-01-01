import asyncio
import json
import logging
import os
import sqlite3
import secrets
from datetime import datetime
from pathlib import Path
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from kavram.core.config import mas_cfg, mqtt_actuation_allowed

ROOT_DIR = Path(__file__).parent.parent

from kavram.defender.backend.db import (
    DB_PATH,
    get_connection,
    append_audit_log,
    get_audit_logs,
    resolve_safe_mode,
    set_system_flag,
)

logging.basicConfig(level=logging.INFO, format="[PULSE API] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="PULSE Cyber-Physical Command Center")

app.add_middleware(
    CORSMiddleware,
    allow_origins=mas_cfg.app.frontend_hosts,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared injection state for manual scenario control
_active_injections: dict = {}

# Shared lockout registry for Alarm Suppression (Debounce)
_lockout_registry: dict = {}


def require_operator_auth(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    configured_token = mas_cfg.app.api_bearer_token
    if not configured_token:
        raise HTTPException(status_code=503, detail="API bearer authentication is not configured")

    origin = request.headers.get("origin")
    if origin and origin not in mas_cfg.app.frontend_hosts:
        raise HTTPException(status_code=403, detail="Origin is not allowed")

    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token, configured_token):
        raise HTTPException(status_code=401, detail="Invalid API bearer token")


def _mqtt_actuation_allowed(broker_host: str) -> bool:
    return mqtt_actuation_allowed(broker_host)

# Optional: Ensure static directory exists
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    return HTMLResponse(content="<h1>PULSE Initializing...</h1><p>index.html not found.</p>", status_code=404)


@app.get("/api/health")
async def system_health():
    """Phase 0: System Readiness Check"""
    health_status = {
        "database": "FAILED",
        "ollama": "FAILED"
    }
    
    # 1. Check Database
    try:
        conn = get_connection()
        row = conn.execute("SELECT 1").fetchone()
        if row:
            health_status["database"] = "OK"
    except Exception:
        import sys
        import traceback
        sys.stderr.write("\033[91m")
        traceback.print_exc()
        sys.stderr.write("\033[0m")
        
    # 2. Check Ollama
    import httpx
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            res = await client.get("http://localhost:11434")
            if res.status_code == 200:
                health_status["ollama"] = "OK"
    except httpx.ConnectError:
        health_status["ollama"] = "FAILED"
    except Exception:
        health_status["ollama"] = "FAILED"
        
    return JSONResponse(content=health_status)


# --- REST API Endpoints ---

@app.get("/api/spaces")
async def get_spaces():
    """Retrieve all spaces/nodes from the database."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM spaces ORDER BY floor, name").fetchall()
    return JSONResponse(content=[dict(r) for r in rows])

@app.get("/api/edges")
async def get_edges():
    """Retrieve all edges (adjacencies) between spaces."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM space_edges").fetchall()
    return JSONResponse(content=[dict(r) for r in rows])

@app.get("/api/tickets")
async def get_tickets():
    """Retrieve all maintenance tickets."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM maintenance_tickets ORDER BY created_at DESC LIMIT 100").fetchall()
    return JSONResponse(content=[dict(r) for r in rows])

@app.post("/api/tickets/{ticket_ref}/action")
async def handle_ticket_action(
    ticket_ref: str,
    request: Request,
    _: None = Depends(require_operator_auth),
):
    """Handle ticket actions: APPROVE, VETO, OVERRIDE with Cognitive Friction."""
    conn = get_connection()
    body = await request.json()
    action = body.get("action", "APPROVE").upper()
    node_id = body.get("node_id", "")
    if action not in ("APPROVE", "VETO", "OVERRIDE"):
        return JSONResponse(status_code=400, content={"error": "Invalid ticket action"})
    
    resolved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 2. Add to Lockout Registry (Alarm Suppression)
    import time
    if node_id:
        _lockout_registry[node_id] = time.time() + 30.0 # 30 seconds lockout
        
    # 3. Update DB
    new_status = 'RESOLVED' if action in ['APPROVE', 'OVERRIDE'] else 'VETOED'
    with conn:
        conn.execute("""
            UPDATE maintenance_tickets 
            SET status = ?, resolved_at = ?, updated_at = ?
            WHERE ticket_ref = ?
        """, (new_status, resolved_at, resolved_at, ticket_ref))
        
    # 4. Tamper-evident chained audit trail
    details = f"Authorized operator performed {action}."
    try:
        append_audit_log(action, ticket_ref, node_id, details)
    except Exception as e:
        logger.error(f"Failed to append audit log: {e}")
    
    return JSONResponse(content={"status": "success", "ticket_ref": ticket_ref, "action": action, "lockout_applied": bool(node_id)})

@app.get("/api/audit_logs")
async def fetch_audit_logs():
    try:
        logs = get_audit_logs(20)
        return JSONResponse(content=logs)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/api/latest_report")
async def get_latest_report():
    try:
        import csv
        csv_path = mas_cfg.semantic_governor.powerbi_csv_path
        if not csv_path.exists():
            return JSONResponse(content={})
        
        last_row = None
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                last_row = row
        
        if not last_row:
            return JSONResponse(content={})
            
        return JSONResponse(content={
            "timestamp": last_row.get("Timestamp", ""),
            "threat_vector": last_row.get("Threat_Vector", ""),
            "severity": last_row.get("Severity_Max", ""),
            "impact_magnitude": last_row.get("Impact_Magnitude", ""),
            "severity_entropy": last_row.get("severity_entropy", ""),
            "kg_growth_rate": last_row.get("kg_growth_rate", ""),
            "physics_locked": last_row.get("physics_locked", ""),
            "llm_narrative": last_row.get("LLM_Narrative_Preview", "")
        })
    except Exception as e:
        print(f"Error fetching latest report: {e}")
        return JSONResponse(content={})

@app.post("/api/chat")
async def chat(req: Request):
    body = await req.json()
    prompt = body.get("prompt", "")
    
    # Build context from current system state
    from backend.db import get_all_tickets, get_anomaly_scores_db
    try:
        tickets = get_all_tickets()
        open_tickets = [t for t in tickets if t['status'] == 'OPEN']
        scores = get_anomaly_scores_db(top_n=5)
        
        context_lines = []
        if open_tickets:
            context_lines.append(f"OPEN TICKETS ({len(open_tickets)} active):")
            for t in open_tickets[:3]:
                context_lines.append(f"  - {t['ticket_ref']}: {t['title']} (severity: {t['severity']})")
        if scores:
            context_lines.append("TOP ANOMALY SCORES:")
            for s in scores[:3]:
                context_lines.append(f"  - Node {s['node_id'][:8]}: score={s['avg_score']:.2f}")
        
        system_context = "\n".join(context_lines) if context_lines else "All systems nominal."
    except Exception:
        system_context = "System context unavailable."
    
    system_prompt = f"""You are PULSE, an AI facility management assistant for a smart building cyber-physical system. You monitor sensors, anomalies, and maintenance tickets in real-time. You speak concisely and professionally like a command center AI. Always refer to yourself as PULSE.

CRITICAL INSTRUCTION:
Always include a 'COUNTERFACTUAL:' section at the end of your response predicting what happens if the current open anomalies are ignored for the next 120 seconds.

CURRENT SYSTEM STATE:
{system_context}"""
    
    try:
        import httpx
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "qwen2.5:1.5b",
                    "prompt": prompt,
                    "system": system_prompt,
                    "stream": False
                }
            )
            data = response.json()
            return {"response": data.get("response", "[PULSE] No response from model.")}
    except httpx.ConnectError:
        return {"response": "[PULSE] Ollama not reachable. Start Ollama with: ollama serve"}
    except Exception as e:
        return {"response": f"[PULSE] Error: {str(e)}"}


# --- Anomaly Injection Endpoints ---

@app.post("/api/inject")
async def inject_anomaly(
    req: Request,
    _: None = Depends(require_operator_auth),
):
    body = await req.json()
    node_id = body.get("node_id")
    anomaly_type = body.get("anomaly_type", "sensor_fault")
    severity = float(body.get("severity", 0.9))
    duration = int(body.get("duration", 60))  # seconds
    
    import time
    _active_injections[node_id] = {
        "type": anomaly_type,
        "severity": severity,
        "expires_at": time.time() + duration
    }
    return {"status": "ok", "message": f"Injection active on {node_id} for {duration}s"}

@app.post("/api/manual_inject")
async def manual_inject(
    req: Request,
    _: None = Depends(require_operator_auth),
):
    try:
        body = await req.json()
        import json
        import paho.mqtt.publish as publish

        broker_host = mas_cfg.mocker.mqtt_broker
        if not _mqtt_actuation_allowed(broker_host):
            return JSONResponse(status_code=503, content={"error": "MQTT actuation boundary denied the publish"})

        publish_options = {}
        if mas_cfg.app.mqtt_username:
            publish_options["auth"] = {
                "username": mas_cfg.app.mqtt_username,
                "password": mas_cfg.app.mqtt_password,
            }
        if mas_cfg.app.mqtt_tls_enabled:
            publish_options["tls"] = {}
        publish.single(
            "facility/manual_inject",
            json.dumps(body),
            hostname=broker_host,
            port=mas_cfg.mocker.mqtt_port,
            **publish_options,
        )
        return {"status": "ok", "message": "Manual injection sent to Mocker."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.delete("/api/inject/{node_id}")
async def clear_injection(
    node_id: str,
    _: None = Depends(require_operator_auth),
):
    _active_injections.pop(node_id, None)
    return {"status": "ok"}

@app.get("/api/inject")
async def get_injections():
    import time
    now = time.time()
    # clean expired
    expired = [k for k, v in _active_injections.items() if v['expires_at'] < now]
    for k in expired:
        del _active_injections[k]
    return _active_injections

@app.get("/api/lockout")
async def get_lockout_registry():
    import time
    now = time.time()
    expired = [k for k, v in _lockout_registry.items() if v < now]
    for k in expired:
        del _lockout_registry[k]
    return _lockout_registry


@app.post("/api/safe_mode")
async def set_safe_mode(
    request: Request,
    _: None = Depends(require_operator_auth),
):
    body = await request.json()
    active = body.get("active")
    if not isinstance(active, bool):
        return JSONResponse(status_code=400, content={"error": "active must be a boolean"})

    if not active:
        if not _mqtt_actuation_allowed(mas_cfg.mocker.mqtt_broker):
            return JSONResponse(
                status_code=503,
                content={"error": "Safe mode cannot be disabled: MQTT actuation boundary denied"},
            )

    set_system_flag("safe_mode", 1 if active else 0)
    return JSONResponse(content={"status": "ok", "safe_mode": active})


@app.post("/api/max_pressure")
async def execute_max_pressure(
    request: Request,
    _: None = Depends(require_operator_auth),
):
    """Phase 3: Maximum Pressure Protocol Execution"""
    body = await request.json()
    if body.get("confirmation") != "CONFIRM_MAXIMUM_PRESSURE":
        return JSONResponse(status_code=400, content={"error": "Explicit HITL confirmation required"})

    from kavram.defender.backend.db import get_connection, append_audit_log, get_all_spaces
    import time
    
    conn = get_connection()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 1. Hard Override all open tickets
    with conn:
        conn.execute("""
            UPDATE maintenance_tickets
            SET status = 'OVERRIDDEN', resolved_at = ?, updated_at = ?
            WHERE status = 'OPEN'
        """, (now, now))
        
    # 2. Alarm Suppression (Debounce all nodes for 300 seconds)
    spaces = get_all_spaces()
    lockout_until = time.time() + 300.0
    for space in spaces:
        _lockout_registry[space['global_id']] = lockout_until
        
    # 3. Clear all active manual injections
    _active_injections.clear()
    
    # 4. Tamper-evident chained audit log
    try:
        append_audit_log("MAXIMUM_PRESSURE_ACTIVATED", details="Operator executed Maximum Pressure Protocol. Hard override applied to all active tickets and nodes suppressed.")
    except Exception as e:
        logger.error(f"Failed to append max pressure audit log: {e}")
        
    # 5. Incident Report generation (simulated as writing to a text file)
    try:
        report_path = ROOT_DIR / "outputs" / f"incident_report_{int(time.time())}.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=== MAXIMUM PRESSURE INCIDENT REPORT ===\n")
            f.write(f"Timestamp: {now}\n")
            f.write("Action: MAXIMUM PRESSURE PROTOCOL EXECUTED\n")
            f.write("Status: All tickets overridden, sensors suppressed.\n")
    except Exception:
        import sys
        import traceback
        sys.stderr.write("\033[91m")
        traceback.print_exc()
        sys.stderr.write("\033[0m")
        
    return JSONResponse(content={"status": "success", "message": "Maximum Pressure Protocol Activated."})

# --- Server-Sent Events (SSE) Stream ---

async def event_generator(request: Request) -> AsyncGenerator[dict, None]:
    """
    Polls the SQLite database for new sensor readings and tickets.
    Yields them as SSE events to connected clients.
    """
    last_reading_id = 0
    last_ticket_id = 0
    
    # Initialize high-water marks
    conn = get_connection()
    row = conn.execute("SELECT MAX(id) FROM sensor_readings").fetchone()
    if row and row[0]:
        last_reading_id = row[0]
        
    row = conn.execute("SELECT MAX(id) FROM maintenance_tickets").fetchone()
    if row and row[0]:
        last_ticket_id = row[0]
        
    logger.info(f"SSE Client Connected. Tracking readings > {last_reading_id}, tickets > {last_ticket_id}")

    while True:
        if await request.is_disconnected():
            logger.info("SSE Client Disconnected.")
            break

        conn = get_connection()
        
        # Check for new sensor readings
        readings = conn.execute(
            "SELECT * FROM sensor_readings WHERE id > ? ORDER BY id ASC LIMIT 50", 
            (last_reading_id,)
        ).fetchall()
        
        for r in readings:
            last_reading_id = max(last_reading_id, r["id"])
            yield {
                "event": "sensor_update",
                "data": json.dumps(dict(r))
            }
            
        # Check for new tickets (Critical Alerts)
        tickets = conn.execute(
            "SELECT * FROM maintenance_tickets WHERE id > ? ORDER BY id ASC LIMIT 10", 
            (last_ticket_id,)
        ).fetchall()
        
        for t in tickets:
            last_ticket_id = max(last_ticket_id, t["id"])
            yield {
                "event": "critical_alert",
                "data": json.dumps(dict(t))
            }

        # Calculate FPI (Facility Pressure Index)
        import math
        fpi_scores = conn.execute("""
            SELECT s.name as space_name, r.anomaly_score
            FROM spaces s
            JOIN (
                SELECT node_id, MAX(timestamp) as max_ts, anomaly_score
                FROM sensor_readings
                GROUP BY node_id
            ) r ON s.global_id = r.node_id
        """).fetchall()
        
        if fpi_scores:
            sum_pw = 0.0
            sum_w = 0.0
            avg_z = 0.0
            for row in fpi_scores:
                score = row["anomaly_score"] or 0.0
                name = (row["space_name"] or "").upper()
                
                # Determine weight
                if "HVAC" in name: w = 1.5
                elif "STRUCT" in name or "LEVEL" in name: w = 2.0
                else: w = 1.0
                
                # Rayleigh CDF: P_anomaly = 1 - e^(-Z^2/2)
                z = score * 3.0
                p_anomaly = 1.0 - math.exp(-(z**2) / 2.0)
                
                sum_pw += p_anomaly * w
                sum_w += w
                avg_z += z
                
            fpi = sum_pw / sum_w if sum_w > 0 else 0.0
            avg_z = avg_z / len(fpi_scores) if fpi_scores else 0.0
            
            yield {
                "event": "fpi_update",
                "data": json.dumps({"fpi": round(fpi, 4), "z_avg": round(avg_z, 2)})
            }

        # Sleep before next poll to avoid pegging the CPU
        await asyncio.sleep(1.0)


@app.get("/api/events")
async def sse_events(request: Request):
    """SSE endpoint for real-time telemetry."""
    return EventSourceResponse(event_generator(request))

if __name__ == "__main__":
    import uvicorn
    # When running standalone
    uvicorn.run("kavram.web.server:app", host="0.0.0.0", port=8000, reload=True)
