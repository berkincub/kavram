"""
app/db.py — INFERENCE_ENGINE Facility OS SQLite Database Layer
=====================================================
Handles schema creation, CRUD helpers, and migration for all facility data:
  - spaces: rooms/nodes discovered from IFC files
  - sensor_readings: time-series telemetry
  - maintenance_tickets: work orders & alerts
  - mqtt_mappings: MQTT topic → room mappings
"""

from __future__ import annotations

import json
import sqlite3
import threading
import hashlib
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── DB Path (relative to project root) ────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DB_PATH  = Path(os.getenv("KAVRAM_DB_PATH", BASE_DIR / "outputs" / "facility.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Thread-local connection cache
_local = threading.local()


def get_connection() -> sqlite3.Connection:
    """Return thread-local connection, creating if needed."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(
            str(DB_PATH),
            timeout=30.0,
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        )
        _local.conn.row_factory = sqlite3.Row
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA foreign_keys=ON")
    return _local.conn


@contextmanager
def transaction():
    """Context manager for DB transactions with auto-rollback."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def initialize_schema() -> None:
    """Create all tables if they don't exist."""
    conn = get_connection()
    schema_version = conn.execute("PRAGMA user_version").fetchone()[0]
    from kavram.core.config import mas_cfg, mqtt_actuation_allowed
    default_safe_mode = 1 if mas_cfg.app.safe_mode else 0
    if default_safe_mode == 0 and not mqtt_actuation_allowed(mas_cfg.mocker.mqtt_broker):
        logger.warning("SAFE_MODE=false ignored by MQTT actuation boundary; starting fail-closed")
        default_safe_mode = 1
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS spaces (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            global_id   TEXT    UNIQUE NOT NULL,
            name        TEXT    NOT NULL,
            space_type  TEXT    DEFAULT 'IfcSpace',
            floor       TEXT    DEFAULT '',
            area_m2     REAL    DEFAULT 0.0,
            ifc_source  TEXT    DEFAULT '',
            metadata    TEXT    DEFAULT '{}',
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS space_edges (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id   TEXT    NOT NULL,
            target_id   TEXT    NOT NULL,
            relation    TEXT    DEFAULT 'adjacent',
            UNIQUE(source_id, target_id),
            FOREIGN KEY(source_id) REFERENCES spaces(global_id),
            FOREIGN KEY(target_id) REFERENCES spaces(global_id)
        );

        CREATE TABLE IF NOT EXISTS sensor_readings (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            node_id         TEXT    NOT NULL,
            timestamp       DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            temperature     REAL,
            humidity        REAL,
            co2             REAL,
            energy          REAL,
            occupancy       REAL,
            air_quality     REAL,
            vibration       REAL,
            pressure        REAL,
            anomaly_score   REAL    DEFAULT 0.0,
            is_anomaly      INTEGER DEFAULT 0,
            source          TEXT    DEFAULT 'simulated'
        );

        CREATE INDEX IF NOT EXISTS idx_sensor_node_ts 
            ON sensor_readings(node_id, timestamp DESC);

        CREATE TABLE IF NOT EXISTS maintenance_tickets (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_ref      TEXT    UNIQUE NOT NULL,
            node_id         TEXT    NOT NULL,
            space_name      TEXT    DEFAULT '',
            severity        TEXT    DEFAULT 'LOW',
            status          TEXT    DEFAULT 'OPEN',
            title           TEXT    NOT NULL,
            description     TEXT    DEFAULT '',
            recommended_action TEXT DEFAULT '',
            anomaly_score   REAL    DEFAULT 0.0,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            resolved_at     DATETIME,
            assigned_to     TEXT    DEFAULT 'UNASSIGNED',
            pdf_path        TEXT    DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS mqtt_mappings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            topic       TEXT    UNIQUE NOT NULL,
            node_id     TEXT    NOT NULL,
            sensor_col  TEXT    NOT NULL,
            broker_ip   TEXT    DEFAULT 'localhost',
            broker_port INTEGER DEFAULT 1883,
            qos         INTEGER DEFAULT 0,
            enabled     INTEGER DEFAULT 1,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS ifc_imports (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            filename    TEXT    NOT NULL,
            filepath    TEXT    NOT NULL,
            node_count  INTEGER DEFAULT 0,
            edge_count  INTEGER DEFAULT 0,
            status      TEXT    DEFAULT 'PENDING',
            imported_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS audit_logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            action          TEXT NOT NULL,
            ticket_ref      TEXT,
            node_id         TEXT,
            details         TEXT,
            previous_hash   TEXT NOT NULL,
            current_hash    TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS system_flags (
            flag_name   TEXT PRIMARY KEY,
            flag_value  INTEGER DEFAULT 0,
            updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );

    """)
    if schema_version < 1:
        conn.execute(
            """
            INSERT INTO system_flags (flag_name, flag_value)
            VALUES ('safe_mode', ?)
            ON CONFLICT(flag_name) DO UPDATE SET
                flag_value=excluded.flag_value, updated_at=CURRENT_TIMESTAMP
            """,
            (default_safe_mode,),
        )
        conn.execute("PRAGMA user_version = 1")
    else:
        conn.execute(
            "INSERT OR IGNORE INTO system_flags (flag_name, flag_value) VALUES ('safe_mode', ?)",
            (default_safe_mode,),
        )
    conn.commit()


# ── Spaces CRUD ───────────────────────────────────────────────────────────────

def upsert_space(global_id: str, name: str, space_type: str = "IfcSpace",
                 floor: str = "", area_m2: float = 0.0,
                 ifc_source: str = "", metadata: dict = None) -> None:
    with transaction() as conn:
        conn.execute("""
            INSERT INTO spaces (global_id, name, space_type, floor, area_m2, ifc_source, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(global_id) DO UPDATE SET
                name=excluded.name, space_type=excluded.space_type,
                floor=excluded.floor, area_m2=excluded.area_m2,
                ifc_source=excluded.ifc_source, metadata=excluded.metadata
        """, (global_id, name, space_type, floor, area_m2, ifc_source,
              json.dumps(metadata or {})))


def upsert_edge(source_id: str, target_id: str, relation: str = "adjacent") -> None:
    with transaction() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO space_edges (source_id, target_id, relation)
            VALUES (?, ?, ?)
        """, (source_id, target_id, relation))


def get_all_spaces() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM spaces ORDER BY floor, name").fetchall()
    return [dict(r) for r in rows]


def get_space_neighbors(global_id: str) -> list[dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT s.* FROM spaces s
        JOIN space_edges e ON (e.target_id = s.global_id OR e.source_id = s.global_id)
        WHERE (e.source_id = ? OR e.target_id = ?) AND s.global_id != ?
    """, (global_id, global_id, global_id)).fetchall()
    return [dict(r) for r in rows]


def get_space_count() -> int:
    conn = get_connection()
    return conn.execute("SELECT COUNT(*) FROM spaces").fetchone()[0]


# ── Sensor Readings CRUD ──────────────────────────────────────────────────────

def insert_sensor_reading(node_id: str, data: dict, source: str = "simulated") -> None:
    with transaction() as conn:
        conn.execute("""
            INSERT INTO sensor_readings
                (node_id, temperature, humidity, co2, energy, occupancy,
                 air_quality, vibration, pressure, anomaly_score, is_anomaly, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            node_id,
            data.get("temperature"), data.get("humidity"),
            data.get("CO2") or data.get("co2"),
            data.get("energy_consumption") or data.get("energy"),
            data.get("occupancy"), data.get("air_quality_index") or data.get("air_quality"),
            data.get("vibration"), data.get("pressure"),
            data.get("anomaly_score", 0.0),
            int(data.get("is_anomaly", 0)),
            source,
        ))


def get_latest_readings(node_id: str, n: int = 48) -> list[dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM sensor_readings WHERE node_id = ?
        ORDER BY timestamp DESC LIMIT ?
    """, (node_id, n)).fetchall()
    return [dict(r) for r in rows]


def get_anomaly_scores_db(top_n: int = 20) -> list[dict]:
    """Get latest anomaly score per node, sorted highest first."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT node_id, MAX(timestamp) as last_seen,
               AVG(anomaly_score) as avg_score,
               MAX(anomaly_score) as max_score,
               COUNT(*) as reading_count
        FROM sensor_readings
        GROUP BY node_id
        ORDER BY avg_score DESC
        LIMIT ?
    """, (top_n,)).fetchall()
    return [dict(r) for r in rows]


def flush_old_logs(minutes: int = 5) -> None:
    """Flush sensor readings older than `minutes` to prevent RAM bloat."""
    with transaction() as conn:
        conn.execute(f"DELETE FROM sensor_readings WHERE timestamp < datetime('now', '-{minutes} minutes')")


# ── Maintenance Tickets CRUD ──────────────────────────────────────────────────

def create_ticket(node_id: str, severity: str, title: str, description: str,
                  recommended_action: str = "", anomaly_score: float = 0.0,
                  space_name: str = "") -> str:
    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    ticket_ref = f"JRV-{ts}-{node_id[:6].replace('_', '')}"
    with transaction() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO maintenance_tickets
                (ticket_ref, node_id, space_name, severity, title, description,
                 recommended_action, anomaly_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (ticket_ref, node_id, space_name, severity, title,
              description, recommended_action, anomaly_score))
    return ticket_ref


def get_all_tickets() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM maintenance_tickets ORDER BY created_at DESC
    """).fetchall()
    return [dict(r) for r in rows]


def update_ticket_status(ticket_ref: str, status: str,
                         resolved_at: Optional[datetime] = None,
                         pdf_path: str = "") -> None:
    with transaction() as conn:
        conn.execute("""
            UPDATE maintenance_tickets
            SET status=?, updated_at=CURRENT_TIMESTAMP,
                resolved_at=?, pdf_path=?
            WHERE ticket_ref=?
        """, (status, resolved_at, pdf_path, ticket_ref))


def get_open_ticket_count() -> int:
    conn = get_connection()
    return conn.execute(
        "SELECT COUNT(*) FROM maintenance_tickets WHERE status='OPEN'"
    ).fetchone()[0]


# ── MQTT Mappings CRUD ────────────────────────────────────────────────────────

def upsert_mqtt_mapping(topic: str, node_id: str, sensor_col: str,
                        broker_ip: str = "localhost", broker_port: int = 1883) -> None:
    with transaction() as conn:
        conn.execute("""
            INSERT INTO mqtt_mappings (topic, node_id, sensor_col, broker_ip, broker_port)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(topic) DO UPDATE SET
                node_id=excluded.node_id, sensor_col=excluded.sensor_col,
                broker_ip=excluded.broker_ip, broker_port=excluded.broker_port
        """, (topic, node_id, sensor_col, broker_ip, broker_port))


def get_all_mqtt_mappings() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM mqtt_mappings WHERE enabled=1").fetchall()
    return [dict(r) for r in rows]


def log_ifc_import(filename: str, filepath: str, node_count: int,
                   edge_count: int, status: str = "OK") -> None:
    with transaction() as conn:
        conn.execute("""
            INSERT INTO ifc_imports (filename, filepath, node_count, edge_count, status)
            VALUES (?, ?, ?, ?, ?)
        """, (filename, filepath, node_count, edge_count, status))


# ── Audit Trails (Tamper-Evident) ─────────────────────────────────────────────

def append_audit_log(action: str, ticket_ref: str = "", node_id: str = "", details: str = "") -> str:
    """Append a local SHA-256 hash-chained record; it is not standalone immutability."""
    with transaction() as conn:
        # Get the previous hash
        row = conn.execute("SELECT current_hash FROM audit_logs ORDER BY id DESC LIMIT 1").fetchone()
        previous_hash = row[0] if row else "GENESIS_HASH_000000000000000000000000000000000000"
        
        # Create new hash
        ts = datetime.now().isoformat()
        raw_data = f"{previous_hash}|{ts}|{action}|{ticket_ref}|{node_id}|{details}"
        current_hash = hashlib.sha256(raw_data.encode('utf-8')).hexdigest()
        
        conn.execute("""
            INSERT INTO audit_logs (action, ticket_ref, node_id, details, previous_hash, current_hash)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (action, ticket_ref, node_id, details, previous_hash, current_hash))
        
        return current_hash

def get_audit_logs(limit: int = 50) -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


# ── System Flags Helpers ─────────────────────────────────────────────────────

def set_system_flag(name: str, value: int) -> None:
    if name == "safe_mode" and value not in (0, 1):
        raise ValueError("safe_mode must be 0 or 1")
    if name == "safe_mode" and value == 0:
        from kavram.core.config import mas_cfg, mqtt_actuation_allowed

        if not mqtt_actuation_allowed(mas_cfg.mocker.mqtt_broker):
            logger.warning("SAFE_MODE disable rejected by MQTT actuation boundary")
            raise PermissionError("Cannot disable safe mode with an unauthenticated remote MQTT broker")
    with transaction() as conn:
        conn.execute("""
            INSERT INTO system_flags (flag_name, flag_value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(flag_name) DO UPDATE SET
                flag_value=excluded.flag_value, updated_at=CURRENT_TIMESTAMP
        """, (name, value))

def get_system_flag(name: str) -> int:
    if name == "safe_mode":
        return 1 if resolve_safe_mode() else 0
    try:
        conn = get_connection()
        row = conn.execute("SELECT flag_value FROM system_flags WHERE flag_name=?", (name,)).fetchone()
        return row[0] if row else 0
    except Exception:
        return 0


def resolve_safe_mode() -> bool:
    """Return the canonical persisted safe-mode state, fail-closed on any DB or value error."""
    try:
        conn = get_connection()
        row = conn.execute(
            "SELECT flag_value FROM system_flags WHERE flag_name=?",
            ("safe_mode",),
        ).fetchone()
    except sqlite3.Error as exc:
        logger.warning("SAFE_MODE resolution failed due to SQLite error; fail-closed: %s", exc)
        return True
    except Exception as exc:
        logger.warning("SAFE_MODE resolution failed due to unexpected DB error; fail-closed: %s", exc)
        return True

    if row is None:
        logger.warning("SAFE_MODE flag is missing; fail-closed")
        return True

    value = row[0]
    if isinstance(value, bool) and value in (False, True):
        safe_mode = value
    elif isinstance(value, int) and value in (0, 1):
        safe_mode = value == 1
    else:
        logger.warning("SAFE_MODE flag is malformed (%r); fail-closed", value)
        return True

    if not safe_mode:
        from kavram.core.config import mas_cfg, mqtt_actuation_allowed

        if not mqtt_actuation_allowed(mas_cfg.mocker.mqtt_broker):
            logger.warning("SAFE_MODE is disabled but MQTT boundary denies actuation; fail-closed")
            return True

    return safe_mode

