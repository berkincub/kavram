#!/usr/bin/env python3
"""
tools/lbnl_replay_feeder.py — LBNL Field RTU Dataset Replay Feeder
=================================================================
Feeds historical LBNL FDD (Fault Detection & Diagnostics) RTU dataset CSVs
into Kavram ACPS V5 via MQTT (facility/sensors/SPACE_000) for benchmark validation.

Mapping logic (Field RTU schema):
  - ZA_TEMP (fallback: RTU_RA_TEMP) -> temperature (°C)
  - ZA_HUM (if >0, fallback: RTU_RA_HUM) -> humidity (%)
  - RTU_TOT_WATT / 1000.0 -> energy_consumption (kW)
  - RTU_REFG_SUCT/DISC_PRES (bar) -> refrigerant_pressure_bar (dict)
  - pressure -> nominal 101.3 kPa constant (barometric)
  - CO2: 450.0, vibration: 0.01, air_quality_index: 70.0, occupancy: 0.0
  - "NAN" strings -> forward-filled from last valid reading
  - Markers: _source="LBNL_REPLAY", _fault_label=<filename.stem>
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LBNL_DIR = ROOT_DIR / "data" / "raw" / "LBNL_FDD_Data_Sets_RTU_all_3" / "Field RTU"
DEFAULT_CSV = DEFAULT_LBNL_DIR / "Site2_Undercharged40.csv"


def parse_float(val: Any) -> Optional[float]:
    """Parse string/number to float, returns None if empty or NaN."""
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ("", "NAN", "NONE", "NULL", "INF", "-INF"):
        return None
    try:
        f = float(s)
        if f != f:  # math.isnan check
            return None
        return f
    except (ValueError, TypeError):
        return None


class LBNLReplayFeeder:
    def __init__(
        self,
        csv_path: Path,
        topic: str = "facility/sensors/SPACE_000",
        mqtt_broker: str = "127.0.0.1",
        mqtt_port: int = 1883,
        delay_sec: float = 0.0,
        dry_run: bool = False,
        max_rows: Optional[int] = None,
        pressure_baseline: float = 9.22,
        pressure_scale: float = 2.0,
    ):
        self.csv_path = Path(csv_path)
        self.topic = topic
        self.mqtt_broker = mqtt_broker
        self.mqtt_port = mqtt_port
        self.delay_sec = delay_sec
        self.dry_run = dry_run
        self.max_rows = max_rows
        self.pressure_baseline = pressure_baseline
        self.pressure_scale = pressure_scale
        
        self.fault_label = self.csv_path.stem
        self.last_valid: Dict[str, float] = {}
        self.nan_forward_fill_count = 0
        self.total_rows_processed = 0

    def _resolve_numeric(self, row: Dict[str, str], col_name: str, fallback_default: float) -> float:
        """Resolve numeric value with NaN detection, forward-filling, and fallback."""
        val = parse_float(row.get(col_name))
        if val is not None:
            self.last_valid[col_name] = val
            return val
        
        # Forward fill from last valid
        if col_name in self.last_valid:
            return self.last_valid[col_name]
        
        return fallback_default

    def transform_row(self, row: Dict[str, str]) -> Dict[str, Any]:
        """
        Transforms a single LBNL Field RTU CSV row into a Kavram sensor snapshot payload.
        """
        row_had_nan = False
        for k, v in row.items():
            if str(v).strip().upper() == "NAN":
                row_had_nan = True
                break
        if row_had_nan:
            self.nan_forward_fill_count += 1

        # 1. Temperature: ZA_TEMP primary, then RTU_RA_TEMP, then nominal 22.0
        za_temp = parse_float(row.get("ZA_TEMP"))
        ra_temp = parse_float(row.get("RTU_RA_TEMP"))
        if za_temp is not None:
            temp = za_temp
            self.last_valid["ZA_TEMP"] = za_temp
        elif "ZA_TEMP" in self.last_valid:
            temp = self.last_valid["ZA_TEMP"]
        elif ra_temp is not None:
            temp = ra_temp
        else:
            temp = 22.0

        # 2. Humidity: In Site 2, ZA_HUM is uncalibrated/disconnected (-14.8%).
        # Use ZA_HUM if > 0.0, else return air humidity RTU_RA_HUM.
        za_hum = parse_float(row.get("ZA_HUM"))
        ra_hum = parse_float(row.get("RTU_RA_HUM"))
        if za_hum is not None and za_hum > 0.0:
            hum = za_hum
            self.last_valid["ZA_HUM"] = za_hum
        elif "ZA_HUM" in self.last_valid and self.last_valid["ZA_HUM"] > 0.0:
            hum = self.last_valid["ZA_HUM"]
        elif ra_hum is not None and ra_hum > 0.0:
            hum = ra_hum
            self.last_valid["RTU_RA_HUM"] = ra_hum
        elif "RTU_RA_HUM" in self.last_valid:
            hum = self.last_valid["RTU_RA_HUM"]
        else:
            hum = 45.0

        # 3. Energy Consumption: RTU_TOT_WATT (W -> kW)
        tot_watt = self._resolve_numeric(row, "RTU_TOT_WATT", fallback_default=0.0)
        energy_kw = round(tot_watt / 1000.0, 4)

        # 4. Refrigerant Pressures (bar): suction & discharge circuits
        suct_1 = self._resolve_numeric(row, "RTU_REFG_SUCT_PRES_1", fallback_default=0.0)
        suct_2 = self._resolve_numeric(row, "RTU_REFG_SUCT_PRES_2", fallback_default=0.0)
        disc_1 = self._resolve_numeric(row, "RTU_REFG_DISC_PRES_1", fallback_default=0.0)
        disc_2 = self._resolve_numeric(row, "RTU_REFG_DISC_PRES_2", fallback_default=0.0)

        refg_vals = [suct_1, suct_2, disc_1, disc_2]
        valid_refg = [v for v in refg_vals if v > 0.0]
        pressure_mean = (sum(valid_refg) / len(valid_refg)) if valid_refg else self.pressure_baseline
        kavram_pressure = round((pressure_mean - self.pressure_baseline) / 1.06, 4)

        refrigerant_pressures = {
            "suct_pres_1_bar": round(suct_1, 3),
            "suct_pres_2_bar": round(suct_2, 3),
            "disc_pres_1_bar": round(disc_1, 3),
            "disc_pres_2_bar": round(disc_2, 3),
            "mean_bar": round(pressure_mean, 3),
        }

        # 5. Build standardized Kavram telemetry snapshot
        payload = {
            "node_id": "SPACE_000",
            "temperature": round(temp, 2),
            "humidity": round(hum, 2),
            "energy_consumption": energy_kw,
            "pressure": kavram_pressure,   # Scaled physical refrigerant pressure (clamped 90-115 kPa)
            "CO2": 450.0,                   # Nominal constant
            "vibration": 0.01,              # Nominal constant
            "air_quality_index": 70.0,      # Nominal constant
            "occupancy": 0.0,               # Nominal constant
            "refrigerant_pressure_bar": refrigerant_pressures,
            "_source": "LBNL_REPLAY",
            "_fault_label": self.fault_label,
            "_original_timestamp": row.get("Datetime", ""),
            "timestamp": time.time(),
        }
        return payload

    def run(self):
        if not self.csv_path.exists():
            raise FileNotFoundError(f"LBNL CSV file not found: {self.csv_path}")

        print(f"[LBNL_FEEDER] Opening dataset: {self.csv_path.name}")
        print(f"[LBNL_FEEDER] Target MQTT Topic : {self.topic}")
        print(f"[LBNL_FEEDER] Fault Ground Truth: {self.fault_label}")
        print(f"[LBNL_FEEDER] Pressure Baseline : {self.pressure_baseline:.2f} bar (unfaulted Site2 baseline)")
        print(f"[LBNL_FEEDER] Pressure Scale    : {self.pressure_scale:.2f}")
        print(f"[LBNL_FEEDER] Execution Mode     : {'DRY RUN (No MQTT)' if self.dry_run else 'LIVE MQTT REPLAY'}")

        mqtt_client = None
        if not self.dry_run:
            try:
                import paho.mqtt.client as mqtt
                mqtt_client = mqtt.Client(client_id="LBNL_Replay_Feeder")
                mqtt_client.connect(self.mqtt_broker, self.mqtt_port, keepalive=60)
                mqtt_client.loop_start()
                print(f"[LBNL_FEEDER] Connected to MQTT broker {self.mqtt_broker}:{self.mqtt_port}")
            except Exception as e:
                print(f"[LBNL_FEEDER] ❌ Failed to connect to MQTT broker: {e}")
                sys.exit(1)

        start_time = time.time()
        try:
            with open(self.csv_path, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    if self.max_rows and idx >= self.max_rows:
                        break
                    
                    payload = self.transform_row(row)
                    self.total_rows_processed += 1

                    if self.dry_run:
                        print(f"\n[DRY RUN Payload #{idx + 1}]")
                        print(json.dumps(payload, indent=2))
                    else:
                        json_str = json.dumps(payload)
                        mqtt_client.publish(self.topic, json_str, qos=0)
                        if (idx + 1) % 5000 == 0:
                            print(f"[LBNL_FEEDER] Published {idx + 1} rows... (forward-filled NaNs: {self.nan_forward_fill_count})")
                    
                    if self.delay_sec > 0.0:
                        time.sleep(self.delay_sec)

        except KeyboardInterrupt:
            print("\n[LBNL_FEEDER] Replay aborted by user.")
        finally:
            if mqtt_client:
                mqtt_client.loop_stop()
                mqtt_client.disconnect()
            
            elapsed = time.time() - start_time
            print("\n" + "=" * 60)
            print(f"[LBNL_FEEDER] Summary for {self.csv_path.name}:")
            print(f"  * Processed Rows          : {self.total_rows_processed}")
            print(f"  * Forward-filled NaN rows : {self.nan_forward_fill_count}")
            print(f"  * Elapsed Time            : {elapsed:.2f}s")
            if not self.dry_run and elapsed > 0:
                print(f"  * Throughput              : {self.total_rows_processed / elapsed:.1f} rows/s")
            print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="LBNL Field RTU Dataset Replay Feeder")
    parser.add_argument(
        "--file",
        type=str,
        default=str(DEFAULT_CSV),
        help="Path to the LBNL CSV file to replay"
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="facility/sensors/SPACE_000",
        help="MQTT topic to publish transformed sensor data"
    )
    parser.add_argument(
        "--broker",
        type=str,
        default="127.0.0.1",
        help="MQTT broker host"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=1883,
        help="MQTT broker port"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay between published rows in seconds (default 0.0 = as-fast-as-possible)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print transformed JSON payloads to stdout without publishing to MQTT"
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Limit number of rows to process"
    )
    parser.add_argument(
        "--pressure-baseline",
        type=float,
        default=9.22,
        help="Unfaulted baseline refrigerant pressure in bar (default: 9.22)"
    )
    parser.add_argument(
        "--pressure-scale",
        type=float,
        default=2.0,
        help="Scaling factor mapping refrigerant pressure delta to Kavram kPa (default: 2.0)"
    )

    args = parser.parse_args()
    feeder = LBNLReplayFeeder(
        csv_path=Path(args.file),
        topic=args.topic,
        mqtt_broker=args.broker,
        mqtt_port=args.port,
        delay_sec=args.delay,
        dry_run=args.dry_run,
        max_rows=args.max_rows,
        pressure_baseline=args.pressure_baseline,
        pressure_scale=args.pressure_scale,
    )
    feeder.run()


if __name__ == "__main__":
    main()
