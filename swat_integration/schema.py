"""
swat_integration/schema.py — SWaT Testbed Data Schema Definition
==================================================================
Defines the 6-stage physical water treatment pipeline (P1 to P6) and standard
sensor/actuator naming conventions according to SWaT literature.

NOTE: All channel names and baselines are placeholder defaults.
# GERÇEK VERİ GELİNCE DOĞRULANACAK (TO BE VERIFIED WHEN REAL SWAT DATA ARRIVES).
"""

from typing import Dict, List

# ── 6 Water Treatment Sub-processes (Stages) ──────────────────────────────────
SWAT_STAGES: List[str] = ["P1", "P2", "P3", "P4", "P5", "P6"]

# ── Stage Naming & Function Conventions (SWaT Literature) ───────────────────
# P1: Raw Water Intake & Storage (FIT101 flow meter, LIT101 level transmitter, MV101 motorized valve)
# P2: Pre-treatment / Chemical Dosing (AIT201 pH/NaCl analyzer, P201 chemical dosing pump)
# P3: Ultrafiltration - UF (FIT301 feed flow, DPIT301 differential pressure)
# P4: De-chlorination via UV Lamps (AIT401 ORP analyzer, P401 booster pump)
# P5: Reverse Osmosis - RO (FIT501 RO permeate flow, AIT501 conductivity, P501 high pressure pump)
# P6: Clean Water Storage & Backwash (LIT601 product tank level, P601 backwash pump)

# ── Placeholder List of 51 Standard SWaT Channels ──────────────────────────────
# NOTE: GERÇEK VERİ GELİNCE DOĞRULANACAK
SWAT_CHANNELS_51: List[str] = [
    # Stage P1 (8 channels)
    "FIT101", "LIT101", "MV101", "P101", "P102", "FIT102", "AIT101", "AIT102",
    # Stage P2 (9 channels)
    "FIT201", "AIT201", "AIT202", "AIT203", "P201", "P202", "P203", "P204", "MV201",
    # Stage P3 (8 channels)
    "FIT301", "LIT301", "DPIT301", "P301", "P302", "MV301", "MV302", "MV303",
    # Stage P4 (8 channels)
    "FIT401", "AIT401", "AIT402", "P401", "P402", "P403", "P404", "UV401",
    # Stage P5 (10 channels)
    "FIT501", "FIT502", "FIT503", "FIT504", "AIT501", "AIT502", "AIT503", "P501", "P502", "MV501",
    # Stage P6 (8 channels)
    "FIT601", "LIT601", "P601", "P602", "P603", "MV601", "MV602", "AIT601"
]

# ── Nominal Sensor Baselines for Synthetic Simulation ───────────────────────
SWAT_NOMINAL_BASELINES: Dict[str, float] = {
    "FIT101": 2.45,   # Raw water flow (L/s)
    "LIT101": 800.0,  # Storage tank level (mm)
    "MV101": 2.0,     # Valve state (1=closed, 2=open)
    "P101": 2.0,      # Pump state (1=off, 2=on)
    "FIT201": 2.42,   # Chemical dosing flow
    "AIT201": 7.2,    # pH level
    "FIT301": 2.40,   # UF Feed flow
    "DPIT301": 20.5,  # Differential pressure (kPa)
    "FIT401": 2.38,   # UV feed flow
    "AIT401": 250.0,  # ORP / Chlorine (mV)
    "FIT501": 2.10,   # RO Permeate flow
    "AIT501": 15.0,   # RO Permeate conductivity (uS/cm)
    "LIT601": 950.0,  # Product tank level (mm)
}
