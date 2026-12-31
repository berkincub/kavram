"""
cross_discipline/storey_matcher.py — Elevation Unit-Normalized Storey Matcher
=============================================================================
Matches IfcBuildingStorey elements between two IFC models by converting
elevation values to meters (if > 100, assumes mm) and matching within tolerance.
"""

from typing import Dict, Any


def normalize_elevation(elevation_val: float) -> float:
    """
    Normalizes elevation to meters.
    If abs(val) > 100, assumes value is in millimeters and converts to meters (/1000).
    """
    if abs(elevation_val) > 100.0:
        return elevation_val / 1000.0
    return float(elevation_val)


def match_storeys(model_a: Any, model_b: Any, tolerance: float = 0.01) -> Dict[str, str]:
    """
    Matches IfcBuildingStorey instances between model_a and model_b based on normalized elevation.

    Args:
        model_a: Loaded ifcopenshell model A (e.g. Architectural)
        model_b: Loaded ifcopenshell model B (e.g. HVAC)
        tolerance: Elevation matching tolerance in meters (default: 0.01m = 1cm)

    Returns:
        Dict[str, str]: Mapping from a_storey_name -> b_storey_name
    """
    storeys_a = model_a.by_type("IfcBuildingStorey")
    storeys_b = model_b.by_type("IfcBuildingStorey")

    a_parsed = []
    for st in storeys_a:
        name = st.Name or st.GlobalId
        elev_raw = float(getattr(st, "Elevation", 0.0))
        elev_m = normalize_elevation(elev_raw)
        a_parsed.append({"name": name, "elev_m": elev_m, "guid": st.GlobalId})

    b_parsed = []
    for st in storeys_b:
        name = st.Name or st.GlobalId
        elev_raw = float(getattr(st, "Elevation", 0.0))
        elev_m = normalize_elevation(elev_raw)
        b_parsed.append({"name": name, "elev_m": elev_m, "guid": st.GlobalId})

    mapping: Dict[str, str] = {}

    for item_a in a_parsed:
        matched_b_name = None
        for item_b in b_parsed:
            if abs(item_a["elev_m"] - item_b["elev_m"]) <= tolerance:
                matched_b_name = item_b["name"]
                break
        if matched_b_name:
            mapping[item_a["name"]] = matched_b_name

    return mapping
