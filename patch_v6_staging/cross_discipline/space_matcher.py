"""
cross_discipline/space_matcher.py — Architectural vs MEP Space Matcher
========================================================================
Extracts and matches IfcSpace instances between two IFC models by room code/Name.
"""

from typing import Dict, Any, Tuple, List


def match_spaces(model_a: Any, model_b: Any) -> Dict[str, Any]:
    """
    Extracts and matches IfcSpace room codes between model_a and model_b.

    Args:
        model_a: Loaded ifcopenshell model A (e.g. Architectural)
        model_b: Loaded ifcopenshell model B (e.g. HVAC)

    Returns:
        Dict with keys:
            - "matched": Dict[room_name, Tuple[a_guid, b_guid]]
            - "only_in_a": List[str] room codes only in model_a
            - "only_in_b": List[str] room codes only in model_b
            - "match_rate": float percentage (matched / total_a * 100.0)
    """
    spaces_a = model_a.by_type("IfcSpace")
    spaces_b = model_b.by_type("IfcSpace")

    dict_a: Dict[str, str] = {}
    for sp in spaces_a:
        name = str(sp.Name or sp.LongName or sp.GlobalId).strip()
        dict_a[name] = sp.GlobalId

    dict_b: Dict[str, str] = {}
    for sp in spaces_b:
        name = str(sp.Name or sp.LongName or sp.GlobalId).strip()
        dict_b[name] = sp.GlobalId

    matched: Dict[str, Tuple[str, str]] = {}
    only_in_a: List[str] = []
    only_in_b: List[str] = []

    for name, guid_a in dict_a.items():
        if name in dict_b:
            matched[name] = (guid_a, dict_b[name])
        else:
            only_in_a.append(name)

    for name in dict_b:
        if name not in dict_a:
            only_in_b.append(name)

    total_a = len(dict_a)
    match_rate = (len(matched) / total_a * 100.0) if total_a > 0 else 0.0

    return {
        "matched": matched,
        "only_in_a": sorted(only_in_a),
        "only_in_b": sorted(only_in_b),
        "match_rate": match_rate,
        "total_a_count": total_a,
        "total_b_count": len(dict_b)
    }
