"""
cross_discipline/mep_linker.py — MEP Physical Element to Architectural Space Linker
===================================================================================
Traverses physical HVAC distribution elements in model_hvac, resolves their spatial
containment (RelatingStructure), and binds them to the corresponding Architectural space GUID.
"""

from typing import Dict, Any, List

MEP_ELEMENT_TYPES: List[str] = [
    "IfcFlowSegment",
    "IfcFlowTerminal",
    "IfcFlowController",
    "IfcFlowFitting",
    "IfcFlowMovingDevice",
    "IfcEnergyConversionDevice"
]


def link_mep_to_arch(model_arch: Any, model_hvac: Any, space_match_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Links physical MEP elements from model_hvac to Architectural space GUIDs.

    Args:
        model_arch: Loaded ifcopenshell Architectural model
        model_hvac: Loaded ifcopenshell HVAC model
        space_match_results: Output dict from space_matcher.match_spaces()

    Returns:
        List[Dict[str, Any]]: List of linked element records containing:
            - element_guid
            - element_type
            - element_name
            - matched_arch_space_guid
            - matched_arch_space_name
            - match_method: "direct_name_match" | "unmatched"
    """
    matched_spaces = space_match_results.get("matched", {})  # room_name -> (arch_guid, hvac_guid)
    
    # Pre-build lookup for HVAC RelatingStructure name -> Arch Space GUID
    structure_to_arch_guid: Dict[str, str] = {}
    structure_to_arch_name: Dict[str, str] = {}
    
    for room_name, (arch_guid, _hvac_guid) in matched_spaces.items():
        structure_to_arch_guid[room_name] = arch_guid
        structure_to_arch_name[room_name] = room_name

    # Build mapping from HVAC element GUID -> RelatingStructure Name
    rel_contained = model_hvac.by_type("IfcRelContainedInSpatialStructure")
    element_to_structure_name: Dict[str, str] = {}
    
    for rel in rel_contained:
        structure = rel.RelatingStructure
        if structure:
            st_name = str(structure.Name or structure.LongName or structure.GlobalId).strip()
            for elem in rel.RelatedElements:
                element_to_structure_name[elem.GlobalId] = st_name

    linked_records: List[Dict[str, Any]] = []

    for elem_type in MEP_ELEMENT_TYPES:
        try:
            elements = model_hvac.by_type(elem_type)
        except Exception:
            continue

        for elem in elements:
            eguid = elem.GlobalId
            ename = getattr(elem, "Name", "") or eguid
            etype = elem.is_a()

            struct_name = element_to_structure_name.get(eguid, None)
            
            if struct_name and struct_name in structure_to_arch_guid:
                linked_records.append({
                    "element_guid": eguid,
                    "element_type": etype,
                    "element_name": ename,
                    "matched_arch_space_guid": structure_to_arch_guid[struct_name],
                    "matched_arch_space_name": struct_name,
                    "match_method": "direct_name_match"
                })
            else:
                linked_records.append({
                    "element_guid": eguid,
                    "element_type": etype,
                    "element_name": ename,
                    "matched_arch_space_guid": None,
                    "matched_arch_space_name": struct_name or "UNCONTAINED",
                    "match_method": "unmatched"
                })

    return linked_records
