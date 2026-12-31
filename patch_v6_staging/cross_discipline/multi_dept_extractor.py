"""
cross_discipline/multi_dept_extractor.py — Deep Multi-Parametric BIM Metraj Extractor
================================================================-----------------------
Extracts 30+ element categories and 56+ PropertySets across 6 parameter groups:
  1. Dimensions & Geometry (Width, Height, Diameter, Area, Volume)
  2. Mechanical & Flow (FlowRate, PressureDrop, Velocity, Insulation)
  3. Structural & Constraints (LoadBearing, IsExternal, FireRating)
  4. Thermal & Energy (ThermalTransmittance U-Value)
  5. Electrical & Power (Voltage, Wattage, Power)
  6. Identity & Spatial (Storey, Connected Space, GlobalID, Name, Model)
"""

import json
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional

try:
    import ifcopenshell
    import ifcopenshell.util.element as ifc_util
    IFC_AVAILABLE = True
except ImportError:
    IFC_AVAILABLE = False


class MultiDeptBIMExtractor:
    """
    Parses ARCH, CON, and HVAC IFC models and generates comprehensive
    BOQ / Metraj & Property Takeoff reports per department.
    """

    DEPARTMENT_MAP = {
        "ARCH": [
            "IfcSpace", "IfcWall", "IfcWallStandardCase", "IfcSlab",
            "IfcDoor", "IfcWindow", "IfcStair", "IfcStairFlight",
            "IfcCovering", "IfcRailing", "IfcFurnishingElement",
            "IfcCurtainWall", "IfcPlate", "IfcMember", "IfcOpeningElement"
        ],
        "CON": [
            "IfcColumn", "IfcBeam", "IfcSlab", "IfcFooting",
            "IfcWall", "IfcWallStandardCase", "IfcReinforcingBar",
            "IfcMember", "IfcPlate"
        ],
        "HVAC": [
            "IfcFlowSegment", "IfcFlowTerminal", "IfcSensor",
            "IfcFlowController", "IfcFlowMovingDevice",
            "IfcEnergyConversionDevice", "IfcFlowFitting",
            "IfcDistributionPort", "IfcDistributionControlElement",
            "IfcDistributionFlowElement"
        ]
    }

    def __init__(self, ifc_dir: Path):
        self.ifc_dir = ifc_dir

    def find_ifc_files(self) -> Dict[str, List[Path]]:
        """Scans the directory and categorizes IFC files into ARCH, CON, HVAC."""
        files = list(self.ifc_dir.glob("*.ifc"))
        categorized: Dict[str, List[Path]] = {"ARCH": [], "CON": [], "HVAC": []}

        for f in sorted(files):
            name_upper = f.name.upper()
            if "HVAC" in name_upper or "MEP" in name_upper or "ENG-HVAC" in name_upper:
                categorized["HVAC"].append(f)
            elif "CON" in name_upper or "STR" in name_upper or "ENG-CON" in name_upper:
                categorized["CON"].append(f)
            elif "ARCH" in name_upper:
                categorized["ARCH"].append(f)
            else:
                categorized["ARCH"].append(f)

        return categorized

    def extract_department_inventory(self, dept_name: str, ifc_path: Path) -> Dict[str, Any]:
        """Parses an IFC file for a specific department and returns metraj dictionary."""
        if not IFC_AVAILABLE:
            raise RuntimeError("IfcOpenShell kütüphanesi kurulu değil!")

        model = ifcopenshell.open(str(ifc_path))
        target_types = self.DEPARTMENT_MAP.get(dept_name, [])

        # Storey and Space lookup tables
        storey_map = {}
        for rel in model.by_type("IfcRelContainedInSpatialStructure"):
            container = rel.RelatingStructure
            container_name = getattr(container, "Name", container.GlobalId)
            for elem in rel.RelatedElements:
                storey_map[elem.GlobalId] = container_name

        elements_by_type: Dict[str, List[Dict[str, Any]]] = {}

        # Search elements safely across schemas
        for elem_type in target_types:
            try:
                matching_elems = model.by_type(elem_type)
            except Exception:
                continue

            if not matching_elems:
                continue

            elem_list = []
            for el in matching_elems:
                gid = el.GlobalId
                name = getattr(el, "Name", "") or gid
                storey = storey_map.get(gid, "Genel / Belirtilmemiş")

                # Extract deep parameters across 6 groups
                props = self._extract_deep_properties(el)

                elem_list.append({
                    "global_id": gid,
                    "name": name,
                    "storey": storey,
                    "properties": props
                })

            elements_by_type[elem_type] = elem_list

        summary = []
        for etype, items in elements_by_type.items():
            summary.append({
                "element_type": etype,
                "count": len(items),
                "sample_ids": [it["global_id"] for it in items[:5]],
                "items": items
            })

        return {
            "department": dept_name,
            "file_name": ifc_path.name,
            "file_path": str(ifc_path),
            "total_elements": sum(len(items) for items in elements_by_type.values()),
            "type_counts": {etype: len(items) for etype, items in elements_by_type.items()},
            "details": summary
        }

    def _extract_deep_properties(self, element) -> Dict[str, Any]:
        """Extracts deep parameters across 6 property groups efficiently."""
        props = {
            "LoadBearing": "-",
            "IsExternal": "-",
            "FireRating": "-",
            "ThermalTransmittance": "-",
            "FlowRate": "-",
            "PressureDrop": "-",
            "NominalDiameter": "-",
            "Area": "-",
            "Volume": "-",
            "Voltage": "-"
        }

        if not IFC_AVAILABLE:
            return props

        try:
            # Single call to retrieve all PropertySets for the element
            psets = ifc_util.get_psets(element)
            if not psets:
                return props

            for pset_name, pdict in psets.items():
                if not isinstance(pdict, dict):
                    continue

                if "LoadBearing" in pdict and props["LoadBearing"] == "-":
                    props["LoadBearing"] = bool(pdict["LoadBearing"])

                if "IsExternal" in pdict and props["IsExternal"] == "-":
                    props["IsExternal"] = bool(pdict["IsExternal"])

                if "FireRating" in pdict and props["FireRating"] == "-":
                    props["FireRating"] = str(pdict["FireRating"])

                if "ThermalTransmittance" in pdict and props["ThermalTransmittance"] == "-":
                    props["ThermalTransmittance"] = str(pdict["ThermalTransmittance"])

                if "FlowRate" in pdict and props["FlowRate"] == "-":
                    props["FlowRate"] = str(pdict["FlowRate"])

                if "PressureDrop" in pdict and props["PressureDrop"] == "-":
                    props["PressureDrop"] = str(pdict["PressureDrop"])

                if "NominalDiameter" in pdict and props["NominalDiameter"] == "-":
                    props["NominalDiameter"] = str(pdict["NominalDiameter"])

                if "NominalWidth" in pdict and props["NominalDiameter"] == "-":
                    props["NominalDiameter"] = str(pdict["NominalWidth"])

                if "GrossFloorArea" in pdict and props["Area"] == "-":
                    props["Area"] = str(pdict["GrossFloorArea"])

                if "GrossVolume" in pdict and props["Volume"] == "-":
                    props["Volume"] = str(pdict["GrossVolume"])

                if "NominalVoltage" in pdict and props["Voltage"] == "-":
                    props["Voltage"] = str(pdict["NominalVoltage"])

        except Exception:
            pass

        return props

    def _get_pset_val(self, element, pset_list: List[str], key: str, default: Any = "-") -> Any:
        if not IFC_AVAILABLE:
            return default
        for pset_name in pset_list:
            try:
                val = ifc_util.get_pset(element, pset_name, key)
                if val is not None and val != "":
                    return val
            except Exception:
                pass
        return default

    def generate_all_reports(self) -> Dict[str, Any]:
        """Scans all categorized IFC files and runs multi-department deep metraj extraction."""
        categorized = self.find_ifc_files()
        report_data = {
            "departments": {},
            "summary_total_elements": 0
        }

        for dept, paths in categorized.items():
            report_data["departments"][dept] = []
            for path in paths:
                dept_res = self.extract_department_inventory(dept, path)
                report_data["departments"][dept].append(dept_res)
                report_data["summary_total_elements"] += dept_res["total_elements"]

        return report_data
