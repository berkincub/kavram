import json
import sqlite3
import numpy as np
import hashlib
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from kavram.core.config import mas_cfg
cfg = mas_cfg.acps_v5

class NodeEncoder:
    """
    Converts raw IFC property strings → fixed-length float vectors.
    Self-contained implementation to avoid external dependencies.
    """
    OBJECT_TYPES = [
        "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcDoor", "IfcWindow",
        "IfcSpace", "IfcBuildingStorey", "IfcBuilding", "IfcSite",
        "IfcFlowSegment", "IfcFlowTerminal", "IfcSensor", "UNKNOWN",
    ]

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim
        self._type2idx = {t: i for i, t in enumerate(self.OBJECT_TYPES)}

    def encode(self, props: dict) -> np.ndarray:
        vec = np.zeros(self.feature_dim, dtype=np.float32)

        obj_type = props.get("ObjectType", "UNKNOWN")
        idx = self._type2idx.get(obj_type, self._type2idx["UNKNOWN"])
        vec[idx] = 1.0

        vec[14] = float(props.get("LoadBearing", False))
        vec[15] = float(props.get("IsExternal", False))

        vec[18] = min(float(props.get("ThermalTransmittance", 0.0)) / 5.0, 1.0)

        gid = props.get("GlobalId", "")
        h = int(hashlib.md5(gid.encode()).hexdigest(), 16)
        for i in range(12):
            vec[20 + i] = ((h >> (i * 4)) & 0xF) / 15.0

        return vec

def parse_ifc_topology(ifc_path: Path):
    """
    Parses IFC file with validation and a 3-layer fallback system
    to guarantee valid graph generation.
    """
    import ifcopenshell
    print(f"[IFC_PARSER] Loading and validating IFC file: {ifc_path.name}")
    model = ifcopenshell.open(str(ifc_path))
    
    # Extract metadata
    try:
        buildings = model.by_type("IfcBuilding")
        bina_ismi = buildings[0].Name if buildings else "Bilinmeyen Bina"
    except Exception:
        bina_ismi = "Bilinmeyen Bina"
    try:
        schema = model.schema
    except Exception:
        schema = "IFC2X3"
    
    storeys_count = len(model.by_type("IfcBuildingStorey"))
    walls_count = len(model.by_type("IfcWall")) + len(model.by_type("IfcWallStandardCase"))
    doors_count = len(model.by_type("IfcDoor"))
    
    meta_dict = {
        "building_name": bina_ismi,
        "schema_version": schema,
        "total_storeys": storeys_count,
        "total_walls": walls_count,
        "total_doors": doors_count
    }
    
    spaces = model.by_type("IfcSpace")
    if not spaces:
        raise ValueError(f"Validation Failed: No IfcSpace elements found in {ifc_path.name}")
        
    spaces_db = {}
    for s in spaces:
        gid = s.GlobalId
        name = s.Name or s.LongName or gid
        spaces_db[gid] = {
            "GlobalId": gid,
            "Name": name,
            "ObjectType": "IfcSpace"
        }
        
    edges = []
    
    # Layer 1: IfcRelSpaceBoundary (Ideal topological adjacency)
    boundaries = model.by_type("IfcRelSpaceBoundary")
    print(f"[IFC_PARSER] Found {len(boundaries)} IfcRelSpaceBoundary relationships.")
    
    boundary_element_to_spaces = {}
    if len(boundaries) >= len(spaces) // 2:
        for b in boundaries:
            space = b.RelatingSpace
            element = b.RelatedBuildingElement
            if space and element:
                space_gid = space.GlobalId
                elem_gid = element.GlobalId
                if elem_gid not in boundary_element_to_spaces:
                    boundary_element_to_spaces[elem_gid] = set()
                boundary_element_to_spaces[elem_gid].add(space_gid)
                
        for elem_gid, related_spaces in boundary_element_to_spaces.items():
            if len(related_spaces) >= 2:
                s_list = list(related_spaces)
                for i in range(len(s_list)):
                    for j in range(i+1, len(s_list)):
                        edges.append((s_list[i], s_list[j]))
                        
    # Layer 2: Fallback to Shared Wall/Door Containment (Physical boundary parsing)
    if len(edges) == 0:
        print("[IFC_PARSER] Layer 1 yielded 0 edges. Falling back to Layer 2: Shared Wall/Door Containment.")
        element_to_spaces = {}
        containments = model.by_type("IfcRelContainedInSpatialStructure")
        for c in containments:
            structure = c.RelatingStructure
            if structure and structure.is_a("IfcSpace"):
                space_gid = structure.GlobalId
                elements = c.RelatedElements
                for elem in elements:
                    if elem.is_a("IfcWall") or elem.is_a("IfcDoor"):
                        elem_gid = elem.GlobalId
                        if elem_gid not in element_to_spaces:
                            element_to_spaces[elem_gid] = set()
                        element_to_spaces[elem_gid].add(space_gid)
                        
        for elem_gid, related_spaces in element_to_spaces.items():
            if len(related_spaces) >= 2:
                s_list = list(related_spaces)
                for i in range(len(s_list)):
                    for j in range(i+1, len(s_list)):
                        edges.append((s_list[i], s_list[j]))
                        
    # Layer 3: Fallback to Storey-based Spatial Clustering (Level topology proxy)
    if len(edges) == 0:
        print("[IFC_PARSER] Layer 2 yielded 0 edges. Falling back to Layer 3: Storey-based Spatial Clustering.")
        storey_to_spaces = {}
        containments = model.by_type("IfcRelContainedInSpatialStructure")
        for c in containments:
            structure = c.RelatingStructure
            if structure and structure.is_a("IfcBuildingStorey"):
                storey_gid = structure.GlobalId
                elements = c.RelatedElements
                for elem in elements:
                    if elem.is_a("IfcSpace"):
                        space_gid = elem.GlobalId
                        if storey_gid not in storey_to_spaces:
                            storey_to_spaces[storey_gid] = []
                        storey_to_spaces[storey_gid].append(space_gid)
                        
        storey_keys = list(storey_to_spaces.keys())
        for storey_gid, s_gids in storey_to_spaces.items():
            if len(s_gids) >= 2:
                for i in range(len(s_gids) - 1):
                    edges.append((s_gids[i], s_gids[i+1]))
                    
        # Connect adjacent storeys vertically to ensure single connected component
        for s_idx in range(len(storey_keys) - 1):
            level_a = storey_to_spaces[storey_keys[s_idx]]
            level_b = storey_to_spaces[storey_keys[s_idx+1]]
            if level_a and level_b:
                edges.append((level_a[0], level_b[0]))
                
    # final guard: if no edges can be compiled, raise validation error
    if len(edges) == 0:
        raise ValueError(f"Validation Failed: No spatial connections could be compiled for {ifc_path.name}")
        
    print(f"[IFC_PARSER] Validation Success: {len(spaces_db)} spaces, {len(edges)} connections compiled.")
    return spaces_db, edges, meta_dict

def build_gcn_topology():
    print("=== STARTING DYNAMIC GCN TOPOLOGY COMPILATION ===")
    
    inputs_dir = ROOT / "inputs"
    ifc_dir = inputs_dir / "ifc"
    telemetry_dir = inputs_dir / "telemetry"
    from kavram.core.config import SESSION_OUTPUTS_DIR
    outputs_dir = SESSION_OUTPUTS_DIR
    
    outputs_dir.mkdir(parents=True, exist_ok=True)
    ifc_dir.mkdir(parents=True, exist_ok=True)
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Resolve Active IFC file
    active_ifc_name = cfg.active_ifc.strip()
    active_ifc_path = None
    
    if active_ifc_name:
        active_ifc_path = ifc_dir / active_ifc_name
        if not active_ifc_path.exists():
            print(f"[TOPOLOGY] Configured IFC '{active_ifc_name}' not found in {ifc_dir}. Searching for fallback...")
            active_ifc_path = None
            
    if active_ifc_path is None:
        ifc_files = list(ifc_dir.glob("*.ifc"))
        if ifc_files:
            active_ifc_path = ifc_files[0]
            print(f"[TOPOLOGY] Automatically selected active IFC: {active_ifc_path.name}")
        else:
            print("[TOPOLOGY] No .ifc files found in inputs/ifc/")
            
    # 2. Resolve Active Telemetry CSV
    active_csv_name = cfg.active_telemetry.strip()
    active_csv_path = None
    
    if active_csv_name:
        active_csv_path = telemetry_dir / active_csv_name
        if not active_csv_path.exists():
            print(f"[TOPOLOGY] Configured Telemetry '{active_csv_name}' not found in {telemetry_dir}. Searching for fallback...")
            active_csv_path = None
            
    if active_csv_path is None and active_ifc_path is not None:
        prefix = active_ifc_path.stem
        candidates = [
            telemetry_dir / f"{prefix}.csv",
            telemetry_dir / f"{prefix}_telemetry.csv",
            telemetry_dir / f"{prefix}_feed.csv"
        ]
        for c in candidates:
            if c.exists():
                active_csv_path = c
                print(f"[TOPOLOGY] Matching CSV found: {active_csv_path.name}")
                break
                
    if active_csv_path is None:
        csv_files = list(telemetry_dir.glob("*.csv"))
        if csv_files:
            active_csv_path = csv_files[0]
            print(f"[TOPOLOGY] Automatically selected active CSV: {active_csv_path.name}")
        else:
            print("[TOPOLOGY] No telemetry .csv files found in inputs/telemetry/")

    # 3. Extract Sensor/Node IDs from CSV
    sensor_ids = []
    if active_csv_path and active_csv_path.exists():
        try:
            with open(active_csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    cols = [c.strip() for c in header if c.strip()]
                    if len(cols) > 1 and cols[0].lower() in ["timestamp", "time", "date"]:
                        sensor_ids = cols[1:]
                    else:
                        sensor_ids = cols
                        
            with open(active_csv_path, "r", encoding="utf-8", errors="ignore") as f:
                dict_reader = csv.DictReader(f)
                if dict_reader.fieldnames and "Affected_Nodes" in dict_reader.fieldnames:
                    unique_nodes = set()
                    for row in dict_reader:
                        val = row.get("Affected_Nodes")
                        if val and val.strip():
                            parts = [p.strip() for p in val.split("|") if p.strip()]
                            for p in parts:
                                unique_nodes.add(p)
                    if unique_nodes:
                        sensor_ids = sorted(list(unique_nodes))
        except Exception as csv_err:
            print(f"[TOPOLOGY] Error reading CSV sensor columns: {csv_err}")

    if not sensor_ids:
        print("[TOPOLOGY] Fallback: Generating default sensor IDs SPACE_000 to SPACE_019")
        sensor_ids = [f"SPACE_{i:03d}" for i in range(20)]
        
    print(f"[TOPOLOGY] Identified {len(sensor_ids)} sensor/node IDs from dataset.")

    # 4. Extract Spatial Rooms and Connections with Fallback
    spaces_db = {}
    edges_db = []
    meta_dict = {
        "building_name": "Bilinmeyen Bina",
        "schema_version": "N/A",
        "total_storeys": 0,
        "total_walls": 0,
        "total_doors": 0
    }
    
    # Try parsing directly from IFC file if ifcopenshell is installed
    parsed_via_ifc = False
    if active_ifc_path and active_ifc_path.exists():
        try:
            spaces_db, edges_db, meta_dict = parse_ifc_topology(active_ifc_path)
            parsed_via_ifc = True
        except ImportError:
            print("[TOPOLOGY] ifcopenshell not installed. Falling back to SQLite/mocks...")
        except Exception as ifc_err:
            # Rejection or parsing failure on custom IFC: lock system into safe mode
            print(f"\n[TOPOLOGY] 🛑 IFC VALIDATION FAILED: {ifc_err}")
            try:
                from kavram.defender.backend.db import set_system_flag
                set_system_flag("safe_mode", 1)
                print("[TOPOLOGY] 🔒 Emergency safe_mode activated in SQLite flags.")
            except Exception as db_err:
                print(f"[TOPOLOGY] Failed to set emergency safe_mode: {db_err}")
            # Reraise to block launcher
            raise ifc_err

    # SQLite fallback if ifcopenshell was not installed
    if not parsed_via_ifc:
        db_path = outputs_dir / "facility.db"
        if db_path.exists():
            try:
                conn = sqlite3.connect(str(db_path))
                cursor = conn.cursor()
                
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='spaces'")
                if cursor.fetchone():
                    rows = cursor.execute("SELECT global_id, name, space_type, floor, area_m2, metadata FROM spaces").fetchall()
                    for r in rows:
                        gid, name, space_type, floor, area_m2, metadata_str = r
                        try:
                            meta = json.loads(metadata_str)
                        except Exception:
                            meta = {}
                        spaces_db[gid] = {
                            "GlobalId": gid,
                            "Name": name,
                            "ObjectType": space_type,
                            "floor": floor,
                            "area_m2": area_m2,
                            **meta
                        }
                        
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='space_edges'")
                if cursor.fetchone():
                    edge_rows = cursor.execute("SELECT source_id, target_id FROM space_edges").fetchall()
                    edges_db = [(src, dst) for src, dst in edge_rows]
                    
                conn.close()
            except Exception as db_err:
                print(f"[TOPOLOGY] SQLite query failed: {db_err}")

    # Fallback to mock topology if both failed
    if not spaces_db:
        print("[TOPOLOGY] Using default mock spaces for topology matching.")
        from kavram.defender.tools import MOCK_SPACES, MOCK_EDGES
        spaces_db = MOCK_SPACES
        edges_db = MOCK_EDGES

    # 5. Heuristic Auto-Mapping: Bind Sensor/Node IDs to IFC Spaces
    mapping = []
    gid_list = list(spaces_db.keys())
    
    print("[TOPOLOGY] Executing Heuristic Auto-Mapping...")
    mapped_gids = set()
    
    for sensor_id in sensor_ids:
        matched_gid = None
        if sensor_id in spaces_db:
            matched_gid = sensor_id
            
        if not matched_gid:
            for gid, info in spaces_db.items():
                if gid in mapped_gids:
                    continue
                name = str(info.get("Name", "")).lower()
                if sensor_id.lower() in name or name in sensor_id.lower():
                    matched_gid = gid
                    break
                    
        if not matched_gid:
            for gid in gid_list:
                if gid in mapped_gids:
                    continue
                if sensor_id.lower() in gid.lower() or gid.lower() in sensor_id.lower():
                    matched_gid = gid
                    break
                    
        if not matched_gid:
            for gid in gid_list:
                if gid not in mapped_gids:
                    matched_gid = gid
                    break
                    
        if not matched_gid:
            matched_gid = f"DUMMY_SPACE_{sensor_id}"
            spaces_db[matched_gid] = {
                "GlobalId": matched_gid,
                "Name": sensor_id,
                "ObjectType": "IfcSpace"
            }
            
        mapped_gids.add(matched_gid)
        topic = f"facility/sensors/{sensor_id}"
        if cfg.sim_mode:
            topic = f"facility/sim/sensors/{sensor_id}"
            
        mapping.append({
            "dataset_sensor_id": sensor_id,
            "mqtt_topic": topic,
            "ifc_space_guid": matched_gid
        })
        
    mapping_path = outputs_dir / "asset_mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
        
    print(f"[TOPOLOGY] Bound {len(mapping)} sensors to IFC spaces.")

    # 6. Compile GCN Feature & Adjacency Matrices (Full-Scale Building Graph)
    all_gids = list(spaces_db.keys())
    gid_to_node = {}
    node_to_gid = {}
    
    # Map the sensors first
    for item in mapping:
        sensor_id = item["dataset_sensor_id"]
        gid = item["ifc_space_guid"]
        gid_to_node[gid] = sensor_id
        node_to_gid[sensor_id] = gid
        
    # Map the rest of the GIDs to themselves
    for gid in all_gids:
        if gid not in gid_to_node:
            gid_to_node[gid] = gid
            node_to_gid[gid] = gid
            
    node_ids = [gid_to_node[gid] for gid in all_gids]
    n_nodes = len(node_ids)
    
    encoder = NodeEncoder()
    x_features = []
    for node_id in node_ids:
        gid = node_to_gid[node_id]
        props = spaces_db[gid]
        x_features.append(encoder.encode(props))
        
    x_features_arr = np.stack(x_features)
    
    id2idx = {node_id: i for i, node_id in enumerate(node_ids)}
    A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for i in range(n_nodes):
        A[i, i] = 1.0
        
    edge_count = 0
    for src_gid, dst_gid in edges_db:
        if src_gid in gid_to_node and dst_gid in gid_to_node:
            src_node = gid_to_node[src_gid]
            dst_node = gid_to_node[dst_gid]
            
            i = id2idx[src_node]
            j = id2idx[dst_node]
            
            A[i, j] = 1.0
            A[j, i] = 1.0
            edge_count += 1
            
    adj_path = outputs_dir / "adjacency_matrix.npy"
    feat_path = outputs_dir / "node_features.npy"
    nodes_path = outputs_dir / "mapped_nodes.json"
    
    np.save(str(adj_path), A)
    np.save(str(feat_path), x_features_arr)
    with open(nodes_path, "w", encoding="utf-8") as f:
        json.dump(node_ids, f, indent=2)
        
    # Save model summary metadata file
    summary_path = outputs_dir / "model_summary.json"
    summary_data = {
        "building_name": meta_dict.get("building_name", "Bilinmeyen Bina"),
        "schema_version": meta_dict.get("schema_version", "N/A"),
        "total_storeys": meta_dict.get("total_storeys", 0),
        "total_walls": meta_dict.get("total_walls", 0),
        "total_doors": meta_dict.get("total_doors", 0),
        "total_spaces": n_nodes,
        "total_edges": edge_count
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
        
    print(f"[TOPOLOGY] Compiled Matrices:")
    print(f"  -> Node Features:    {x_features_arr.shape}")
    print(f"  -> Adjacency Matrix: {A.shape} ({edge_count} connections)")
    print("=================================================")

if __name__ == "__main__":
    build_gcn_topology()
