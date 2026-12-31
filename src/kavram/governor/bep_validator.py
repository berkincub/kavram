import json
import ifcopenshell
import ifcopenshell.util.element
from typing import Dict, List, Any

def validate_ifc_against_bep(ifc_file_path: str, bep_rules_path: str) -> Dict[str, Any]:
    """
    Validates an IFC file against a set of BEP rules.
    Acts as the "Customs Officer" before the data pipeline processes the model.
    """
    # 1. Kural setini (bep_rules.json) yükle
    try:
        with open(bep_rules_path, 'r', encoding='utf-8') as f:
            bep_data = json.load(f)
            rules = bep_data.get("rules", [])
    except Exception as e:
        return {"status": "error", "message": f"BEP kuralları yüklenemedi: {e}"}

    # 2. IFC modelini yükle
    try:
        ifc_model = ifcopenshell.open(ifc_file_path)
    except Exception as e:
        return {"status": "error", "message": f"IFC modeli açılamadı: {e}"}

    compliance_errors = []

    # 3. Kuralları tara ve modeli denetle
    for rule in rules:
        ifc_class = rule.get("ifc_class")
        required_props = rule.get("required_properties", [])
        
        # Modele ait ilgili sınıftaki (örn: IfcPump) tüm nesneleri bul
        elements = ifc_model.by_type(ifc_class)
        
        for element in elements:
            # Pragmatik Yaklaşım: Nesnenin tüm özellik setlerini (Property Sets) al
            psets = ifcopenshell.util.element.get_psets(element)
            
            # Kolay arama için tüm özellikleri tek bir sözlükte birleştir
            all_props = {}
            for pset_name, properties in psets.items():
                if isinstance(properties, dict):
                    all_props.update(properties)
            
            # İstenen özelliklerin eksik olup olmadığını kontrol et
            missing_props = [prop for prop in required_props if prop not in all_props]
            
            if missing_props:
                compliance_errors.append({
                    "element_id": element.GlobalId,
                    "element_name": element.Name or "İsimsiz Nesne",
                    "ifc_class": ifc_class,
                    "missing_properties": missing_props,
                    "severity": rule.get("severity", "Warning"),
                    "discipline": rule.get("discipline", "Bilinmiyor")
                })

    # 4. Sonuçları değerlendir
    is_valid = len(compliance_errors) == 0
    
    return {
        "status": "success" if is_valid else "failed",
        "is_valid": is_valid,
        "errors": compliance_errors
    }

if __name__ == "__main__":
    # Test bloğu
    # result = validate_ifc_against_bep("ornek_model.ifc", "src/kavram/core/bep_rules.json")
    # print(json.dumps(result, indent=2, ensure_ascii=False))
    pass
