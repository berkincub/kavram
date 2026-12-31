"""
cross_discipline/full_validation.py — Comprehensive Regression & Consistency Test Suite
========================================================================================
Runs automated regression tests for storey matching, space matching, MEP linking,
and spatial consistency checks.

OUTPUT: cross_discipline/output/full_validation_report.json
"""

import json
import os
import random
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import ifcopenshell

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from kavram.integrations.cross_discipline.storey_matcher import match_storeys
from kavram.integrations.cross_discipline.space_matcher import match_spaces
from kavram.integrations.cross_discipline.mep_linker import link_mep_to_arch


def run_full_validation() -> dict:
    start_time = time.time()
    
    test_results = []
    
    arch_path = ROOT_DIR / "inputs" / "ifc" / "NBU_MedicalClinic_Arch-Optimized.ifc"
    hvac_path = ROOT_DIR / "inputs" / "ifc" / "NBU_MedicalClinic_Eng-HVAC.ifc"
    
    print("======================================================================")
    print("ÇAPRAZ DİSİPLİN (CROSS_DISCIPLINE) KAPSAMLI DOĞRULAMA PAKETİ")
    print("======================================================================")

    # -------------------------------------------------------------------------
    # TEST 1: DOSYA BÜTÜNLÜĞÜ TESTİ
    # -------------------------------------------------------------------------
    print("\n[TEST 1/6] Dosya Bütünlüğü ve Parse Kontrolü...")
    t1_pass = True
    t1_details = ""
    model_arch = None
    model_hvac = None
    
    if not arch_path.exists() or not hvac_path.exists():
        t1_pass = False
        t1_details = "IFC dosyalarından biri veya ikisi yerinde yok."
    else:
        try:
            model_arch = ifcopenshell.open(str(arch_path))
            model_hvac = ifcopenshell.open(str(hvac_path))
            t1_details = f"Arch ({arch_path.stat().st_size:,} bytes) ve HVAC ({hvac_path.stat().st_size:,} bytes) başarıyla açıldı."
        except Exception as e:
            t1_pass = False
            t1_details = f"Parse hatası: {e}"

    print(f"  Durum: {'[PASS] ✅' if t1_pass else '[FAIL] ❌'}")
    print(f"  Detay: {t1_details}")
    test_results.append({
        "test_name": "File Integrity Test",
        "status": "PASS" if t1_pass else "FAIL",
        "details": t1_details
    })

    if not t1_pass:
        print("❌ Dosya okuma başarısız olduğu için sonraki testler iptal edildi.")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # TEST 2: STOREY MATCHER REGRESYON TESTİ
    # -------------------------------------------------------------------------
    print("\n[TEST 2/6] Storey Matcher Regresyon Testi...")
    storey_matches = match_storeys(model_arch, model_hvac, tolerance=0.01)
    matched_storeys_count = len(storey_matches)
    
    # Check expected 4 storeys
    t2_pass = (matched_storeys_count == 4)
    t2_details = f"Eşleşen Kat Sayısı: {matched_storeys_count} / 4 beklenen."
    
    print(f"  Durum: {'[PASS] ✅' if t2_pass else '[FAIL] ❌'}")
    print(f"  Detay: {t2_details}")
    for a_st, b_st in storey_matches.items():
        print(f"    * {a_st} <--> {b_st}")
        
    test_results.append({
        "test_name": "Storey Matcher Regression Test",
        "status": "PASS" if t2_pass else "FAIL",
        "measured_value": matched_storeys_count,
        "expected_range": "4 == 4",
        "details": t2_details,
        "matches": storey_matches
    })

    # -------------------------------------------------------------------------
    # TEST 3: SPACE MATCHER REGRESYON TESTİ
    # -------------------------------------------------------------------------
    print("\n[TEST 3/6] Space Matcher Regresyon Testi...")
    space_results = match_spaces(model_arch, model_hvac)
    match_rate = space_results["match_rate"]
    
    t3_pass = (80.0 <= match_rate <= 100.0)
    t3_details = f"Oda Kapsama Oranı: %{match_rate:.2f} (Beklenen: %80.0 - %100.0). " \
                 f"Sadece Arch: {len(space_results['only_in_a'])}, Sadece HVAC: {len(space_results['only_in_b'])}."
                 
    print(f"  Durum: {'[PASS] ✅' if t3_pass else '[FAIL] ❌'}")
    print(f"  Detay: {t3_details}")
    test_results.append({
        "test_name": "Space Matcher Regression Test",
        "status": "PASS" if t3_pass else "FAIL",
        "measured_value": round(match_rate, 2),
        "expected_range": "%80.0 - %100.0",
        "details": t3_details,
        "only_in_a_count": len(space_results["only_in_a"]),
        "only_in_b_count": len(space_results["only_in_b"])
    })

    # -------------------------------------------------------------------------
    # TEST 4: MEP LINKER REGRESYON TESTİ
    # -------------------------------------------------------------------------
    print("\n[TEST 4/6] MEP Linker Regresyon Testi...")
    mep_links = link_mep_to_arch(model_arch, model_hvac, space_results)
    
    total_mep = len(mep_links)
    matched_mep = sum(1 for item in mep_links if item["match_method"] == "direct_name_match")
    overall_link_rate = (matched_mep / total_mep * 100.0) if total_mep > 0 else 0.0

    # Specifically measure IfcFlowTerminal match rate
    terminals = [item for item in mep_links if item["element_type"] == "IfcFlowTerminal"]
    total_terminals = len(terminals)
    matched_terminals = sum(1 for item in terminals if item["match_method"] == "direct_name_match")
    terminal_link_rate = (matched_terminals / total_terminals * 100.0) if total_terminals > 0 else 0.0

    # Expected: total ~3700 (3515 to 3885), overall link rate >= 40%
    count_ok = (3515 <= total_mep <= 3885)
    rate_ok = (overall_link_rate >= 40.0)
    t4_pass = count_ok and rate_ok
    
    t4_details = f"Toplam MEP Elemanı: {total_mep:,} (Beklenen: 3700 ±%5), " \
                 f"Genel Bağlantı Oranı: %{overall_link_rate:.2f} (Beklenen >= %40.0). " \
                 f"IfcFlowTerminal (Kritik Terminal) Bağlantı Oranı: %{terminal_link_rate:.2f} ({matched_terminals}/{total_terminals})."

    print(f"  Durum: {'[PASS] ✅' if t4_pass else '[FAIL] ❌'}")
    print(f"  Detay: {t4_details}")
    test_results.append({
        "test_name": "MEP Linker Regression Test",
        "status": "PASS" if t4_pass else "FAIL",
        "total_mep_elements": total_mep,
        "overall_link_rate_pct": round(overall_link_rate, 2),
        "terminal_elements_count": total_terminals,
        "terminal_link_rate_pct": round(terminal_link_rate, 2),
        "expected_range": "Total ~3700 ±5%, Rate >= 40%",
        "details": t4_details
    })

    # -------------------------------------------------------------------------
    # TEST 5: TUTARLILIK ÇAPRAZ KONTROLÜ
    # -------------------------------------------------------------------------
    print("\n[TEST 5/6] Tutarlılık Çapraz Kontrolü (GUID & Kat Doğrulaması)...")
    
    # Extract all valid Arch space GUIDs
    arch_space_guids = set(sp.GlobalId for sp in model_arch.by_type("IfcSpace"))
    
    # 5a. Check ghost GUIDs
    ghost_guids = []
    matched_records = [item for item in mep_links if item["match_method"] == "direct_name_match"]
    for record in matched_records:
        aguid = record["matched_arch_space_guid"]
        if aguid not in arch_space_guids:
            ghost_guids.append(aguid)

    ghost_ok = (len(ghost_guids) == 0)

    # 5b. Sample 20 matched elements for Storey consistency
    random.seed(42)
    sample_size = min(20, len(matched_records))
    sample_records = random.sample(matched_records, sample_size)
    
    # Map Arch space GUID -> Storey Name in Arch
    rel_arch_contained = model_arch.by_type("IfcRelContainedInSpatialStructure")
    space_guid_to_arch_storey = {}
    for rel in rel_arch_contained:
        structure = rel.RelatingStructure
        if structure and structure.is_a("IfcBuildingStorey"):
            st_name = structure.Name
            for elem in rel.RelatedElements:
                if elem.is_a("IfcSpace"):
                    space_guid_to_arch_storey[elem.GlobalId] = st_name

    # Map HVAC space GUID / storey -> Storey Name in HVAC
    rel_hvac_contained = model_hvac.by_type("IfcRelContainedInSpatialStructure")
    hvac_elem_to_containing_name = {}
    hvac_space_to_storey = {}
    
    for rel in rel_hvac_contained:
        structure = rel.RelatingStructure
        if structure:
            st_name = structure.Name
            if structure.is_a("IfcBuildingStorey"):
                for elem in rel.RelatedElements:
                    if elem.is_a("IfcSpace"):
                        hvac_space_to_storey[elem.GlobalId] = st_name
            for elem in rel.RelatedElements:
                hvac_elem_to_containing_name[elem.GlobalId] = st_name

    inconsistencies = []
    for rec in sample_records:
        eguid = rec["element_guid"]
        aspace_guid = rec["matched_arch_space_guid"]
        aspace_name = rec["matched_arch_space_name"]
        
        # If element is contained in an HVAC space, resolve that space's storey in HVAC
        containing_struct = hvac_elem_to_containing_name.get(eguid, "")
        
        # Resolve Arch storey of matched space
        arch_st = space_guid_to_arch_storey.get(aspace_guid, "Unknown_Arch_Storey")
        
        # Room prefix convention check (1xx = First Floor, 2xx = Second Floor)
        expected_floor = "First Floor" if aspace_name.startswith("1") else ("Second Floor" if aspace_name.startswith("2") else None)
        
        if expected_floor and arch_st != "Unknown_Arch_Storey" and arch_st != expected_floor:
            inconsistencies.append({
                "element_name": rec["element_name"],
                "space_name": aspace_name,
                "expected_floor": expected_floor,
                "arch_storey": arch_st
            })

    t5_pass = ghost_ok and (len(inconsistencies) == 0)
    t5_details = f"Hayalet GUID Sayısı: {len(ghost_guids)} (Beklenen: 0), " \
                 f"20 Elemanlık Kat Tutarsızlığı Sayısı: {len(inconsistencies)}."

    print(f"  Durum: {'[PASS] ✅' if t5_pass else '[FAIL] ❌'}")
    print(f"  Detay: {t5_details}")
    test_results.append({
        "test_name": "Consistency Cross-Check",
        "status": "PASS" if t5_pass else "FAIL",
        "ghost_guids_count": len(ghost_guids),
        "sampled_inconsistencies_count": len(inconsistencies),
        "details": t5_details,
        "inconsistencies_sample": inconsistencies
    })

    # -------------------------------------------------------------------------
    # TEST 6: PERFORMANS / SÜRE ÖLÇÜMÜ
    # -------------------------------------------------------------------------
    elapsed_sec = round(time.time() - start_time, 2)
    t6_pass = (elapsed_sec <= 30.0)  # Expect under 30 seconds
    t6_details = f"Toplam İşlem Süresi: {elapsed_sec} saniye."

    print(f"\n[TEST 6/6] Performans Ölçümü...")
    print(f"  Durum: {'[PASS] ✅' if t6_pass else '[FAIL] ❌'}")
    print(f"  Detay: {t6_details}")
    test_results.append({
        "test_name": "Performance Measurement",
        "status": "PASS" if t6_pass else "FAIL",
        "elapsed_seconds": elapsed_sec,
        "expected_range": "<= 30.0 sec",
        "details": t6_details
    })

    # -------------------------------------------------------------------------
    # TEST 7: ÖZET RAPOR VE JSON KAYDI
    # -------------------------------------------------------------------------
    overall_pass = all(res["status"] == "PASS" for res in test_results)
    
    print("\n======================================================================")
    print("ÇAPRAZ DİSİPLİN (CROSS_DISCIPLINE) DOĞRULAMA TEST ÖZETİ")
    print("======================================================================")
    print(f"{'Test Adı':<35} | {'Durum':<10} | Ölçülen / Detay")
    print("-" * 70)
    for res in test_results:
        print(f"{res['test_name']:<35} | {res['status']:<10} | {res['details']}")
    print("-" * 70)
    print(f"GENEL SONUÇ: {'TÜM TESTLER BAŞARILI (PASS) ✅' if overall_pass else 'TEST BAŞARISIZ (FAIL) ❌'}")
    print("======================================================================")

    # Save output JSON
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "full_validation_report.json"

    full_report = {
        "overall_status": "PASS" if overall_pass else "FAIL",
        "total_execution_seconds": elapsed_sec,
        "test_results": test_results
    }

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print(f"✅ Rapor JSON olarak kaydedildi: {report_file}\n")
    return full_report


if __name__ == "__main__":
    run_full_validation()
