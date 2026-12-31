"""
cross_discipline/run_report.py — Multi-Disciplinary BIM Alignment Test Runner
==============================================================================
Runs storey matching, space matching, and MEP element linking between Architectural
and HVAC IFC models, reporting results and saving JSON output.
"""

import json
import os
import sys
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


def run_cross_discipline_pipeline() -> None:
    arch_path = ROOT_DIR / "inputs" / "ifc" / "NBU_MedicalClinic_Arch-Optimized.ifc"
    hvac_path = ROOT_DIR / "inputs" / "ifc" / "NBU_MedicalClinic_Eng-HVAC.ifc"

    if not arch_path.exists() or not hvac_path.exists():
        print(f"❌ IFC dosyaları bulunamadı: {arch_path} veya {hvac_path}")
        sys.exit(1)

    print("======================================================================")
    print("ÇAPRAZ DİSİPLİN (MİMARİ + HVAC) BİM HİZALAMA VE BAĞLANTI TESTİ")
    print("======================================================================")
    print(f"Mimari Model: {arch_path.name}")
    print(f"HVAC Model:   {hvac_path.name}\n")

    print("[1/3] Parsing IFC models with IfcOpenShell...")
    model_arch = ifcopenshell.open(str(arch_path))
    model_hvac = ifcopenshell.open(str(hvac_path))
    print("  ✅ Parse tamamlandı.")

    # 1. Storey Matching
    print("\n[2/3] Executing Storey Matching (Normalized Elevation)...")
    storey_matches = match_storeys(model_arch, model_hvac, tolerance=0.01)
    print(f"  Kat Eşleşme Sonucu: {len(storey_matches)} kat eşleşti.")
    for a_st, b_st in storey_matches.items():
        print(f"    * Arch Storey '{a_st}'  <-->  HVAC Storey '{b_st}'")

    # 2. Space Matching
    print("\n[3/3] Executing Space Matching & MEP Element Linking...")
    space_results = match_spaces(model_arch, model_hvac)
    matched_count = len(space_results["matched"])
    match_rate = space_results["match_rate"]
    print(f"  Oda Eşleşme Sonucu: {matched_count} / {space_results['total_a_count']} oda eşleşti (Oran: %{match_rate:.2f})")

    # 3. MEP Linking
    mep_links = link_mep_to_arch(model_arch, model_hvac, space_results)
    
    total_mep = len(mep_links)
    matched_mep = sum(1 for item in mep_links if item["match_method"] == "direct_name_match")
    unmatched_mep = total_mep - matched_mep

    print(f"\n======================================================================")
    print("MEP ELEMAN BAĞLANTI SENTEZİ (MEP-LINKER SUMMARY)")
    print("======================================================================")
    print(f"Toplam İşlenen Fiziksel HVAC Elemanı: {total_mep:,} adet")
    print(f"Mimari Odaya Bağlanan Eleman Sayısı:  {matched_mep:,} adet (%{matched_mep/total_mep*100.0:.2f})")
    print(f"Eşleşmeyen / Kat Seviyesinde Eleman: {unmatched_mep:,} adet (%{unmatched_mep/total_mep*100.0:.2f})\n")

    print("--- EŞLEŞEN İLK 15 İÇ TESİSAT ELEMAN ÖRNEĞİ ---")
    matched_samples = [item for item in mep_links if item["match_method"] == "direct_name_match"][:15]
    for idx, sample in enumerate(matched_samples, start=1):
        print(f"  {idx:2d}. Tip: {sample['element_type']:<22} | Adı: {sample['element_name']:<30} | Bağlandığı Oda: {sample['matched_arch_space_name']}")

    # Save output JSON
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "mep_arch_link_report.json"

    report_payload = {
        "metadata": {
            "arch_file": arch_path.name,
            "hvac_file": hvac_path.name,
            "total_arch_spaces": space_results["total_a_count"],
            "total_hvac_spaces": space_results["total_b_count"],
            "matched_spaces_count": matched_count,
            "space_match_rate_pct": round(match_rate, 2),
            "total_mep_elements": total_mep,
            "matched_mep_elements": matched_mep,
            "unmatched_mep_elements": unmatched_mep,
        },
        "storey_matches": storey_matches,
        "mep_link_sample_15": matched_samples,
        "unmatched_spaces_in_arch": space_results["only_in_a"][:20]
    }

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, ensure_ascii=False)

    print(f"\n======================================================================")
    print(f"✅ Rapor JSON olarak kaydedildi: {report_file}")
    print("======================================================================")


if __name__ == "__main__":
    run_cross_discipline_pipeline()
