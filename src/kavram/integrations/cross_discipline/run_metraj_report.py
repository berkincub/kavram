"""
cross_discipline/run_metraj_report.py — Deep BIM Multi-Department Metraj & Property Takeoff Engine
================================================================---------------------------------
Executes deep multi-department IFC extraction and prints/exports comprehensive BOQ reports.
"""

import json
import csv
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from kavram.integrations.cross_discipline.multi_dept_extractor import MultiDeptBIMExtractor


def run_metraj_analysis(ifc_dir: Path = None, output_dir: Path = None) -> None:
    if ifc_dir is None:
        ifc_dir = ROOT_DIR / "inputs" / "ifc"
    if output_dir is None:
        output_dir = Path(__file__).parent / "output"

    output_dir.mkdir(parents=True, exist_ok=True)

    print("========================================================================================")
    print("🏢 İLERİ DÜZEY ÇOKLU DİSİPLİN (ARCH - CON - HVAC) BİM METRAJ & NİTELİK RAPORU MOTORU")
    print("========================================================================================")
    print(f"Tarama Dizini: {ifc_dir}\n")

    extractor = MultiDeptBIMExtractor(ifc_dir)
    report_data = extractor.generate_all_reports()

    print(f"✅ Toplam İşlenen Metraj Elemanı Sayısı: {report_data['summary_total_elements']:,} adet\n")

    md_lines = [
        "# İLERİ DÜZEY BİM ÇOKLU DİSİPLİN METRAJ & NİTELİK RAPORU",
        "",
        f"**Taranan Dizin:** `{ifc_dir}`  ",
        f"**Toplam İşlenen Metraj Elemanı Sayısı:** {report_data['summary_total_elements']:,} adet  ",
        "",
        "---",
        ""
    ]

    csv_rows = [[
        "Departman", "Dosya Adı", "Eleman Türü", "Toplam Adet",
        "Taşıyıcılık (LoadBearing)", "Dış Mekan (IsExternal)",
        "Yangın Dayanımı (FireRating)", "Isı İletim (U-Value)",
        "Akış Debisi (FlowRate)", "Örnek Global IDs"
    ]]

    for dept_name in ["ARCH", "CON", "HVAC"]:
        dept_reports = report_data["departments"].get(dept_name, [])
        print(f"========================================================================================")
        print(f"📂 DEPARTMAN: {dept_name} (Bulunan Model Sayısı: {len(dept_reports)})")
        print(f"========================================================================================")

        md_lines.append(f"## 📂 DEPARTMAN: {dept_name}")
        md_lines.append("")

        if not dept_reports:
            print("  ⚠️ Bu departmana ait IFC modeli bulunamadı.\n")
            md_lines.append("_Bu departmana ait IFC modeli henüz dizinde mevcut değil._\n")
            continue

        for r in dept_reports:
            print(f"📄 Model Dosyası: {r['file_name']} (Toplam Eleman: {r['total_elements']:,})")
            print(f"{'Eleman Türü':<26} | {'Adet':<6} | {'Taşıyıcı':<8} | {'Dış Mekan':<9} | {'Örnek Global ID':<34}")
            print("-" * 92)

            md_lines.append(f"### Model: `{r['file_name']}` (Toplam: {r['total_elements']:,} adet)")
            md_lines.append("")
            md_lines.append("| Eleman Türü | Adet | Taşıyıcı | Dış Mekan | FireRating | U-Value | Örnek Global IDs |")
            md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")

            for item in r["details"]:
                sample_id = item["sample_ids"][0] if item["sample_ids"] else "-"
                first_item_props = item["items"][0]["properties"] if item["items"] else {}

                lb_str  = "Evet" if first_item_props.get("LoadBearing") is True else ("Hayır" if first_item_props.get("LoadBearing") is False else "-")
                ext_str = "Evet" if first_item_props.get("IsExternal") is True else ("Hayır" if first_item_props.get("IsExternal") is False else "-")
                fire_str = str(first_item_props.get("FireRating", "-"))
                u_str    = str(first_item_props.get("ThermalTransmittance", "-"))
                flow_str = str(first_item_props.get("FlowRate", "-"))

                print(f"{item['element_type']:<26} | {item['count']:<6} | {lb_str:<8} | {ext_str:<9} | {sample_id:<34}")

                sample_str = ", ".join(item["sample_ids"][:3])
                md_lines.append(f"| **{item['element_type']}** | {item['count']:,} | {lb_str} | {ext_str} | {fire_str} | {u_str} | `{sample_str}` |")
                
                csv_rows.append([
                    dept_name, r['file_name'], item['element_type'], item['count'],
                    lb_str, ext_str, fire_str, u_str, flow_str, sample_str
                ])

            print("-" * 92 + "\n")
            md_lines.append("")

    md_file  = output_dir / "METRAJ_DETAYLI_RAPOR.md"
    csv_file = output_dir / "METRAJ_DETAYLI_RAPOR.csv"
    json_file = output_dir / "METRAJ_DETAYLI_RAPOR.json"

    with open(md_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    with open(csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    print("========================================================================================")
    print("✅ İLERİ DÜZEY BİM METRAJ RAPORLARI BAŞARIYLA ÜRETİLDİ:")
    print(f"  • Markdown Rapor     : {md_file}")
    print(f"  • CSV Metraj (Excel) : {csv_file}")
    print(f"  • JSON Detay Dosyası : {json_file}")
    print("========================================================================================")


if __name__ == "__main__":
    run_metraj_analysis()
