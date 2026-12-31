import os
import shutil
from pathlib import Path

ROOT = Path(__file__).parent

# 1. Klasör İsim Değişiklikleri (Marvel -> Akademik)
DIR_RENAMES = {
    "acps_v5": "inference_engine",
    "Blue_Team_ACPS_V5": "defender_agent",
    "mocker": "adversarial_simulator",
    "Red_Team_Mocker": "adversarial_agent",
    "friday": "semantic_governor",
    "skynet": "mas_orchestrator"
}

# 2. Dosya İçi Metin Değişiklikleri (Büyük/Küçük harf duyarlı)
TEXT_REPLACEMENTS = {
    "Blue_Team_ACPS_V5": "defender_agent",
    "Red_Team_Mocker": "adversarial_agent",
    "acps_v5.": "inference_engine.",
    "mocker.": "adversarial_simulator.",
    "friday.": "semantic_governor.",
    "skynet.": "mas_orchestrator.",
    "from acps_v5 ": "from kavram.inference ",
    "from mocker ": "from kavram.simulator ",
    "from friday ": "from kavram.governor ",
    "from skynet ": "from kavram.orchestrator ",
    "import acps_v5": "import kavram.inference",
    "import mocker": "import kavram.simulator",
    "import friday": "import kavram.governor",
    "import skynet": "import kavram.orchestrator",
    "run_acps_v5": "run_inference_engine",
    "run_mocker": "run_adversarial_simulator",
    "run_friday": "run_semantic_governor",
    "ACPS_V5": "INFERENCE_ENGINE",
    "MOCKER": "ADVERSARIAL_SIMULATOR",
    "FRIDAY": "SEMANTIC_GOVERNOR",
    "SKYNET": "MAS_ORCHESTRATOR",
    "Skynet": "MasOrchestrator",
    "ACPS_V5": "InferenceEngine",
    "Mocker": "AdversarialSimulator",
    "Friday": "SemanticGovernor",
    "skynet_launch": "orchestrator_launch",
    "skynet_mitigator": "orchestrator_mitigator"
}

# 3. Dosya İsim Değişiklikleri
FILE_RENAMES = {
    "skynet_launch.py": "orchestrator_launch.py",
    "acps_v5_desktop_plan.md": "inference_engine_desktop_plan.md"
}

def apply_refactor():
    print("🚀 Akademik Refactoring Başlatılıyor...\n")

    # Adım 1: Dosya içeriklerini güncelle
    print("1. Dosya içeriklerindeki modül ve sınıf isimleri güncelleniyor...")
    for ext in ["*.py", "*.md", "*.txt", "*.bat"]:
        for file_path in ROOT.rglob(ext):
            if "venv" in file_path.parts or "__pycache__" in file_path.parts or ".git" in file_path.parts:
                continue
            if file_path.name == "academic_refactor.py":
                continue
                
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                original_content = content
                for old_str, new_str in TEXT_REPLACEMENTS.items():
                    content = content.replace(old_str, new_str)
                
                if content != original_content:
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(content)
                    print(f"  [METİN GÜNCELLENDİ] -> {file_path.relative_to(ROOT)}")
            except Exception as e:
                print(f"  [HATA] {file_path} okunamadı/yazılamadı: {e}")

    # Adım 2: Belirli dosya isimlerini güncelle
    print("\n2. Spesifik dosya isimleri değiştiriliyor...")
    for old_name, new_name in FILE_RENAMES.items():
        for file_path in ROOT.rglob(old_name):
            if "venv" in file_path.parts or "__pycache__" in file_path.parts:
                continue
            new_path = file_path.parent / new_name
            try:
                file_path.rename(new_path)
                print(f"  [DOSYA ADI GÜNCELLENDİ] -> {file_path.name} -> {new_name}")
            except Exception as e:
                print(f"  [HATA] Dosya adı değiştirilemedi {file_path}: {e}")

    # Adım 3: Klasör isimlerini güncelle (İçteki klasörler de değişebileceğinden listeye alıp değiştiriyoruz)
    print("\n3. Mimari klasör (Package) isimleri değiştiriliyor...")
    for old_dir, new_dir in DIR_RENAMES.items():
        dir_path = ROOT / old_dir
        if dir_path.exists() and dir_path.is_dir():
            new_path = ROOT / new_dir
            try:
                dir_path.rename(new_path)
                print(f"  [KLASÖR GÜNCELLENDİ] -> {old_dir} -> {new_dir}")
            except Exception as e:
                print(f"  [HATA] Klasör değiştirilemedi {dir_path}: {e}")

    # Özel Durum: mas_orchestrator altındaki skynet_mitigator dosya adını güncelle (eğer kaldıysa)
    old_mitigator = ROOT / "mas_orchestrator" / "skynet_mitigator.py"
    if old_mitigator.exists():
        old_mitigator.rename(ROOT / "mas_orchestrator" / "orchestrator_mitigator.py")
        print(f"  [DOSYA ADI GÜNCELLENDİ] -> skynet_mitigator.py -> orchestrator_mitigator.py")

    print("\n✅ Refactoring tamamlandı! Lütfen sistemin 'academic_refactor.py' ile başarılı dönüştüğünü teyit ediniz.")

if __name__ == "__main__":
    apply_refactor()
