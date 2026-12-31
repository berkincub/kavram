from kavram.defender.data.external_loaders import SKABLoader, BDG2Loader
from kavram.defender.data.energyplus_simulator import EnergyPlusSimulator
from adversarial_agent.physics_validator import ThermoValidator
from adversarial_agent.physics_mocker import PhysicsConstrainedAdversarialSimulator
from kavram.defender.models.domain_adaptation.mmd_aligner import MMDAligner
import pandas as pd

def run_alignment_pipeline():
    print("==========================================================")
    print("  BiRNN-GCN Facility: SOTA Domain Adaptation Pipeline")
    print("==========================================================\n")

    print("--- 1. KATMAN: Gerçek Dünya Verisi (Transfer Learning) ---")
    bdg2 = BDG2Loader().fetch_building_data('Bear_education_Kari')
    skab = SKABLoader().load_and_preprocess()
    print(f"BDG2 Verisi: {len(bdg2)} satır, SKAB Verisi: {len(skab)} satır.\n")
    
    print("--- 2. KATMAN: Fizik Simülasyonu (NREL EnergyPlus) ---")
    simulator = EnergyPlusSimulator(floor_plan_idf='birnn_facility.idf')
    sim_data = simulator.run_scenario_batch(n=5000)
    print(f"EnergyPlus: Termodinamik kurallara uygun {len(sim_data)} senaryo simüle edildi.\n")
    
    print("--- 3. KATMAN: Evcilleştirilmiş Sentetik Veri (Physics-Constrained AdversarialSimulator) ---")
    validator = ThermoValidator()
    mocker = PhysicsConstrainedAdversarialSimulator(validator=validator)
    mocker_data = mocker.generate(n=2000)
    print(f"AdversarialSimulator: Sadece fizik kurallarından geçen {len(mocker_data)} senaryo üretildi.\n")
    
    print("--- 4. KATMAN: MMD Hizalama (Domain Adaptation) ---")
    # Gerçek uygulamada DataFrame'ler PyTorch tensörüne dönüşür
    aligner = MMDAligner(input_dim=10) 
    
    combined_data_sources = [bdg2, skab, sim_data, mocker_data]
    aligned_latent_spaces = aligner.fit_transform(combined_data_sources)
    
    print(f"\n[BAŞARI] Toplamda {len(bdg2) + len(skab) + len(sim_data) + len(mocker_data)} veri satırı tek bir latent uzayda hizalandı!")
    print("BiRNN-GCN artık N=24 değil, N≈10.000+ boyutlu, fiziksel geçerliliği olan SOTA bir veri setiyle çalışıyor.")

if __name__ == "__main__":
    run_alignment_pipeline()
