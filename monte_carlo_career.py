import numpy as np
import scipy.stats as stats

# --- KABULLER (ASSUMPTIONS) ---
# Simülasyon Sayısı: 100,000 iterasyon
N_SIMULATIONS = 100000

# 1. Senaryo A (Geleneksel Yol - Lansman Yok)
# Kabuller: Standart bir yeni mezun mühendisin 5 yıllık birikimli getirisi (Birim: Keyfi Değer/Utility veya Bin $)
# Dağılım: Normal Dağılım. Ortanca maaş artışı stabil ama limitli.
mu_A = 100  # Ortalama 5 yıllık getiri/kariyer skoru
sigma_A = 15  # Standart sapma (Düşük varyans, güvenli ama sıradan)

# 2. Senaryo B (Kavram Lansmanı Yapıldı)
# Kabuller: Lansmanın doğası gereği getiriler asimetriktir (Log-Normal veya Pareto benzeri uç değerler barındırır).
# İhtimaller matrisi:
# - %60 İhtimal: Lansman beklenen etkiyi yaratmaz. Getiri, Senaryo A ile aynı olur (100 birim).
# - %30 İhtimal: "Premium/Ar-Ge" iş teklifi. Geleneksel mühendislik yerine teknoloji maaşı. (Ortalama 250 birim)
# - %9 İhtimal: Danışmanlık veya Seed (Tohum) Yatırımı. (Ortalama 800 birim)
# - %1 İhtimal: Acqui-hire (Satın alım) veya Seri A yatırımı (Tail-risk / Black Swan pozitif). (Ortalama 5000 birim)

def simulate_scenario_a():
    # Normal dağılım (Güvenli ama tavanı düşük)
    return np.random.normal(loc=mu_A, scale=sigma_A, size=N_SIMULATIONS)

def simulate_scenario_b():
    results = np.zeros(N_SIMULATIONS)
    random_probs = np.random.random(N_SIMULATIONS)
    
    # %60 İhtimal: Etkisiz (Senaryo A'ya geri dönüş)
    mask_fail = random_probs < 0.60
    results[mask_fail] = np.random.normal(loc=mu_A, scale=sigma_A, size=np.sum(mask_fail))
    
    # %30 İhtimal: Premium İş
    mask_premium = (random_probs >= 0.60) & (random_probs < 0.90)
    results[mask_premium] = np.random.normal(loc=250, scale=50, size=np.sum(mask_premium))
    
    # %9 İhtimal: Danışmanlık / Tohum Yatırım
    mask_seed = (random_probs >= 0.90) & (random_probs < 0.99)
    # Log-normal dağılım kullanıyoruz çünkü yatırım çarpanları asimetriktir
    results[mask_seed] = np.random.lognormal(mean=np.log(800), sigma=0.5, size=np.sum(mask_seed))
    
    # %1 İhtimal: Acqui-hire / Büyük Çıkış
    mask_unicorn = random_probs >= 0.99
    results[mask_unicorn] = np.random.lognormal(mean=np.log(5000), sigma=0.8, size=np.sum(mask_unicorn))
    
    return results

# --- SİMÜLASYONUN ÇALIŞTIRILMASI ---
np.random.seed(42) # Tekrarlanabilirlik için

results_a = simulate_scenario_a()
results_b = simulate_scenario_b()

# --- İSTATİSTİKSEL ÇIKTILAR ---
print("="*50)
print(" MONTE CARLO KARİYER SİMÜLASYONU (100.000 İterasyon)")
print("="*50)

print("\n--- SENARYO A: GELENEKSEL YOL (Lansman Yok) ---")
print(f"Beklenen Değer (Ortalama): {np.mean(results_a):.2f} birim")
print(f"Medyan (Ortanca):          {np.median(results_a):.2f} birim")
print(f"Standart Sapma (Risk):     {np.std(results_a):.2f}")
print(f"Maksimum Potansiyel (99. Yüzdelik): {np.percentile(results_a, 99):.2f} birim")

print("\n--- SENARYO B: KAVRAM LANSMANI ---")
print(f"Beklenen Değer (Ortalama): {np.mean(results_b):.2f} birim")
print(f"Medyan (Ortanca):          {np.median(results_b):.2f} birim")
print(f"Standart Sapma (Risk/Volatilite): {np.std(results_b):.2f}")
print(f"Maksimum Potansiyel (99. Yüzdelik): {np.percentile(results_b, 99):.2f} birim")

print("\n--- MATEMATİKSEL KARAR MATRİSİ ---")
ev_diff = (np.mean(results_b) - np.mean(results_a)) / np.mean(results_a) * 100
print(f"Lansmanın Getirdiği Net Beklenen Değer Artışı: +%{ev_diff:.2f}")

downside = np.sum(results_b < (np.mean(results_a) - np.std(results_a))) / N_SIMULATIONS * 100
print(f"Lansman Kaynaklı 'Sıradan Mühendisliğin Altına Düşme' İhtimali: %{downside:.2f}")

print("="*50)
