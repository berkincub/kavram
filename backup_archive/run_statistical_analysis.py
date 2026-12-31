import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import os


# ── Yardımcı fonksiyonlar: Moran's I ve Granger Nedenselliği ─────────────────


def _morans_i(values: np.ndarray, W: np.ndarray) -> tuple:
    """
    Moran's I uzamsal otokorelasyon istatistiği.

    Ref: Moran, P.A.P. (1950) "Notes on Continuous Stochastic Phenomena",
         Biometrika 37(1-2), pp.17-23.

    Formul: I = (N / W_sum) * (z^T W z) / (z^T z)
    Burada z = merkezi değer vektörü, W = uzamsal ağırlık matrisi.

    Args:
        values: [N,] anomali skoru dizisi.
        W:      [N,N] uzamsal komşuluk matrisi (0/1 veya ağırlıklı).

    Returns:
        (I, z_score, p_value) tuple.
    """
    n = len(values)
    if n < 3:
        return 0.0, 0.0, 1.0
    z = values - np.mean(values)
    W_sum = np.sum(W)
    if W_sum == 0:
        return 0.0, 0.0, 1.0
    I = (n / W_sum) * (z @ W @ z) / (z @ z + 1e-12)
    EI = -1.0 / (n - 1)
    n2 = n * n
    S1 = 0.5 * np.sum((W + W.T) ** 2)
    S2 = np.sum((np.sum(W, axis=1) + np.sum(W, axis=0)) ** 2)
    k4 = np.sum(z ** 4) / n
    k2 = np.sum(z ** 2) / n
    b2 = k4 / (k2 ** 2 + 1e-12)
    A = n * ((n2 - 3 * n + 3) * S1 - n * S2 + 3 * W_sum ** 2)
    C = b2 * ((n2 - n) * S1 - 2 * n * S2 + 6 * W_sum ** 2)
    D = ((n - 1) * (n - 2) * (n - 3) * W_sum ** 2)
    VI = (A - C) / (D + 1e-12) - EI ** 2
    VI = max(VI, 1e-12)
    z_score = (I - EI) / np.sqrt(VI)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    return float(I), float(z_score), float(p_value)


def _granger_causality_numpy(x: np.ndarray, y: np.ndarray, max_lag: int = 3) -> tuple:
    """
    Granger nedenselliği — saf NumPy VAR tabanlı gecikmeli OLS.

    Ref: Granger, C.W.J. (1969) "Investigating Causal Relations by Econometric
         Models and Cross-spectral Methods", Econometrica 37(3), pp.424-438.

    H0: x, y'yi Granger-nedeni değildir (kısıtlı model).
    H_a: x, gecikmiş değerleriyle y'nin tahminini iyileştirir (kısıtsız model).

    F = ((RSS_r - RSS_u) / lag) / (RSS_u / (n - 2*lag - 1))
    p_value = 1 - F_cdf(F, lag, n-2*lag-1)

    Args:
        x: Bağımsız zaman serisi ("neden" adayı).
        y: Bağımlı zaman serisi ("etki" adayı).
        max_lag: Dahil edilecek maksimum gecikme sayısı.

    Returns:
        (f_stat, p_value, best_lag) tuple.
    """
    n = len(y)
    if n < 2 * max_lag + 10:
        return 0.0, 1.0, 0
    best_f, best_p, best_lag = 0.0, 1.0, 1
    for lag in range(1, max_lag + 1):
        n_eff = n - lag
        if n_eff < lag + 5:
            continue
        Y = y[lag:]
        X_r = np.column_stack([y[lag - k - 1: n - k - 1] for k in range(lag)])
        X_r = np.column_stack([np.ones(n_eff), X_r])
        X_u = np.column_stack([
            X_r,
            *[x[lag - k - 1: n - k - 1] for k in range(lag)]
        ])
        try:
            beta_r, *_ = np.linalg.lstsq(X_r, Y, rcond=None)
            beta_u, *_ = np.linalg.lstsq(X_u, Y, rcond=None)
            Y_hat_r = X_r @ beta_r
            Y_hat_u = X_u @ beta_u
            rss_r_val = np.sum((Y - Y_hat_r) ** 2)
            rss_u_val = np.sum((Y - Y_hat_u) ** 2)
            df1 = lag
            df2 = n_eff - 2 * lag - 1
            if df2 < 1 or rss_u_val < 1e-12:
                continue
            F = ((rss_r_val - rss_u_val) / df1) / (rss_u_val / df2)
            p = 1.0 - stats.f.cdf(F, df1, df2)
            if F > best_f:
                best_f, best_p, best_lag = float(F), float(p), lag
        except Exception:
            continue
    return best_f, best_p, best_lag


# ── Script entry point ────────────────────────────────────────────────────────
# Helper functions above (_morans_i, _granger_causality_numpy) are importable.
# All CSV-reading and analysis logic runs only when executed as a script.

if __name__ == "__main__":
    # Create output folder for visualizations
    os.makedirs("outputs/analysis_plots", exist_ok=True)

    # Load data
    from kavram.core.config import mas_cfg
    df = pd.read_csv(mas_cfg.friday.powerbi_csv_path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.sort_values('Timestamp').reset_index(drop=True)

    # Prefer calibrated impact if available so analysis aligns with audit tests.
    impact_col = 'impact_calibrated' if 'impact_calibrated' in df.columns else 'Impact_Magnitude'
    impact_data = df[impact_col]

    results = []

    # 1. Shapiro-Wilk normallik testi
    stat_sw, p_sw = stats.shapiro(impact_data)
    results.append(f"1. Shapiro-Wilk Normallik Testi ({impact_col}):\n   W={stat_sw:.4f}, p={p_sw:.4e}\n   Yorum: p < 0.05 ise veriler normal dağılmamaktadır. Anomali senaryolarında genelde veriler çarpık dağılır.")

    # 2. Kolmogorov-Smirnov normallik testi
    stat_ks, p_ks = stats.kstest(stats.zscore(impact_data), 'norm')
    results.append(f"2. Kolmogorov-Smirnov Normallik Testi ({impact_col}):\n   D={stat_ks:.4f}, p={p_ks:.4e}\n   Yorum: p < 0.05 ise standart normal dağılımdan anlamlı şekilde sapma vardır.")

    # 3. Binom bias testi (eşik: Impact >= 9.0)
    n_total = len(impact_data)
    n_high_impact = np.sum(impact_data >= 9.0)
    stat_binom = stats.binomtest(n_high_impact, n_total, p=0.5, alternative='two-sided')
    results.append(f"3. Binom Bias Testi (Eşik: {impact_col} >= 9.0):\n   Kritik Vaka Oranı: {n_high_impact}/{n_total} ({(n_high_impact/n_total)*100:.1f}%)\n   p={stat_binom.pvalue:.4e}\n   Yorum: p < 0.05 ise sistemde %50'den sapma vardır (Aşırı kritik veya düşük olay bias'ı).")

    # 4. Mann-Whitney U — dalga karşılaştırması
    half_idx = n_total // 2
    wave1 = impact_data.iloc[:half_idx]
    wave2 = impact_data.iloc[half_idx:]
    stat_mwu, p_mwu = stats.mannwhitneyu(wave1, wave2)
    results.append(f"4. Mann-Whitney U Testi (Zaman Serisi 1. Dalga vs 2. Dalga):\n   U={stat_mwu:.1f}, p={p_mwu:.4e}\n   Yorum: İlk periyot ile ikinci periyot arasında medyan etki (Impact) büyüklüğü açısından anlamlı fark olup olmadığını gösterir.")

    # 5. Chi-Square — tehdit vektörü homojenliği
    threat_counts = df['Threat_Vector'].value_counts()
    if threat_counts.var() == 0 or len(threat_counts) < 2:
        stat_chi2, p_chi2 = 0.0, 1.0
        results.append(f"5. Chi-Square Tehdit Vektörü Homojenlik Testi:\n   Chi2=0.0000 (Eşit dağılım), p=1.0000\n   Yorum: Tüm tehdit vektörleri eşit sayıda — homojen dağılım.")
    else:
        stat_chi2, p_chi2 = stats.chisquare(threat_counts)
        results.append(f"5. Chi-Square Tehdit Vektörü Homojenlik Testi:\n   Chi2={stat_chi2:.4f}, p={p_chi2:.4e}\n   Yorum: Tehdit tipleri eşit mi dağılıyor? p < 0.05 ise bazı tehdit vektörleri diğerlerinden çok daha baskındır.")

    # 6. Shannon Entropy — şiddet seviyesi çeşitliliği
    def entropy(series):
        p_data = series.value_counts() / len(series)
        return -np.sum(p_data * np.log2(p_data + 1e-9))
    ent_severity = entropy(df['Severity_Max'])
    results.append(f"6. Shannon Entropy (Şiddet Çeşitliliği):\n   H={ent_severity:.4f}\n   Yorum: Yüksek entropy, farklı şiddet seviyelerinin karmaşıklığını ve düzensizliğini; düşük entropy ise tek bir şiddet seviyesinin domine ettiğini gösterir.")

    # 7. Kruskal-Wallis — tehdit tipi vs Impact
    threat_groups = [g['Impact_Magnitude'].values for _, g in df.groupby('Threat_Vector') if len(g) >= 2]
    if len(threat_groups) >= 2:
        stat_kw, p_kw = stats.kruskal(*threat_groups)
        results.append(f"7. Kruskal-Wallis Testi (Tehdit Tipi vs Impact_Magnitude):\n   H={stat_kw:.4f}, p={p_kw:.4e}\n   Yorum: p < 0.05 ise farklı tehdit vektörlerinin yarattığı hasar/etki boyutları arasında istatistiksel fark vardır.")
    else:
        results.append("7. Kruskal-Wallis Testi: Yetersiz grup sayısı (< 2 grup) — test atlandı.")

    # 8. Spearman rho — KG büyüme korelasyonu
    stat_spearman, p_spearman = stats.spearmanr(df['KG_Entity_Count'], impact_data)
    results.append(f"8. Spearman Rank Korelasyonu (KG_Entity_Count vs Impact_Magnitude):\n   rho={stat_spearman:.4f}, p={p_spearman:.4e}\n   Yorum: Bilgi grafiğindeki varlık sayısı arttıkça etkinin büyüme/küçülme eğilimi.")

    # 9. K-Means kümeleme (optimal K=2)
    features = df[['Impact_Magnitude', 'KG_Entity_Count']].fillna(0)
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(features)
    cluster_centers = kmeans.cluster_centers_
    results.append(f"9. K-Means Kümeleme (K=2 - Impact ve KG_Entity_Count):\n   Merkezler (Centroids):\n   Küme 0: Impact={cluster_centers[0][0]:.2f}, KG_Count={cluster_centers[0][1]:.2f}\n   Küme 1: Impact={cluster_centers[1][0]:.2f}, KG_Count={cluster_centers[1][1]:.2f}\n   Yorum: Vakalar, genellikle etki seviyeleri ve karmaşıklıkları bakımından 2 ayrı kümeye ayrılabilir.")

    # 10. Lag-1, Lag-2, Lag-3 otokorelasyon
    lag1_corr = impact_data.autocorr(lag=1)
    lag2_corr = impact_data.autocorr(lag=2)
    lag3_corr = impact_data.autocorr(lag=3)
    results.append(
        f"10. Lag-1/2/3 Otokorelasyon (Zaman Serisinde Impact):\n"
        f"    Lag-1: r={lag1_corr:.4f}\n"
        f"    Lag-2: r={lag2_corr:.4f}\n"
        f"    Lag-3: r={lag3_corr:.4f}\n"
        f"    Yorum: Lag-1>0 trend, Lag-2/3>0 kalıcı otokorelasyon, <0 dalgalanma gösterir."
    )

    # 11. Z-skoru aykırı değer analizi
    df['Z_Score_Impact'] = stats.zscore(impact_data)
    outliers = df[np.abs(df['Z_Score_Impact']) > 3]
    results.append(f"11. Z-Skoru Aykırı Değer Analizi (|Z| > 3):\n    Toplam Aykırı Değer (Outlier) Sayısı: {len(outliers)}\n    Yorum: Sistem genel normların dışında gerçekleşmiş sıra dışı anomali/kara kuğu (Black Swan) etkinliklerini temsil eder.")

    # 12. Pearson r — Batch Size vs Impact
    if df['Batch_Size'].var() == 0 or impact_data.var() == 0:
        stat_pearson, p_pearson = 0.0, 1.0
        results.append(f"12. Pearson Korelasyonu (Batch Size vs Impact_Magnitude):\n    r=0.0000 (Yetersiz Varyans), p=1.0000\n    Yorum: Veriler sabit olduğu için korelasyon hesaplanamadı.")
    else:
        stat_pearson, p_pearson = stats.pearsonr(df['Batch_Size'], impact_data)
        results.append(f"12. Pearson Korelasyonu (Batch Size vs Impact_Magnitude):\n    r={stat_pearson:.4f}, p={p_pearson:.4e}\n    Yorum: Aynı anda etkilenen node sayısının gruplanması ile etki büyüklüğü arasındaki lineer ilişkiyi verir.")

    # 13. Moran's I — Uzamsal Otokorelasyon
    # Ref: Moran (1950) Biometrika
    n_moran = min(len(impact_data), 100)
    values_m = impact_data.iloc[:n_moran].values.astype(np.float64)
    W_1d = np.zeros((n_moran, n_moran), dtype=np.float64)
    for i in range(n_moran - 1):
        W_1d[i, i + 1] = 1.0
        W_1d[i + 1, i] = 1.0
    moran_I, moran_z, moran_p = _morans_i(values_m, W_1d)
    results.append(
        f"13. Moran's I Uzamsal Otokorelasyon (Ilk {n_moran} rapor):\n"
        f"    I={moran_I:.4f}, Z={moran_z:.4f}, p={moran_p:.4e}\n"
        f"    Yorum: I>0 kumenelme, I<0 dagilim, I~=0 rastgele. "
        f"Ref: Moran (1950) Biometrika."
    )

    # 14. Granger Nedenselliği — KG Büyüme → Impact
    # Ref: Granger (1969) Econometrica
    if 'KG_Entity_Count' in df.columns and len(df) >= 20:
        x_granger = df['KG_Entity_Count'].values.astype(np.float64)
        y_granger = impact_data.values.astype(np.float64)
        g_F, g_p, g_lag = _granger_causality_numpy(x_granger, y_granger, max_lag=3)
        results.append(
            f"14. Granger Nedenselliği (KG_Entity_Count → Impact_Magnitude):\n"
            f"    F={g_F:.4f}, p={g_p:.4e}, En iyi gecikme={g_lag}\n"
            f"    Yorum: p<0.05 ise KG büyümesi Impact büyümesinin Granger-nedenidir. "
            f"Ref: Granger (1969) Econometrica."
        )
    else:
        results.append("14. Granger Nedenselliği: Yetersiz veri (n<20) — test atlandı.")

    print("\n" + "="*50)
    print("İSTATİSTİKSEL ANALİZ RAPORU (POWERBI_FEED.CSV)")
    print("="*50)

    with open('outputs/analysis_results.txt', 'w', encoding='utf-8') as f:
        f.write("=== ISTATISTIKSEL ANALIZ RAPORU ===\n\n")
        for r in results:
            safe_r = r.encode('utf-8', errors='replace').decode('utf-8')
            try:
                print(safe_r)
            except UnicodeEncodeError:
                print(safe_r.encode('ascii', errors='replace').decode('ascii'))
            print("-" * 50)
            f.write(r + "\n")
            f.write("-" * 50 + "\n")

    print("\nRapor 'outputs/analysis_results.txt' olarak kaydedildi.")

    # ================= Görselleştirmeler (Plots) =================
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Dağılım ve Normallik
    plt.figure(figsize=(10, 6))
    sns.histplot(impact_data, kde=True, bins=20, color='crimson')
    plt.title('Impact Magnitude Dağılımı (Normallik Analizi)')
    plt.xlabel('Impact Magnitude')
    plt.ylabel('Frekans')
    plt.savefig("outputs/analysis_plots/1_Impact_Distribution.png", dpi=300)
    plt.close()

    # 2. Threat Vector Dağılımı
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, y='Threat_Vector', order=df['Threat_Vector'].value_counts().index, palette='viridis')
    plt.title('Tehdit Vektörü Dağılımı (Homojenlik)')
    plt.xlabel('Sayı')
    plt.ylabel('Tehdit Vektörü')
    plt.savefig("outputs/analysis_plots/2_Threat_Vector_Distribution.png", dpi=300)
    plt.close()

    # 3. K-Means Clusters
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='Impact_Magnitude', y='KG_Entity_Count', hue='Cluster', palette='Set1', s=100)
    plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], s=300, c='black', marker='X', label='Centroids')
    plt.title('K-Means Kümeleme (K=2) [Impact vs KG Entity Count]')
    plt.legend()
    plt.savefig("outputs/analysis_plots/3_KMeans_Clusters.png", dpi=300)
    plt.close()

    # 4. Boxplot: Threat Vector vs Impact
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df, x='Impact_Magnitude', y='Threat_Vector', palette='plasma')
    plt.title('Tehdit Tipi vs Impact Magnitude (Kruskal-Wallis)')
    plt.savefig("outputs/analysis_plots/4_Threat_vs_Impact_Boxplot.png", dpi=300)
    plt.close()

    # 5. Zaman Serisi ve Lag
    plt.figure(figsize=(14, 5))
    plt.plot(df['Timestamp'], df['Impact_Magnitude'], marker='o', linestyle='-', color='dodgerblue', alpha=0.7)
    plt.axvline(df['Timestamp'].iloc[half_idx], color='red', linestyle='--', label='Dalga Ayrımı')
    plt.title('Impact Magnitude Zaman Serisi ve Dalga Karşılaştırması')
    plt.xlabel('Zaman')
    plt.ylabel('Impact Magnitude')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/analysis_plots/5_Time_Series_Waves.png", dpi=300)
    plt.close()

    # 6. Batch Size vs Impact
    plt.figure(figsize=(10, 6))
    sns.regplot(data=df, x='Batch_Size', y='Impact_Magnitude', scatter_kws={'alpha': 0.6}, line_kws={'color': 'red'})
    plt.title(f'Batch Size vs Impact Magnitude (Pearson r={stat_pearson:.2f})')
    plt.savefig("outputs/analysis_plots/6_BatchSize_vs_Impact.png", dpi=300)
    plt.close()

    print("Tüm grafikler başarıyla 'outputs/analysis_plots/' klasörüne PNG olarak kaydedildi.")
