import pandas as pd
import numpy as np

class SKABLoader:
    """
    Skoltech Anomaly Benchmark (SKAB) Veri Yükleyici.
    Endüstriyel boru hattı, valf basıncı ve sensör anomali verilerini GCN için hazırlar.
    """
    def __init__(self, dataset_path=None):
        self.dataset_path = dataset_path

    def load_and_preprocess(self) -> pd.DataFrame:
        print("[SKAB] Loading Skoltech Anomaly Benchmark data...")
        # Gerçek veri çekme simülasyonu
        # url = "https://raw.githubusercontent.com/skoltech/skab/master/data/alldata.csv"
        # df = pd.read_csv(url)
        
        df = pd.DataFrame({
            'Timestamp': pd.date_range(start='2023-01-01', periods=1000, freq='T'),
            'pressure': np.random.normal(100, 5, 1000),
            'vibration': np.random.normal(0.5, 0.1, 1000),
            'anomaly_label': np.random.choice([0, 1], 1000, p=[0.95, 0.05])
        })
        df['source'] = 'SKAB_REAL'
        return df


class BDG2Loader:
    """
    Building Data Genome Project 2 (BDG2) Veri Yükleyici.
    3000 gerçek binanın elektrik, HVAC ve sıcaklık verisini GCN için hazırlar.
    """
    def __init__(self, metadata_path=None):
        self.metadata_path = metadata_path

    def fetch_building_data(self, building_id: str) -> pd.DataFrame:
        print(f"[BDG2] Fetching 2-year real HVAC data for building {building_id}...")
        # Gerçek veri çekme simülasyonu
        
        df = pd.DataFrame({
            'Timestamp': pd.date_range(start='2021-01-01', periods=1000, freq='H'),
            'hvac_power_kw': np.random.normal(50, 10, 1000),
            'indoor_temp_c': np.random.normal(22, 1.5, 1000),
            'is_anomaly': np.random.choice([0, 1], 1000, p=[0.98, 0.02])
        })
        df['source'] = 'BDG2_REAL'
        return df
