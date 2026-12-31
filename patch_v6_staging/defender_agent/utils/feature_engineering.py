import numpy as np
import pandas as pd
import shap
from scipy.stats import pearsonr

class FacilityFeatureEngineer:
    """
    Ham tesis verilerinden anlamlı özellikler türetir.
    SHAP ile özellik önem analizi.
    """
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Batch türevleri
        df['batch_log']       = np.log1p(df['Batch_Size'])
        df['batch_sq']        = df['Batch_Size'] ** 2
        df['batch_density']   = df['Batch_Size'] / (df['KG_Entity_Count'] + 1)
        df['batch_per_node']  = df['Batch_Size'] / (df['affected_node_count'] + 1)

        # Bilgi grafiği büyüme hızı
        df['kg_growth_rate']  = df['KG_Entity_Count'].diff().fillna(0)
        df['kg_saturation']   = df['KG_Entity_Count'] / df['KG_Entity_Count'].max()

        # Zaman bazlı özellikler
        if 'Timestamp' in df.columns:
            df['Timestamp'] = pd.to_datetime(df['Timestamp'])
            df['hour']       = df['Timestamp'].dt.hour
            df['minute']     = df['Timestamp'].dt.minute
            df['elapsed_min']= (df['Timestamp'] - df['Timestamp'].min()).dt.total_seconds() / 60

        # Etkileşim terimleri
        if 'tv_enc' in df.columns:
            df['batch_x_threat'] = df['Batch_Size'] * df['tv_enc']
            df['kg_x_threat']    = df['KG_Entity_Count'] * df['tv_enc']

        return df

    def validate_correlations(self, df: pd.DataFrame,
                               target_col='Impact_Magnitude') -> dict:
        feature_cols = [c for c in df.columns
                        if c not in [target_col, 'Timestamp',
                                     'Scenario_ID', 'Threat_Vector']]
        results = {}
        for col in feature_cols:
            try:
                r, p = pearsonr(df[col].fillna(0), df[target_col])
                results[col] = {'r': round(r, 4), 'p': round(p, 4),
                                'significant': abs(r) >= 0.4 and p < 0.05}
            except Exception:
                pass
        return results

    def shap_analysis(self, model, X: pd.DataFrame) -> dict:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        importance = dict(zip(X.columns,
                              np.abs(shap_values).mean(axis=0).tolist()))
        return dict(sorted(importance.items(),
                           key=lambda x: x[1], reverse=True))
