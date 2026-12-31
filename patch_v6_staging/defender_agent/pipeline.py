from models.calibration.impact_calibrator    import ImpactMagnitudeCalibrator
from models.calibration.severity_calibrator  import SeverityCalibrator, remap_severity
from models.experts.threat_expert_ensemble   import ThreatExpertEnsemble
from models.temporal.temporal_anomaly_detector import TemporalAnomalyDetector
from models.clustering.advanced_clusterer    import AdvancedClusterer
from utils.feature_engineering               import FacilityFeatureEngineer
from utils.statistical_validation            import StatisticalValidator

class FacilityModelPipeline:
    """
    Tüm 7 iyileştirmeyi tek pipeline'da birleştirir.
    Ajan sistemi (Sentinel, Curator, Optimizer) bu pipeline'ı çağırır.
    """
    def __init__(self):
        self.impact_calibrator   = ImpactMagnitudeCalibrator(method='beta')
        self.severity_calibrator = SeverityCalibrator(method='sigmoid')
        self.threat_ensemble     = ThreatExpertEnsemble()
        self.temporal_detector   = TemporalAnomalyDetector(window_size=5)
        self.clusterer           = AdvancedClusterer(min_cluster_size=3)
        self.feature_engineer    = FacilityFeatureEngineer()
        self.validator           = StatisticalValidator(n_bootstrap=10_000)

    def run(self, raw_df) -> dict:
        # 1. Feature engineering
        df = self.feature_engineer.transform(raw_df)

        # 2. Impact kalibrasyonu
        impacts = df['Impact_Magnitude'].values
        self.impact_calibrator.fit(impacts)
        df['Impact_Calibrated'] = self.impact_calibrator.transform(impacts)

        # 3. Severity yeniden etiketleme
        df['Severity_5class'] = df['Impact_Calibrated'].apply(remap_severity)

        # 4. Temporal anomali
        X_temporal = df[['Impact_Calibrated', 'KG_Entity_Count',
                          'Batch_Size']].values
        temporal_result = self.temporal_detector.fit(X_temporal).predict(X_temporal)
        df['is_anomaly']     = temporal_result['is_anomaly']
        df['anomaly_score']  = temporal_result['anomaly_score']

        # 5. Kümeleme
        cluster_labels = self.clusterer.fit_predict(X_temporal)
        df['cluster'] = cluster_labels

        # 6. Validasyon raporu
        validation = {
            'impact_normality':  self.impact_calibrator.validate(df['Impact_Calibrated'].values),
            'cluster_quality':   self.clusterer.validate(X_temporal),
            'statistical_ci':    self.validator.full_report(df['Impact_Calibrated'].values),
            'anomaly_rate':      temporal_result['anomaly_rate']
        }

        return {'dataframe': df, 'validation': validation}
