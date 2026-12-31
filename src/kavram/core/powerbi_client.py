import json
import urllib.request
import logging
from typing import Optional
from kavram.core.protocol import SemanticReport

logger = logging.getLogger("PowerBILive")

class PowerBILiveClient:
    """
    Pushes SemanticReports to Power BI Streaming Datasets.
    """
    def __init__(self, stream_url: str):
        self.stream_url = stream_url

    def push_report(self, report: SemanticReport) -> bool:
        """
        POSTs the report as a single-item list to the Power BI REST API.
        Power BI Streaming Datasets expect an array of objects.
        """
        if not self.stream_url:
            return False

        try:
            # Flatten/map report for Power BI schema
            payload = [{
                "Scenario_ID": report.scenario_id,
                "Timestamp": report.timestamp,
                "Threat_Vector": report.threat_vector,
                "Impact": float(report.impact_magnitude),
                "Calibrated_Impact": float(report.impact_calibrated),
                "Mitigation_Confidence": float(report.mitigation_confidence),
                "Batch_Size": int(report.batch_size),
                "Root_Cause": report.root_cause_inference[:250],
                "Policy": str(report.action_policy.value if hasattr(report.action_policy, 'value') else report.action_policy),
                "Physics_Locked": int(report.physics_locked),
                "Drift_Detected": int(report.drift_flag)
            }]

            data = json.dumps(payload).encode('utf-8')
            req = urllib.request.Request(
                self.stream_url, 
                data=data, 
                headers={'Content-Type': 'application/json'},
                method='POST'
            )

            with urllib.request.urlopen(req, timeout=10) as response:
                if response.status in [200, 201, 202]:
                    return True
                else:
                    logger.error(f"Power BI push failed with status: {response.status}")
                    return False

        except Exception as e:
            logger.error(f"Error pushing to Power BI: {e}")
            return False

_pbi_instance = None

def get_pbi_client(cfg) -> Optional[PowerBILiveClient]:
    global _pbi_instance
    if not cfg.enabled or not cfg.stream_url:
        return None
    if _pbi_instance is None:
        _pbi_instance = PowerBILiveClient(cfg.stream_url)
    return _pbi_instance
