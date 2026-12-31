import logging
from typing import Optional
from notion_client import Client
from datetime import datetime
from kavram.core.protocol import SemanticReport

class NotionIncidentLogger:
    """
    Connects Facility OS to Notion.
    Creates structured incident pages in a specified database.
    """
    def __init__(self, token: str, database_id: str):
        self.client = Client(auth=token)
        self.database_id = database_id
        self.logger = logging.getLogger("NotionLogger")

    def log_report(self, report: SemanticReport) -> Optional[str]:
        """
        Creates a new page in the Notion database for the given SemanticReport.
        Returns the URL of the created page if successful.
        """
        try:
            properties = {
                "Scenario": {"title": [{"text": {"content": f"🚨 {report.threat_vector} - {report.scenario_id}"}}]},
                "Impact": {"number": float(report.impact_magnitude)},
                "Timestamp": {"date": {"start": report.timestamp}},
                "Threat Vector": {"select": {"name": report.threat_vector}},
                "Policy": {"select": {"name": report.action_policy.value if hasattr(report.action_policy, 'value') else str(report.action_policy)}},
                "Confidence": {"number": float(report.mitigation_confidence)},
                "Status": {"status": {"name": "New Incident"}}
            }

            # Build children blocks (Detailed Narrative)
            children = [
                {
                    "object": "block",
                    "type": "heading_2",
                    "heading_2": {"rich_text": [{"type": "text", "text": {"content": "Root Cause Analysis"}}]}
                },
                {
                    "object": "block",
                    "type": "paragraph",
                    "paragraph": {"rich_text": [{"type": "text", "text": {"content": report.root_cause_inference}}]}
                },
                {
                    "object": "block",
                    "type": "heading_2",
                    "heading_2": {"rich_text": [{"type": "text", "text": {"content": "Recommended Actions"}}]}
                },
                *[
                    {
                        "object": "block",
                        "type": "bulleted_list_item",
                        "bulleted_list_item": {"rich_text": [{"type": "text", "text": {"content": action}}]}
                    } for action in report.recommended_actions
                ]
            ]

            # Add Counterfactual section
            children.append({
                "object": "block",
                "type": "callout",
                "callout": {
                    "rich_text": [{"type": "text", "text": {"content": f"Counterfactual (Pearl Analysis): {report.counterfactual}"}}],
                    "icon": {"emoji": "🧪"}
                }
            })

            new_page = self.client.pages.create(
                parent={"database_id": self.database_id},
                properties=properties,
                children=children
            )
            
            page_url = new_page.get("url")
            self.logger.info(f"Notion incident logged successfully: {page_url}")
            return page_url

        except Exception as e:
            self.logger.error(f"Failed to log incident to Notion: {e}")
            return None

# Singleton-like factory (lazy init)
_notion_instance = None

def get_notion_logger(cfg) -> Optional[NotionIncidentLogger]:
    global _notion_instance
    if not cfg.enabled or not cfg.token or not cfg.database_id:
        return None
    if _notion_instance is None:
        _notion_instance = NotionIncidentLogger(cfg.token, cfg.database_id)
    return _notion_instance
