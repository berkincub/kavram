from __future__ import annotations

import httpx

from kavram.defender.agents import facility_agent


def test_facility_agent_work_order_and_alert_success(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/work_orders"):
            return httpx.Response(201, json={"ok": True})
        if request.method == "POST" and request.url.path.endswith("/alert"):
            return httpx.Response(200, json={"sent": True})
        if request.method == "GET" and "/history" in request.url.path:
            return httpx.Response(200, text="2026-12-01: Filter replaced")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(facility_agent, "_http_client", lambda timeout=5.0: httpx.Client(transport=transport))
    monkeypatch.setenv("CMMS_API_URL", "http://cmms.local")
    monkeypatch.setenv("ALERT_WEBHOOK", "http://hooks.local/alert")

    order = facility_agent.create_work_order("NODE_1", "High CO2", "high")
    assert order["remote_status"] == "synced"
    assert order["http_status"] == 201

    alert_res = facility_agent.send_alert("NODE_1", "CO2 spike", "slack")
    assert "status=200" in alert_res

    hist = facility_agent.lookup_element_history("NODE_1", days=7)
    assert "Filter replaced" in hist


def test_facility_agent_offline_fallback(monkeypatch):
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    transport = httpx.MockTransport(failing_handler)
    monkeypatch.setattr(facility_agent, "_http_client", lambda timeout=5.0: httpx.Client(transport=transport))
    monkeypatch.setenv("CMMS_API_URL", "http://cmms.local")
    monkeypatch.setenv("ALERT_WEBHOOK", "http://hooks.local/alert")

    order = facility_agent.create_work_order("NODE_2", "Thermal drift", "critical")
    assert order["remote_status"] == "offline_fallback"

    alert_res = facility_agent.send_alert("NODE_2", "Overheat", "email")
    assert "offline" in alert_res

    hist = facility_agent.lookup_element_history("NODE_2", days=30)
    assert "No maintenance records found" in hist
