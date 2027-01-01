from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from kavram.lab_service import (
    _API_PORT,
    _alert_payload,
    _check_local_request,
    _event_after,
    _event_cursor,
    _publish_event,
)


def test_inference_alert_is_always_marked_simulation_only():
    alert = SimpleNamespace(
        to_dict=lambda: {
            "node_id": "SPACE_004",
            "severity": "HIGH",
            "mitigation_triggered": False,
        }
    )

    payload = _alert_payload(alert)

    assert payload["simulation_only"] is True
    assert payload["physical_action_enabled"] is False
    assert payload["mitigation_triggered"] is False


def test_alert_without_protocol_serializer_is_rejected():
    with pytest.raises(TypeError):
        _alert_payload({"node_id": "SPACE_004"})


def test_lab_events_can_be_replayed_after_a_cursor():
    import kavram.lab_service as service

    with service._EVENT_LOCK:
        service._EVENTS.clear()
        service._NEXT_EVENT_ID = 1

    _publish_event("alert", {"node_id": "SPACE_004"})
    events = _event_after(0, timeout=0)

    assert len(events) == 1
    assert events[0]["type"] == "alert"
    assert events[0]["payload"]["node_id"] == "SPACE_004"


def test_event_cursor_resumes_after_last_event_id():
    from types import SimpleNamespace

    request = SimpleNamespace(headers={"last-event-id": "8"})

    assert _event_cursor(request, after=3) == 8


def test_invalid_event_cursor_is_rejected():
    from types import SimpleNamespace

    request = SimpleNamespace(headers={"last-event-id": "invalid"})

    with pytest.raises(HTTPException) as error:
        _event_cursor(request, after=0)

    assert error.value.status_code == 400


def test_local_request_requires_allowed_origin_and_api_port():
    from types import SimpleNamespace

    request = SimpleNamespace(headers={
        "origin": "http://127.0.0.1:1420",
        "host": f"127.0.0.1:{_API_PORT}",
    })

    _check_local_request(request)

    request.headers["origin"] = "http://attacker.example"
    with pytest.raises(HTTPException) as error:
        _check_local_request(request)
    assert error.value.status_code == 403

    request.headers["origin"] = "http://127.0.0.1:1420"
    request.headers["host"] = "127.0.0.1:9999"
    with pytest.raises(HTTPException) as error:
        _check_local_request(request)
    assert error.value.status_code == 403
