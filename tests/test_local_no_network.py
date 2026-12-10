"""The README says local mode sends nothing out. These tests hold it to that below httpx.post, at the socket.

Every attempt is recorded rather than only raised, because the SDK catches errors on its telemetry path so it never
breaks the caller's own call: a raised error alone could be swallowed and the test would still pass.
"""
import socket
from unittest.mock import MagicMock, patch

import httpx
import pytest

from savi import local, local_report
from savi.anthropic import SaviAnthropic
from savi.local import LocalEventEmitter
from savi.openai import SaviOpenAI


@pytest.fixture
def network_attempts(monkeypatch):
    attempts = []

    def record(name):
        def forbidden(*args, **kwargs):
            attempts.append(name)
            raise AssertionError(f"local mode used the network ({name})")
        return forbidden

    monkeypatch.setattr(socket.socket, "connect", record("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", record("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", record("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", record("socket.getaddrinfo"))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record("httpx transport"))
    for name in ("SAVI_OTLP_EXPORT_ENDPOINT", "SAVI_OTLP_EXPORT_HEADERS", "SAVI_LOCAL_PRICING"):
        monkeypatch.delenv(name, raising=False)
    local_report.stop()
    yield attempts
    local_report.stop()
    local.set_default_pricing(None)


def _openai_response():
    r = MagicMock()
    r.usage.prompt_tokens, r.usage.completion_tokens, r.usage.total_tokens = 100, 50, 150
    r.model = "gpt-4o-mini-2024-07-18"
    return r


def _anthropic_response():
    r = MagicMock()
    r.usage.input_tokens, r.usage.output_tokens = 100, 50
    r.usage.cache_read_input_tokens = r.usage.cache_creation_input_tokens = 0
    r.model = "claude-sonnet-5"
    return r


def test_the_local_emitter_never_touches_the_network(network_attempts):
    LocalEventEmitter().emit({"event_id": "evt_1", "model": "gpt-4o", "tokens_in": 10, "tokens_out": 5})
    assert network_attempts == []


def test_an_openai_call_in_local_mode_never_touches_the_network(network_attempts):
    client = SaviOpenAI(api_key="test-key", local_mode=True, mask_pii=False)
    with patch.object(client._inner.chat.completions, "create", return_value=_openai_response()):
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}])
    assert network_attempts == []


def test_an_anthropic_call_in_local_mode_never_touches_the_network(network_attempts):
    client = SaviAnthropic(api_key="test-key", local_mode=True, mask_pii=False)
    with patch.object(client._inner.messages, "create", return_value=_anthropic_response()):
        client.messages.create(model="claude-sonnet-5", max_tokens=64, messages=[{"role": "user", "content": "Hi"}])
    assert network_attempts == []


def test_the_local_report_never_touches_the_network(network_attempts, tmp_path):
    target = tmp_path / "report.html"
    local_report.start(save=str(target), pricing={"gpt-4o-mini": (0.15, 0.60)}, quiet=True)
    client = SaviOpenAI(api_key="test-key", local_mode=True, mask_pii=False)
    with patch.object(client._inner.chat.completions, "create", return_value=_openai_response()):
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}])
    local_report._finish()
    assert target.exists()
    assert network_attempts == []


def test_the_guard_itself_sees_a_send(network_attempts):
    # Without this, a guard that patched the wrong thing would pass every test above.
    for send in (lambda: httpx.Client().post("http://example.invalid/", json={}),
                 lambda: socket.create_connection(("example.invalid", 80))):
        with pytest.raises(Exception):
            send()
    assert network_attempts


def test_reading_logs_into_a_report_never_touches_the_network(network_attempts, tmp_path):
    record = {"id": "c1", "call_type": "acompletion", "status": "success", "model": "gpt-4o-mini", "prompt_tokens": 10,
              "completion_tokens": 5, "startTime": 1765350000.0, "endTime": 1765350001.0, "response_cost": 0.0001,
              "api_base": "https://api.openai.com/v1", "messages": [{"role": "user", "content": "hi"}]}
    (tmp_path / "litellm.jsonl").write_text(__import__("json").dumps(record) + "\n", encoding="utf-8")
    path, stats = local_report.import_logs(tmp_path, save=str(tmp_path / "r.html"), quiet=True)
    assert stats.total == 1 and path
    assert network_attempts == []
