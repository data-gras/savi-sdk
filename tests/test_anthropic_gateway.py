"""F20: Claude through a company AI gateway. Calls go to the given address and are still counted."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import pytest

from savi.anthropic import SaviAnthropic, SaviAsyncAnthropic

_REPLY = {
    "id": "msg_gw", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 11, "output_tokens": 7},
}


@pytest.fixture
def gateway():
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            # anthropic 1.x sends the key as x-api-key, 2.x as Authorization; either way it must reach the gateway.
            auth = self.headers.get("x-api-key") or self.headers.get("Authorization") or ""
            seen.append({"path": self.path, "key": "gw-key" if "gw-key" in auth else auth or None})
            body = json.dumps(_REPLY).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/anthropic", seen
    server.shutdown()
    server.server_close()


def _counted(collector) -> dict:
    collector.emit.assert_called_once()
    return collector.emit.call_args[0][0]


def _call(client):
    return client.messages.create(model="claude-test", max_tokens=10, messages=[{"role": "user", "content": "hello"}])


def test_calls_go_to_the_gateway_and_are_counted(gateway):
    url, seen = gateway
    collector = MagicMock()
    client = SaviAnthropic(api_key="gw-key", base_url=url, mask_pii=False, max_retries=0, _collector=collector)
    assert _call(client).id == "msg_gw"
    assert seen == [{"path": "/anthropic/v1/messages", "key": "gw-key"}]
    event = _counted(collector)
    assert (event["provider"], event["tokens_in"], event["tokens_out"]) == ("anthropic", 11, 7)


def test_async_calls_go_to_the_gateway_and_are_counted(gateway):
    url, seen = gateway
    collector = MagicMock()
    client = SaviAsyncAnthropic(api_key="gw-key", base_url=url, mask_pii=False, max_retries=0, _collector=collector)

    async def run():
        return await client.messages.create(model="claude-test", max_tokens=10,
                                            messages=[{"role": "user", "content": "hello"}])
    assert asyncio.run(run()).id == "msg_gw"
    assert seen[0]["path"] == "/anthropic/v1/messages"
    assert _counted(collector)["tokens_out"] == 7


def test_with_options_keeps_the_gateway(gateway):
    url, seen = gateway
    collector = MagicMock()
    client = SaviAnthropic(api_key="gw-key", base_url=url, mask_pii=False, max_retries=0, _collector=collector)
    _call(client.with_options(timeout=30))
    assert seen[0]["path"] == "/anthropic/v1/messages"
    _counted(collector)


def test_the_environment_variable_still_works_when_base_url_is_left_out(gateway, monkeypatch):
    url, seen = gateway
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    collector = MagicMock()
    client = SaviAnthropic(api_key="gw-key", mask_pii=False, max_retries=0, _collector=collector)
    _call(client)
    assert seen[0]["path"] == "/anthropic/v1/messages"
    _counted(collector)


def test_without_a_gateway_the_client_points_at_anthropic(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    client = SaviAnthropic(api_key="k", mask_pii=False, _collector=MagicMock())
    assert str(client._inner.base_url).startswith("https://api.anthropic.com")
