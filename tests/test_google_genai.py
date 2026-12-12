"""F22: Google's newer library, google-genai. Real calls through google-genai to a local stand-in for Google."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import pytest

genai = pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

from savi.google_genai import SaviGenAI  # noqa: E402

_USAGE = {"promptTokenCount": 12, "candidatesTokenCount": 6, "thoughtsTokenCount": 4,
          "cachedContentTokenCount": 2, "totalTokenCount": 22}


def _reply(text, usage=None, finish="STOP"):
    body = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}],
            "modelVersion": "gemini-test-001"}
    if finish:
        body["candidates"][0]["finishReason"] = finish
    if usage:
        body["usageMetadata"] = usage
    return body


@pytest.fixture
def google():
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(self.path)
            if ":streamGenerateContent" in self.path:
                chunks = [_reply("Hel", finish=None), _reply("lo", usage=_USAGE)]
                body = "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks).encode()
                ctype = "text/event-stream"
            else:
                body = json.dumps(_reply("Hello", usage=_USAGE)).encode()
                ctype = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def _client(url, collector, **kw):
    return SaviGenAI(api_key="g-key", http_options=types.HttpOptions(base_url=url), mask_pii=False,
                     tenant_id="ten_test", _collector=collector, **kw)


def _event(collector) -> dict:
    collector.emit.assert_called_once()
    return collector.emit.call_args[0][0]


def test_generate_content_is_sent_and_counted(google):
    url, seen = google
    collector = MagicMock()
    response = _client(url, collector).models.generate_content(model="gemini-test", contents="hello")
    assert response.text == "Hello"
    assert seen[0].endswith("models/gemini-test:generateContent")
    event = _event(collector)
    assert (event["provider"], event["model"], event["tenant_id"]) == ("google", "gemini-test", "ten_test")
    # Thinking tokens are billed as output, so they count as out.
    assert (event["tokens_in"], event["tokens_out"], event["tokens_cached"], event["total_tokens"]) == (12, 10, 2, 22)
    assert event["finish_reason"] == "stop"


def test_async_generate_content_is_counted(google):
    url, _ = google
    collector = MagicMock()
    client = _client(url, collector)

    async def run():
        return await client.aio.models.generate_content(model="gemini-test", contents="hello")
    assert asyncio.run(run()).text == "Hello"
    assert _event(collector)["tokens_out"] == 10


def test_a_stream_is_counted_once_when_it_ends(google):
    url, seen = google
    collector = MagicMock()
    client = _client(url, collector)  # kept: google-genai closes its connection when the client is collected
    stream = client.models.generate_content_stream(model="gemini-test", contents="hello")
    assert "".join(chunk.text for chunk in stream) == "Hello"
    assert ":streamGenerateContent" in seen[0]
    event = _event(collector)
    assert (event["tokens_in"], event["tokens_out"], event["finish_reason"]) == (12, 10, "stop")


def test_an_async_stream_is_counted_once_when_it_ends(google):
    url, _ = google
    collector = MagicMock()
    client = _client(url, collector)

    async def run():
        text = ""
        async for chunk in await client.aio.models.generate_content_stream(model="gemini-test", contents="hello"):
            text += chunk.text
        return text
    assert asyncio.run(run()) == "Hello"
    assert _event(collector)["tokens_out"] == 10


def test_other_calls_go_to_google_genai_uncounted(google):
    url, _ = google
    collector = MagicMock()
    client = _client(url, collector)
    assert client.models.generate_images.__self__ is client._inner.models
    assert type(client.chats) is type(client._inner.chats)  # chats go to google-genai and are not counted
    assert client.aio.models.embed_content.__self__ is client._inner.aio.models
    collector.emit.assert_not_called()


def test_an_existing_client_can_be_wrapped(google):
    url, _ = google
    collector = MagicMock()
    inner = genai.Client(api_key="g-key", http_options=types.HttpOptions(base_url=url))
    client = SaviGenAI(client=inner, mask_pii=False, _collector=collector)
    client.models.generate_content(model="gemini-test", contents="hello")
    assert _event(collector)["tokens_in"] == 12


def test_a_failed_call_raises_as_before_and_sends_nothing():
    collector = MagicMock()
    client = SaviGenAI(api_key="g-key", http_options=types.HttpOptions(base_url="http://127.0.0.1:9"),
                       mask_pii=False, _collector=collector)
    with pytest.raises(Exception):
        client.models.generate_content(model="gemini-test", contents="hello")
    collector.emit.assert_not_called()
