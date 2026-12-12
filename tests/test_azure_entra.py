"""F21: Azure OpenAI signed in with Microsoft Entra, no key. Calls work and are counted."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import pytest

from savi.azure_openai import SaviAsyncAzureOpenAI, SaviAzureOpenAI

_REPLY = {
    "id": "chatcmpl-az", "object": "chat.completion", "created": 1, "model": "gpt-test",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18},
}


@pytest.fixture(autouse=True)
def no_key_in_env(monkeypatch):
    for name in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_AD_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def azure():
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append({"path": self.path, "auth": self.headers.get("Authorization"),
                         "api_key": self.headers.get("api-key")})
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
    yield f"http://127.0.0.1:{server.server_port}/", seen
    server.shutdown()
    server.server_close()


def _tokens():
    """A token provider that hands out a new token each time, as Entra's does when one expires."""
    count = {"n": 0}

    def provider():
        count["n"] += 1
        return f"entra-token-{count['n']}"
    return provider, count


def _ask(client):
    return client.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": "hello"}])


def test_a_client_with_a_token_provider_and_no_key_works_and_is_counted(azure):
    url, seen = azure
    provider, count = _tokens()
    collector = MagicMock()
    client = SaviAzureOpenAI(azure_endpoint=url, api_version="2024-10-21", azure_ad_token_provider=provider,
                             mask_pii=False, _collector=collector)
    assert _ask(client).id == "chatcmpl-az"
    _ask(client)
    assert [r["auth"] for r in seen] == ["Bearer entra-token-1", "Bearer entra-token-2"]
    assert all(r["api_key"] is None for r in seen)
    assert seen[0]["path"].startswith("/openai/deployments/gpt-test/chat/completions")
    event = collector.emit.call_args[0][0]
    assert (event["provider"], event["tokens_in"], event["tokens_out"]) == ("azure", 13, 5)
    assert collector.emit.call_count == 2


def test_a_single_token_works_too(azure):
    url, seen = azure
    client = SaviAzureOpenAI(azure_endpoint=url, api_version="2024-10-21", azure_ad_token="one-token",
                             mask_pii=False, _collector=MagicMock())
    _ask(client)
    assert seen[0]["auth"] == "Bearer one-token"


def test_async_client_takes_an_async_token_provider(azure):
    url, seen = azure
    collector = MagicMock()

    async def provider():
        return "async-entra-token"

    client = SaviAsyncAzureOpenAI(azure_endpoint=url, api_version="2024-10-21", azure_ad_token_provider=provider,
                                  mask_pii=False, _collector=collector)

    async def run():
        return await client.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": "hi"}])
    assert asyncio.run(run()).id == "chatcmpl-az"
    assert seen[0]["auth"] == "Bearer async-entra-token"
    collector.emit.assert_called_once()


def test_with_options_keeps_the_sign_in(azure):
    url, seen = azure
    provider, _ = _tokens()
    client = SaviAzureOpenAI(azure_endpoint=url, api_version="2024-10-21", azure_ad_token_provider=provider,
                             mask_pii=False, _collector=MagicMock())
    _ask(client.with_options(timeout=30))
    assert seen[0]["auth"] == "Bearer entra-token-1"


def test_a_key_still_works(azure):
    url, seen = azure
    client = SaviAzureOpenAI(url, "az-key", "2024-10-21", mask_pii=False, _collector=MagicMock())
    _ask(client)
    assert seen[0]["api_key"] == "az-key"


def test_no_key_and_no_token_says_what_is_missing():
    with pytest.raises(Exception, match="azure_ad_token_provider"):
        SaviAzureOpenAI(azure_endpoint="https://x.openai.azure.com/", api_version="2024-10-21",
                        mask_pii=False, _collector=MagicMock())
