"""F2: Claude's messages.stream() is counted, and calls SAVI does not wrap pass straight through."""
import asyncio
import json
from unittest.mock import MagicMock

import importlib

import anthropic
import pytest

from savi.anthropic import SaviAnthropic, SaviAsyncAnthropic
from savi.streaming import ABANDONED

_EVENTS = [
    ("message_start", {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5", "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 100, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 10,
                  "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                       "usage": {"output_tokens": 25}}),
    ("message_stop", {"type": "message_stop"}),
]
_SSE = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in _EVENTS).encode()
# The HTTP library this anthropic release uses: httpx, or httpx2 from anthropic 1.x.
http = importlib.import_module(next(c.__module__ for c in anthropic.DefaultHttpxClient.__mro__
                                    if c.__module__.split(".")[0].startswith("httpx")).split(".")[0])
_ARGS = {"model": "claude-sonnet-4-5", "max_tokens": 100, "messages": [{"role": "user", "content": "Hi"}]}


class _Server:
    """Answers every request with the stream above and keeps the request bodies."""

    def __init__(self):
        self.bodies = []

    def __call__(self, request):
        self.bodies.append(json.loads(request.content))
        return http.Response(200, content=_SSE, headers={"content-type": "text/event-stream"})


class _Masker:
    def mask(self, text):
        n = text.count("SECRET")
        return text.replace("SECRET", "<PERSON>"), ({"PERSON": n} if n else {})

    def mask_messages(self, messages):
        out = [{**m, "content": self.mask(m["content"])[0]} for m in messages]
        n = sum(m["content"].count("SECRET") for m in messages)
        return out, bool(n), ({"PERSON": n} if n else None)


def _client(collector, server, cls=SaviAnthropic):
    c = cls(api_key="k", tenant_id="ten_test", team_id="eng", mask_pii=False, _collector=collector)
    make = http.AsyncClient if cls is SaviAsyncAnthropic else http.Client
    return c.with_options(http_client=make(transport=http.MockTransport(server)))


@pytest.fixture
def collector():
    return MagicMock()


@pytest.fixture
def server():
    return _Server()


def _only_event(collector):
    assert collector.emit.call_count == 1
    return collector.emit.call_args[0][0]


def _assert_full_counts(event):
    assert event["provider"] == "anthropic" and event["model"] == "claude-sonnet-4-5"
    assert (event["tokens_in"], event["tokens_cached"], event["tokens_cache_write"], event["tokens_out"]) == (150, 40, 10, 25)
    assert event["finish_reason"] == "end_turn"
    assert event["tenant_id"] == "ten_test" and event["team_id"] == "eng"


# Every way of reading a stream is counted once.

def test_iterating_the_stream_emits_one_event(collector, server):
    client = _client(collector, server)
    with client.messages.stream(**_ARGS) as stream:
        kinds = [event.type for event in stream]
    assert "message_stop" in kinds
    _assert_full_counts(_only_event(collector))


def test_text_stream_emits_one_event(collector, server):
    client = _client(collector, server)
    with client.messages.stream(**_ARGS) as stream:
        assert "".join(stream.text_stream) == "Hello"
    _assert_full_counts(_only_event(collector))


def test_get_final_message_emits_one_event(collector, server):
    client = _client(collector, server)
    with client.messages.stream(**_ARGS) as stream:
        message = stream.get_final_message()
    assert message.content[0].text == "Hello"
    _assert_full_counts(_only_event(collector))


def test_leaving_early_emits_one_abandoned_event(collector, server):
    client = _client(collector, server)
    with client.messages.stream(**_ARGS) as stream:
        next(iter(stream))
    event = _only_event(collector)
    assert event["finish_reason"] == ABANDONED and event["tokens_in"] == 150


def test_async_stream_emits_one_event(collector, server):
    client = _client(collector, server, SaviAsyncAnthropic)

    async def run():
        async with client.messages.stream(**_ARGS) as stream:
            return await stream.get_final_message()

    assert asyncio.run(run()).content[0].text == "Hello"
    _assert_full_counts(_only_event(collector))


def test_policy_block_stops_the_stream_before_any_request(collector, server):
    client = _client(collector, server)
    client.messages._precheck = MagicMock()
    client.messages._precheck.enforce.side_effect = PermissionError("blocked")
    with pytest.raises(PermissionError):
        with client.messages.stream(**_ARGS):
            pass
    assert server.bodies == []
    assert client.messages._precheck.enforce.call_args[0][:2] == ("anthropic", "claude-sonnet-4-5")


def test_async_policy_block_stops_the_stream(collector, server):
    client = _client(collector, server, SaviAsyncAnthropic)
    precheck = MagicMock()
    precheck.aenforce.side_effect = PermissionError("blocked")
    client.messages._precheck = precheck

    async def run():
        async with client.messages.stream(**_ARGS):
            pass

    with pytest.raises(PermissionError):
        asyncio.run(run())
    assert server.bodies == []


def test_send_masked_streams_the_masked_prompt_and_flags_it(collector, server):
    client = _client(collector, server)
    client.messages._masker = _Masker()
    client.messages._send_masked = True
    args = {**_ARGS, "messages": [{"role": "user", "content": "Hi SECRET"}]}
    with client.messages.stream(**args) as stream:
        stream.until_done()
    assert server.bodies[0]["messages"][0]["content"] == "Hi <PERSON>"
    event = _only_event(collector)
    assert event["pii_flagged"] is True and event["pii_types"] == {"PERSON": 1}


def test_prompt_is_sent_unmasked_by_default(collector, server):
    client = _client(collector, server)
    client.messages._masker = _Masker()
    with client.messages.stream(**{**_ARGS, "messages": [{"role": "user", "content": "Hi SECRET"}]}) as stream:
        stream.until_done()
    assert server.bodies[0]["messages"][0]["content"] == "Hi SECRET"


# Pass-through and with_options.

def test_unwrapped_calls_pass_through(collector):
    client = SaviAnthropic(api_key="k", tenant_id="t", mask_pii=False, _collector=collector)
    assert client.models is client._inner.models
    assert client.beta is client._inner.beta
    assert client.messages.count_tokens == client._inner.messages.count_tokens
    assert client.messages.batches is client._inner.messages.batches
    with pytest.raises(AttributeError):
        client.no_such_resource


def test_async_unwrapped_calls_pass_through(collector):
    client = SaviAsyncAnthropic(api_key="k", tenant_id="t", mask_pii=False, _collector=collector)
    assert client.messages.count_tokens == client._inner.messages.count_tokens


def test_with_options_returns_a_marked_savi_client(collector):
    client = SaviAnthropic(api_key="k", tenant_id="t", mask_pii=False, _collector=collector)
    other = client.with_options(timeout=9.0)
    assert isinstance(other, SaviAnthropic) and other._inner.timeout == 9.0
    assert other.messages._inner is other._inner
    assert other._inner.messages._savi_instrumented is True


# auto_instrument counts streams on plain clients, and does not count a wrapped client twice.

def test_auto_instrument_counts_plain_client_stream(collector, server):
    from savi.auto_instrument import disable_auto_instrumentation, enable_auto_instrumentation

    enable_auto_instrumentation(tenant_id="ten_auto", mask_pii=False, _collector=collector)
    try:
        plain = anthropic.Anthropic(api_key="k", http_client=http.Client(transport=http.MockTransport(server)))
        with plain.messages.stream(**_ARGS) as stream:
            assert stream.get_final_text() == "Hello"
    finally:
        disable_auto_instrumentation()
    event = _only_event(collector)
    assert event["tenant_id"] == "ten_auto" and event["tokens_in"] == 150 and event["finish_reason"] == "end_turn"


def test_auto_instrument_does_not_double_count_wrapped_stream(collector, server):
    from savi.auto_instrument import disable_auto_instrumentation, enable_auto_instrumentation

    auto_collector = MagicMock()
    enable_auto_instrumentation(tenant_id="ten_auto", mask_pii=False, _collector=auto_collector)
    try:
        client = _client(collector, server)
        with client.messages.stream(**_ARGS) as stream:
            stream.until_done()
    finally:
        disable_auto_instrumentation()
    assert collector.emit.call_count == 1
    auto_collector.emit.assert_not_called()
