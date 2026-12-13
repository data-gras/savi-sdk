"""The fallback paths of F1 to F23: odd inputs, failed telemetry and old library versions never break a call."""
import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from savi import anthropic_stream, auto_instrument, collector as savi_collector
from savi import openai_responses as r
from savi._passthrough import PassThrough
from savi.collector import AsyncEventEmitter
from savi.google_genai import SaviGenAI, _finish_reason
from savi.openai import SaviAsyncOpenAI, SaviOpenAI
from savi.pii import fingerprint


class _Masker:
    """Masks the word SECRET, so tests do not need Presidio."""

    def mask(self, text):
        n = text.count("SECRET")
        return text.replace("SECRET", "<PERSON>"), ({"PERSON": n} if n else {})


class _Raises:
    """Every attribute read fails, like a library object of an unexpected shape."""

    def __getattr__(self, name):
        raise RuntimeError(name)


def _response(**overrides):
    from openai.types.responses import Response
    body = {
        "id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-5.1", "status": "completed",
        "output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "Hello there", "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 120, "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 0},
                  "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 10}, "total_tokens": 150},
    }
    return Response.model_validate({**body, **overrides})


# _passthrough

def test_passthrough_with_no_client_raises_attribute_error():
    class Bare(PassThrough):
        pass
    with pytest.raises(AttributeError):
        Bare().models


# anthropic_stream

def test_stream_without_raw_stream_still_works_and_warns(caplog):
    stream = SimpleNamespace(text="kept")
    with caplog.at_level(logging.WARNING, logger="savi.anthropic_stream"):
        anthropic_stream._swap(stream, lambda raw: pytest.fail("must not wrap"))
    assert stream.text == "kept"
    assert "cannot be counted" in caplog.text


def test_stream_that_refuses_the_swap_is_left_as_it_was():
    class ReadOnly:
        _raw_stream = property(lambda self: "raw")
    stream = ReadOnly()
    anthropic_stream._swap(stream, lambda raw: "wrapped")
    assert stream._raw_stream == "raw"


def test_stream_manager_passes_public_names_and_hides_private_ones():
    manager = anthropic_stream.StreamManager(lambda: SimpleNamespace(response="the response"), wrap=None)
    assert manager.response == "the response"
    with pytest.raises(AttributeError):
        manager._not_a_thing


# auto_instrument

def _stream_events():
    return [SimpleNamespace(type="response.output_text.delta"),
            SimpleNamespace(type="response.completed", response=_response())]


@pytest.fixture
def auto(monkeypatch):
    """Auto-instrumentation over stand-in Responses.create methods; the real ones come back afterwards."""
    from openai.resources.responses import AsyncResponses, Responses

    async def acreate(self, **kw):
        return _response()

    def create(self, **kw):
        return iter(_stream_events()) if kw.get("stream") else _response()

    monkeypatch.setattr(Responses, "create", create)
    monkeypatch.setattr(AsyncResponses, "create", acreate)
    emitted = MagicMock()
    auto_instrument.enable_auto_instrumentation(tenant_id="ten_auto", mask_pii=False, _collector=emitted)
    yield emitted
    auto_instrument.disable_auto_instrumentation()


def test_auto_counts_async_responses(auto):
    import openai
    out = asyncio.run(openai.AsyncOpenAI(api_key="k").responses.create(model="gpt-5.1", input="Hi"))
    assert out.output_text == "Hello there"
    assert auto.emit.call_args[0][0]["tokens_in"] == 120


def test_auto_skips_async_responses_already_counted_by_a_wrapper(auto):
    import openai
    client = openai.AsyncOpenAI(api_key="k")
    client.responses._savi_instrumented = True
    asyncio.run(client.responses.create(model="gpt-5.1", input="Hi"))
    auto.emit.assert_not_called()


def test_auto_counts_a_responses_stream_when_it_ends(auto):
    import openai
    stream = openai.OpenAI(api_key="k").responses.create(model="gpt-5.1", input="Hi", stream=True)
    auto.emit.assert_not_called()
    assert len(list(stream)) == 2
    assert auto.emit.call_args[0][0]["tokens_in"] == 120


def test_auto_unreadable_request_still_makes_the_call(auto):
    import openai
    auto_instrument._state["masker"] = _Raises()
    out = openai.OpenAI(api_key="k").responses.create(model="gpt-5.1", input="Hi")
    assert out.output_text == "Hello there"
    event = auto.emit.call_args[0][0]
    assert event["lsh_fingerprint"] == "" and event["pii_flagged"] is False


def test_auto_failed_emit_still_returns_the_response(auto):
    import openai
    auto.emit.side_effect = RuntimeError("collector down")
    out = openai.OpenAI(api_key="k").responses.create(model="gpt-5.1", input="Hi")
    assert out.output_text == "Hello there"


def test_auto_works_with_an_openai_release_without_responses(monkeypatch):
    import builtins
    from openai.resources.responses import Responses
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "openai.resources.responses":
            raise ImportError("simulated: an openai release from before the Responses API")
        return real_import(name, *args, **kwargs)

    before = Responses.create
    monkeypatch.setattr(builtins, "__import__", fake_import)
    auto_instrument.enable_auto_instrumentation(tenant_id="t", mask_pii=False, _collector=MagicMock())
    try:
        assert auto_instrument._state["enabled"] is True
        assert Responses.create is before
    finally:
        auto_instrument.disable_auto_instrumentation()


def test_auto_anthropic_stream_that_cannot_be_wrapped_is_returned_as_is(monkeypatch):
    import anthropic
    from anthropic.resources.messages import Messages
    sentinel = object()
    monkeypatch.setattr(Messages, "stream", lambda self, **kw: sentinel)
    monkeypatch.setattr(anthropic_stream, "wrapper_for", MagicMock(side_effect=RuntimeError("no")))
    auto_instrument.enable_auto_instrumentation(tenant_id="t", mask_pii=False, _collector=MagicMock())
    try:
        out = anthropic.Anthropic(api_key="k").messages.stream(
            model="claude-x", max_tokens=5, messages=[{"role": "user", "content": "Hi"}])
    finally:
        auto_instrument.disable_auto_instrumentation()
    assert out is sentinel


# openai_responses

def test_mask_input_keeps_what_it_cannot_read():
    obj = object()
    items = [obj, {"role": "user", "content": "Hi SECRET"}, {"role": "user", "content": None}]
    masked, _, flagged, types = r.mask_input(_Masker(), items, None)
    assert masked[0] is obj
    assert masked[1]["content"] == "Hi <PERSON>"
    assert masked[2] == {"role": "user", "content": None}
    assert (flagged, types) == (True, {"PERSON": 1})
    assert r.mask_input(_Masker(), None, None) == (None, None, False, None)


def test_as_messages_of_no_input_is_empty():
    assert r.as_messages(None) == []


def test_unreadable_response_gives_no_text_and_no_finish_reason():
    assert r.response_text(_Raises()) == ""
    assert r.finish_reason(_Raises()) is None


def test_other_statuses_are_reported_as_they_are():
    assert r.finish_reason(SimpleNamespace(status="failed")) == "failed"
    assert r.finish_reason(SimpleNamespace(status=None)) is None


def test_workload_type_is_sent_on_success_and_on_error():
    ok = r.build_payload("openai", "t", "eng", _response(), 5, "", False, None, "batch")
    err = r.build_error_payload("openai", "t", "eng", "gpt-5.1", 5, "", False, None, "batch", RuntimeError("x"))
    assert ok["workload_type"] == "batch" and err["workload_type"] == "batch"


def _wrapped(cls, emit_error=None):
    emitted = MagicMock()
    if emit_error:
        emitted.emit.side_effect = emit_error
    return cls(api_key="k", tenant_id="t", mask_pii=False, _collector=emitted), emitted


def test_failed_emit_never_breaks_a_responses_call():
    client, _ = _wrapped(SaviOpenAI, emit_error=RuntimeError("collector down"))
    client._inner.responses.create = MagicMock(return_value=_response())
    assert client.responses.create(model="gpt-5.1", input="Hi").output_text == "Hello there"


def test_failed_emit_never_hides_the_providers_error():
    client, _ = _wrapped(SaviOpenAI, emit_error=RuntimeError("collector down"))
    client._inner.responses.create = MagicMock(side_effect=ValueError("from OpenAI"))
    with pytest.raises(ValueError, match="from OpenAI"):
        client.responses.create(model="gpt-5.1", input="Hi")


def test_async_responses_error_is_recorded_and_raised():
    client, emitted = _wrapped(SaviAsyncOpenAI)
    client._inner.responses.create = AsyncMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(client.responses.create(model="gpt-5.1", input="Hi"))
    event = emitted.emit.call_args[0][0]
    assert event["is_error"] is True and event["error_code"] == "RuntimeError"


# collector

def test_age_of_an_unreadable_timestamp_is_unknown():
    assert savi_collector._age({"timestamp_utc": "not a time"}) is None


def test_age_of_a_timestamp_without_a_zone_is_read_as_utc():
    two_hours_ago = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(tzinfo=None).isoformat()
    age = savi_collector._age({"timestamp_utc": two_hours_ago})
    assert timedelta(hours=1, minutes=59) < age < timedelta(hours=2, minutes=1)


def test_call_with_no_timestamp_is_not_kept_for_bulk_import():
    emitter = AsyncEventEmitter(endpoint="http://test", savi_key="sk_test", flush_interval_secs=999)
    assert emitter._rescue(savi_collector._INGEST, {"event_id": "e1"}) is False
    assert len(emitter._late) == 0


def test_more_than_20_refused_events_are_summed_up(caplog):
    emitter = AsyncEventEmitter(endpoint="http://test", savi_key="sk_test", flush_interval_secs=999)
    resp = MagicMock()
    resp.json.return_value = {"rejected": [{"index": i, "event_id": f"e{i}", "reason": "bad"} for i in range(25)]}
    with caplog.at_level(logging.WARNING, logger="savi.collector"):
        emitter._log_rejected(resp)
    messages = [rec.getMessage() for rec in caplog.records]
    assert sum("not stored - bad" in m for m in messages) == 20
    assert messages[-1] == "savi-sdk: 5 more event(s) not stored"


def test_after_fork_every_emitter_restarts_its_sender(monkeypatch):
    emitter = MagicMock()
    monkeypatch.setattr(savi_collector, "_EMITTERS", [emitter])
    savi_collector._restart_all_after_fork()
    emitter._after_fork.assert_called_once()


def test_after_fork_the_child_starts_empty_with_a_new_sender():
    emitter = AsyncEventEmitter(endpoint="http://test", savi_key="sk_test", flush_interval_secs=999)
    emitter.emit({"event_id": "parent"})
    old_thread, old_lock = emitter._thread, emitter._lock
    emitter._after_fork()
    assert len(emitter._buffer) == 0 and len(emitter._late) == 0
    assert emitter._thread is not old_thread and emitter._thread.is_alive()
    assert emitter._lock is not old_lock
    emitter._register_finalizer()


# google_genai

def _genai(**kw):
    return SaviGenAI(client=MagicMock(), tenant_id="t", mask_pii=False, _collector=MagicMock(), **kw)


def test_unreadable_gemini_reply_has_no_finish_reason():
    assert _finish_reason(_Raises()) is None


def test_gemini_personal_data_is_flagged_and_the_request_left_alone():
    models = _genai().models
    models._masker = _Masker()
    flagged, types, fp = models._prepare("Hi SECRET", {})
    assert (flagged, types) == (True, {"PERSON": 1})
    assert fp == fingerprint(("Hi <PERSON>", {}))


def test_gemini_workload_type_is_sent():
    payload = _genai(workload_type="batch").models._payload(
        "gemini-test", SimpleNamespace(usage_metadata=None, candidates=[]), 5, "", False, None)
    assert payload["workload_type"] == "batch"


def test_gemini_failed_emit_still_returns_the_reply():
    client = _genai()
    client._collector.emit.side_effect = RuntimeError("collector down")
    reply = SimpleNamespace(usage_metadata=None, candidates=[], text="Hello")
    client._inner.models.generate_content.return_value = reply
    assert client.models.generate_content(model="gemini-test", contents="Hi") is reply
