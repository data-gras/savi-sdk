"""F1: OpenAI calls SAVI does not wrap pass straight through, and responses.create is counted like chat."""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from openai.types.responses import Response

from savi.azure_openai import SaviAsyncAzureOpenAI, SaviAzureOpenAI
from savi.openai import SaviAsyncOpenAI, SaviOpenAI


def _response(status="completed", incomplete=None, cached=20):
    return Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-5.1", "status": status,
        "incomplete_details": {"reason": incomplete} if incomplete else None,
        "output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "Hello there", "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 120, "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
                  "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 10}, "total_tokens": 150},
    })


class _Masker:
    """Masks the word SECRET, so tests do not need Presidio."""

    def mask(self, text):
        n = text.count("SECRET")
        return text.replace("SECRET", "<PERSON>"), ({"PERSON": n} if n else {})

    def mask_messages(self, messages):
        out = [{**m, "content": self.mask(m["content"])[0]} for m in messages]
        n = sum(m["content"].count("SECRET") for m in messages)
        return out, bool(n), ({"PERSON": n} if n else None)


@pytest.fixture
def collector():
    return MagicMock()


@pytest.fixture
def client(collector):
    return SaviOpenAI(api_key="test-key", tenant_id="ten_test", team_id="eng", mask_pii=False, _collector=collector)


# Pass-through: calls SAVI does not wrap reach OpenAI's own client instead of failing.

def test_unwrapped_client_attributes_pass_through(client):
    assert client.beta is client._inner.beta
    assert client.models is client._inner.models
    assert client.files is client._inner.files
    assert client.responses.retrieve == client._inner.responses.retrieve
    assert client.responses.input_items is client._inner.responses.input_items


def test_unwrapped_resource_methods_pass_through(client):
    assert client.chat.completions.list == client._inner.chat.completions.list
    assert client.chat.completions.with_raw_response is not None
    assert client.embeddings.with_raw_response is not None


def test_private_names_do_not_pass_through(client):
    with pytest.raises(AttributeError):
        client._not_a_thing
    assert getattr(client.chat.completions, "_not_a_thing", None) is None


def test_unknown_names_still_raise_attribute_error(client):
    with pytest.raises(AttributeError):
        client.no_such_resource


def test_async_client_passes_through(collector):
    c = SaviAsyncOpenAI(api_key="k", tenant_id="t", mask_pii=False, _collector=collector)
    assert c.beta is c._inner.beta
    assert c.responses.retrieve == c._inner.responses.retrieve


def test_azure_clients_pass_through(collector):
    for cls in (SaviAzureOpenAI, SaviAsyncAzureOpenAI):
        c = cls(azure_endpoint="https://x.openai.azure.com/", api_key="k", api_version="2024-02-01",
                tenant_id="t", mask_pii=False, _collector=collector)
        assert c.models is c._inner.models
        assert c.chat.completions.list == c._inner.chat.completions.list


# with_options() and copy() keep calls counted.

@pytest.mark.parametrize("method", ["with_options", "copy"])
def test_with_options_returns_a_counted_savi_client(client, collector, method):
    other = getattr(client, method)(timeout=7.0)
    assert isinstance(other, SaviOpenAI)
    assert other._inner is not client._inner and other._inner.timeout == 7.0
    assert other.chat.completions._inner is other._inner and other.responses._inner is other._inner
    assert client.chat.completions._inner is client._inner  # the original is unchanged
    with patch.object(other._inner.responses, "create", return_value=_response()) as call:
        other.responses.create(model="gpt-5.1", input="Hi")
    call.assert_called_once()
    assert collector.emit.call_args[0][0]["tokens_in"] == 120


def test_with_options_new_client_is_marked_for_auto_instrument(client):
    other = client.with_options(max_retries=1)
    assert other._inner.chat.completions._savi_instrumented is True
    assert other._inner.responses._savi_instrumented is True


# responses.create is counted.

def test_responses_create_emits_one_event(client, collector):
    with patch.object(client._inner.responses, "create", return_value=_response()) as call:
        out = client.responses.create(model="gpt-5.1", input="Hi", instructions="Be brief")
    assert out.output_text == "Hello there"
    call.assert_called_once_with(model="gpt-5.1", input="Hi", instructions="Be brief")
    event = collector.emit.call_args[0][0]
    assert event["provider"] == "openai" and event["model"] == "gpt-5.1"
    assert (event["tokens_in"], event["tokens_out"], event["tokens_cached"], event["total_tokens"]) == (120, 30, 20, 150)
    assert event["finish_reason"] == "stop"
    assert event["tenant_id"] == "ten_test" and event["team_id"] == "eng"


def test_responses_cut_short_reports_length(client, collector):
    with patch.object(client._inner.responses, "create",
                      return_value=_response(status="incomplete", incomplete="max_output_tokens")):
        client.responses.create(model="gpt-5.1", input="Hi")
    assert collector.emit.call_args[0][0]["finish_reason"] == "length"


def test_responses_error_is_recorded_and_raised(client, collector):
    with patch.object(client._inner.responses, "create", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            client.responses.create(model="gpt-5.1", input="Hi")
    event = collector.emit.call_args[0][0]
    assert event["is_error"] is True and event["error_code"] == "RuntimeError" and event["model"] == "gpt-5.1"


def test_responses_stream_emits_one_event_when_it_ends(client, collector):
    events = [
        MagicMock(type="response.output_text.delta"),
        MagicMock(type="response.completed", response=_response()),
    ]
    with patch.object(client._inner.responses, "create", return_value=iter(events)):
        stream = client.responses.create(model="gpt-5.1", input="Hi", stream=True)
        collector.emit.assert_not_called()
        assert len(list(stream)) == 2
    event = collector.emit.call_args[0][0]
    assert (event["tokens_in"], event["tokens_out"], event["tokens_cached"]) == (120, 30, 20)
    assert event["finish_reason"] == "stop"


def test_responses_personal_data_is_flagged_and_sent_unmasked_by_default(client, collector):
    client.responses._masker = _Masker()
    with patch.object(client._inner.responses, "create", return_value=_response()) as call:
        client.responses.create(model="gpt-5.1",
                                input=[{"role": "user", "content": [{"type": "input_text", "text": "Hi SECRET"}]}])
    sent = call.call_args.kwargs["input"]
    assert sent[0]["content"][0]["text"] == "Hi SECRET"
    event = collector.emit.call_args[0][0]
    assert event["pii_flagged"] is True and event["pii_types"] == {"PERSON": 1}


def test_responses_send_masked_sends_the_masked_input(client, collector):
    client.responses._masker = _Masker()
    client.responses._send_masked = True
    with patch.object(client._inner.responses, "create", return_value=_response()) as call:
        client.responses.create(model="gpt-5.1", input="Hi SECRET", instructions="Call SECRET")
    assert call.call_args.kwargs["input"] == "Hi <PERSON>"
    assert call.call_args.kwargs["instructions"] == "Call <PERSON>"


def test_responses_policy_check_runs_before_the_call(client):
    precheck = MagicMock()
    precheck.enforce.side_effect = PermissionError("blocked")
    client.responses._precheck = precheck
    with patch.object(client._inner.responses, "create") as call:
        with pytest.raises(PermissionError):
            client.responses.create(model="gpt-5.1", input="Hi")
    call.assert_not_called()
    assert precheck.enforce.call_args[0][:2] == ("openai", "gpt-5.1")


def test_async_responses_create_emits_one_event(collector):
    c = SaviAsyncOpenAI(api_key="k", tenant_id="t", mask_pii=False, _collector=collector)
    with patch.object(c._inner.responses, "create", new=AsyncMock(return_value=_response())):
        asyncio.run(c.responses.create(model="gpt-5.1", input="Hi"))
    assert collector.emit.call_args[0][0]["tokens_in"] == 120


def test_azure_responses_create_reports_azure(collector):
    c = SaviAzureOpenAI(azure_endpoint="https://x.openai.azure.com/", api_key="k", api_version="2025-03-01-preview",
                        tenant_id="t", mask_pii=False, _collector=collector)
    with patch.object(c._inner.responses, "create", return_value=_response()):
        c.responses.create(model="my-deployment", input="Hi")
    assert collector.emit.call_args[0][0]["provider"] == "azure"


# auto_instrument covers responses.create on a plain openai.OpenAI client, over a real HTTP round trip.

def test_auto_instrument_counts_plain_client_responses(collector):
    from savi.auto_instrument import disable_auto_instrumentation, enable_auto_instrumentation

    body = json.dumps(_response().model_dump(mode="json")).encode()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body,
                                                                   headers={"content-type": "application/json"}))
    enable_auto_instrumentation(tenant_id="ten_auto", mask_pii=False, _collector=collector)
    try:
        plain = openai.OpenAI(api_key="k", http_client=httpx.Client(transport=transport))
        out = plain.responses.create(model="gpt-5.1", input="Hi")
    finally:
        disable_auto_instrumentation()
    assert out.output_text == "Hello there"
    event = collector.emit.call_args[0][0]
    assert event["tenant_id"] == "ten_auto" and event["tokens_in"] == 120 and event["finish_reason"] == "stop"


def test_auto_instrument_does_not_double_count_wrapped_client(client, collector):
    from savi.auto_instrument import disable_auto_instrumentation, enable_auto_instrumentation

    auto_collector = MagicMock()
    body = json.dumps(_response().model_dump(mode="json")).encode()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body,
                                                                   headers={"content-type": "application/json"}))
    enable_auto_instrumentation(tenant_id="ten_auto", mask_pii=False, _collector=auto_collector)
    try:
        client._inner = client.responses._inner = openai.OpenAI(api_key="k", http_client=httpx.Client(transport=transport))
        client._inner.responses._savi_instrumented = True
        client.responses.create(model="gpt-5.1", input="Hi")
    finally:
        disable_auto_instrumentation()
    assert collector.emit.call_count == 1
    auto_collector.emit.assert_not_called()
