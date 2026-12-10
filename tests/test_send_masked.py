"""Build list item 3, SDK side (3 Dec 2026): the pre-call check is told which types of personal data the prompt holds,
and send_masked=True sends the provider the masked prompt so a rule that allows masked data lets the call through."""
from unittest.mock import MagicMock, patch

import httpx
import pytest

from savi.anthropic import SaviAnthropic
from savi.openai import SaviOpenAI
from savi.precheck import PolicyPrecheck, PrecheckResult

RAW = [{"role": "user", "content": "My TFN is 123 456 782"}]
MASKED = [{"role": "user", "content": "My TFN is <AU_TFN>"}]


class FakeMasker:
    def mask_messages(self, messages):
        return (MASKED, True, {"AU_TFN": 1}) if messages == RAW else (messages, False, None)

    def mask(self, text):
        return ("My TFN is <AU_TFN>", {"AU_TFN": 1}) if "123" in text else (text, {})


class RecordingPrecheck(PolicyPrecheck):
    def __init__(self):
        super().__init__(savi_key="sk_test", team_id="engineering", endpoint="http://savi.test")
        self.asked = []

    def check(self, provider, model, agent_id=None, **kwargs):
        self.asked.append((kwargs.get("data_types"), kwargs.get("data_masked")))
        return PrecheckResult("allow", "ok")


def _response():
    r = MagicMock()
    r.model = "gpt-4o"
    r.usage.prompt_tokens = r.usage.input_tokens = 10
    r.usage.completion_tokens = r.usage.output_tokens = 5
    r.usage.total_tokens = 15
    return r


def _client(cls, send_masked, pc=None):
    with patch(f"{cls.__module__}._build_masker", return_value=FakeMasker()):
        return cls(api_key="k", savi_key="sk_test", tenant_id="t", team_id="engineering",
                   precheck=pc, send_masked=send_masked, _collector=MagicMock())


def _report(client):
    return client._collector.emit.call_args[0][0]


def test_send_masked_sends_the_masked_prompt_and_says_so():
    pc = RecordingPrecheck()
    client = _client(SaviOpenAI, True, pc)
    with patch.object(client._inner.chat.completions, "create", return_value=_response()) as inner:
        client.chat.completions.create(model="gpt-4o", messages=RAW)
    assert inner.call_args.kwargs["messages"] == MASKED
    assert pc.asked == [(["AU_TFN"], True)]
    assert _report(client)["pii_masked_before_send"] is True


def test_by_default_the_prompt_goes_as_written_and_the_check_knows_it_is_not_masked():
    pc = RecordingPrecheck()
    client = _client(SaviOpenAI, False, pc)
    with patch.object(client._inner.chat.completions, "create", return_value=_response()) as inner:
        client.chat.completions.create(model="gpt-4o", messages=RAW)
    assert inner.call_args.kwargs["messages"] == RAW
    assert pc.asked == [(["AU_TFN"], False)]
    assert "pii_masked_before_send" not in _report(client)


def test_a_prompt_with_no_personal_data_is_not_marked_masked():
    client = _client(SaviOpenAI, True)
    clean = [{"role": "user", "content": "Hi"}]
    with patch.object(client._inner.chat.completions, "create", return_value=_response()) as inner:
        client.chat.completions.create(model="gpt-4o", messages=clean)
    assert inner.call_args.kwargs["messages"] == clean
    assert "pii_masked_before_send" not in _report(client)


def test_embeddings_and_anthropic_send_the_masked_text_too():
    client = _client(SaviOpenAI, True)
    with patch.object(client._inner.embeddings, "create", return_value=_response()) as inner:
        client.embeddings.create(model="text-embedding-3-small", input="My TFN is 123 456 782")
    assert inner.call_args.kwargs["input"] == "My TFN is <AU_TFN>"
    client = _client(SaviAnthropic, True)
    with patch.object(client._inner.messages, "create", return_value=_response()) as inner:
        client.messages.create(model="claude-sonnet-5-5", messages=RAW, max_tokens=10)
    assert inner.call_args.kwargs["messages"] == MASKED


def test_send_masked_without_masking_is_refused_at_setup():
    with pytest.raises(ValueError, match="needs PII masking"):
        SaviOpenAI(api_key="k", savi_key="sk_test", tenant_id="t", mask_pii=False, send_masked=True,
                   _collector=MagicMock())


def test_the_check_sends_type_names_and_caches_masked_and_unmasked_apart():
    pc = PolicyPrecheck(savi_key="sk_test", team_id="engineering", endpoint="http://savi.test")
    sent = []

    def _post(url, headers=None, timeout=None, json=None):
        sent.append(json)
        return httpx.Response(200, json={"decision": "allow", "reason": "ok"}, request=httpx.Request("POST", url))

    with patch("savi.precheck.httpx.post", side_effect=_post):
        pc.check("openai", "gpt-4o", data_types=["EMAIL_ADDRESS", "AU_TFN"], data_masked=True)
        pc.check("openai", "gpt-4o", data_types=["AU_TFN", "EMAIL_ADDRESS"], data_masked=True)
        pc.check("openai", "gpt-4o", data_types=["AU_TFN", "EMAIL_ADDRESS"], data_masked=False)
        pc.check("openai", "gpt-4o")
    assert sent[0]["data_types"] == ["AU_TFN", "EMAIL_ADDRESS"] and sent[0]["data_masked"] is True
    assert len(sent) == 3 and sent[1]["data_masked"] is False
    assert "data_types" not in sent[2] and "data_masked" not in sent[2]
