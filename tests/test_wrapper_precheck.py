"""The wrappers' precheck= option (2 Dec 2026): one setting checks SAVI's policies and caps before each call."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from savi.anthropic import SaviAnthropic, SaviAsyncAnthropic
from savi.context import start_run
from savi.openai import SaviAsyncOpenAI, SaviOpenAI
from savi.precheck import PolicyPrecheck, PrecheckResult, SaviPolicyBlocked, resolve_precheck


class FakePrecheck(PolicyPrecheck):
    """Answers from a fixed decision and records what it was asked."""

    def __init__(self, decision="allow"):
        super().__init__(savi_key="sk_test", team_id="engineering", endpoint="http://savi.test")
        self.decision = decision
        self.asked = []

    def check(self, provider, model, agent_id=None, **kwargs):
        self.asked.append((provider, model, agent_id))
        return PrecheckResult(self.decision, "test policy", "pol-1", False)

    async def acheck(self, provider, model, agent_id=None, **kwargs):
        return self.check(provider, model, agent_id=agent_id)


def _response(model="gpt-4o"):
    r = MagicMock()
    r.model = model
    r.usage.prompt_tokens = r.usage.input_tokens = 10
    r.usage.completion_tokens = r.usage.output_tokens = 5
    r.usage.total_tokens = 15
    return r


def _openai(precheck):
    return SaviOpenAI(api_key="k", savi_key="sk_test", tenant_id="t", team_id="engineering", mask_pii=False,
                      precheck=precheck, _collector=MagicMock())


MSG = [{"role": "user", "content": "Hi"}]


def test_off_by_default_never_asks():
    client = SaviOpenAI(api_key="k", savi_key="sk_test", tenant_id="t", mask_pii=False, _collector=MagicMock())
    assert client.chat.completions._precheck is None
    with patch.object(client._inner.chat.completions, "create", return_value=_response()) as inner:
        client.chat.completions.create(model="gpt-4o", messages=MSG)
    inner.assert_called_once()


def test_a_block_stops_the_call_before_it_reaches_the_provider():
    pc = FakePrecheck("block")
    client = _openai(pc)
    with patch.object(client._inner.chat.completions, "create", return_value=_response()) as inner:
        with pytest.raises(SaviPolicyBlocked):
            client.chat.completions.create(model="gpt-4o", messages=MSG)
    inner.assert_not_called()
    client._collector.emit.assert_not_called()
    assert pc.asked == [("openai", "gpt-4o", None)]


def test_an_allow_lets_the_call_through():
    pc = FakePrecheck("allow")
    client = _openai(pc)
    with patch.object(client._inner.chat.completions, "create", return_value=_response()) as inner:
        client.chat.completions.create(model="gpt-4o", messages=MSG)
    inner.assert_called_once()


def test_embeddings_are_checked_too():
    pc = FakePrecheck("block")
    client = _openai(pc)
    with patch.object(client._inner.embeddings, "create", return_value=_response("text-embedding-3-small")) as inner:
        with pytest.raises(SaviPolicyBlocked):
            client.embeddings.create(model="text-embedding-3-small", input="hello")
    inner.assert_not_called()


def test_the_active_runs_agent_is_sent_so_agent_rules_apply():
    pc = FakePrecheck("allow")
    client = _openai(pc)
    with patch.object(client._inner.chat.completions, "create", return_value=_response()):
        with start_run(workflow_id="wf", agent_id="sql-generator"):
            client.chat.completions.create(model="gpt-4o", messages=MSG)
    assert pc.asked == [("openai", "gpt-4o", "sql-generator")]


def test_a_cached_answer_is_still_checked():
    pc = FakePrecheck("allow")
    client = SaviOpenAI(api_key="k", savi_key="sk_test", tenant_id="t", mask_pii=False, enable_cache=True,
                        precheck=pc, _collector=MagicMock())
    with patch.object(client._inner.chat.completions, "create", return_value=_response()):
        client.chat.completions.create(model="gpt-4o", messages=MSG)
        pc.decision = "block"
        with pytest.raises(SaviPolicyBlocked):
            client.chat.completions.create(model="gpt-4o", messages=MSG)


def test_anthropic_block_stops_the_call():
    pc = FakePrecheck("block")
    client = SaviAnthropic(api_key="k", savi_key="sk_test", tenant_id="t", mask_pii=False, precheck=pc,
                           _collector=MagicMock())
    with patch.object(client._inner.messages, "create", return_value=_response("claude-sonnet-4-6")) as inner:
        with pytest.raises(SaviPolicyBlocked):
            client.messages.create(model="claude-sonnet-4-6", messages=MSG, max_tokens=10)
    inner.assert_not_called()
    assert pc.asked == [("anthropic", "claude-sonnet-4-6", None)]


@pytest.mark.asyncio
async def test_async_openai_block_stops_the_call():
    pc = FakePrecheck("block")
    client = SaviAsyncOpenAI(api_key="k", savi_key="sk_test", tenant_id="t", mask_pii=False, precheck=pc,
                             _collector=MagicMock())
    with patch.object(client._inner.chat.completions, "create", new=AsyncMock(return_value=_response())) as inner:
        with pytest.raises(SaviPolicyBlocked):
            await client.chat.completions.create(model="gpt-4o", messages=MSG)
    inner.assert_not_called()


@pytest.mark.asyncio
async def test_async_anthropic_block_stops_the_call():
    pc = FakePrecheck("block")
    client = SaviAsyncAnthropic(api_key="k", savi_key="sk_test", tenant_id="t", mask_pii=False, precheck=pc,
                                _collector=MagicMock())
    with patch.object(client._inner.messages, "create", new=AsyncMock(return_value=_response("claude-sonnet-4-6"))) as inner:
        with pytest.raises(SaviPolicyBlocked):
            await client.messages.create(model="claude-sonnet-4-6", messages=MSG, max_tokens=10)
    inner.assert_not_called()


def test_precheck_true_builds_one_from_the_clients_own_settings():
    pc = resolve_precheck(True, "sk_abc", "finance", "https://savi.example/")
    assert isinstance(pc, PolicyPrecheck)
    assert pc._url == "https://savi.example/v1/governance/check"
    assert pc._team_id == "finance"


def test_precheck_true_without_a_savi_key_is_refused():
    with pytest.raises(ValueError):
        resolve_precheck(True, None, "finance", "https://savi.example")


def test_anything_else_is_refused():
    with pytest.raises(TypeError):
        resolve_precheck("yes", "sk", "t", "https://savi.example")
