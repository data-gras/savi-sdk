import json
from unittest.mock import patch

import httpx
import pytest

from savi.precheck import PolicyPrecheck, PrecheckResult, SaviPolicyBlocked


def _reply(decision="allow", **extra):
    body = {"decision": decision, "reason": f"{decision} because", **extra}
    return httpx.Response(200, json=body, request=httpx.Request("POST", "http://x"))


def _precheck(**kw):
    return PolicyPrecheck(savi_key="sk_test", team_id="eng", endpoint="http://savi.test", **kw)


def test_block_decision_raises_with_the_result_attached():
    with patch("savi.precheck.httpx.post", return_value=_reply("block", deciding_policy_id="p1")):
        with pytest.raises(SaviPolicyBlocked) as err:
            _precheck().enforce("openai", "gpt-4o")
    assert err.value.result.deciding_policy_id == "p1"


@pytest.mark.parametrize("decision", ["allow", "alert", "warn"])
def test_non_block_decisions_return_normally(decision):
    with patch("savi.precheck.httpx.post", return_value=_reply(decision)):
        assert _precheck().enforce("openai", "gpt-4o").decision == decision


def test_request_carries_key_team_and_only_the_fields_given():
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        _precheck().check("openai", "gpt-4o", agent_id="a1")
    assert post.call_args.args[0] == "http://savi.test/v1/governance/check"
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer sk_test"}
    assert post.call_args.kwargs["json"] == {"provider": "openai", "model": "gpt-4o", "team_id": "eng", "agent_id": "a1"}


@pytest.mark.parametrize("failure", [ConnectionError("down"), httpx.ReadTimeout("slow")])
def test_unreachable_or_slow_fails_open_and_says_so(failure):
    with patch("savi.precheck.httpx.post", side_effect=failure):
        result = _precheck().enforce("openai", "gpt-4o")  # must not raise
    assert result.decision == "allow" and result.degraded is True


def test_server_error_fails_open():
    bad = httpx.Response(500, request=httpx.Request("POST", "http://x"))
    with patch("savi.precheck.httpx.post", return_value=bad):
        assert _precheck().check("openai", "gpt-4o").degraded is True


def test_repeat_calls_within_the_ttl_cost_one_round_trip():
    with patch("savi.precheck.httpx.post", return_value=_reply("block")) as post:
        pc = _precheck()
        for _ in range(5):
            pc.check("openai", "gpt-4o")
    assert post.call_count == 1


def test_cache_expires_after_the_ttl():
    now = [0.0]
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        pc = _precheck(cache_ttl_seconds=30, _clock=lambda: now[0])
        pc.check("openai", "gpt-4o")
        now[0] = 31
        pc.check("openai", "gpt-4o")
    assert post.call_count == 2


def test_degraded_answers_are_not_cached():
    with patch("savi.precheck.httpx.post", side_effect=ConnectionError("down")) as post:
        pc = _precheck()
        pc.check("openai", "gpt-4o")
        pc.check("openai", "gpt-4o")
    assert post.call_count == 2


def test_cost_estimate_or_event_id_bypasses_the_cache():
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        pc = _precheck()
        pc.check("openai", "gpt-4o")
        pc.check("openai", "gpt-4o", estimated_cost_usd="9.5")
        pc.check("openai", "gpt-4o", event_id="evt-1")
    assert post.call_count == 3
    assert post.call_args_list[1].kwargs["json"]["estimated_cost_usd"] == "9.5"


def test_different_models_are_cached_separately():
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        pc = _precheck()
        pc.check("openai", "gpt-4o")
        pc.check("openai", "gpt-4o-mini")
    assert post.call_count == 2


@pytest.mark.asyncio
async def test_async_block_raises_and_failure_fails_open():
    def handler(request):
        return httpx.Response(200, json={"decision": "block", "reason": "no"})

    real = httpx.AsyncClient
    with patch("savi.precheck.httpx.AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)):
        with pytest.raises(SaviPolicyBlocked):
            await _precheck().aenforce("openai", "gpt-4o")

    def boom(request):
        raise httpx.ConnectError("down")

    with patch("savi.precheck.httpx.AsyncClient", lambda **kw: real(transport=httpx.MockTransport(boom), **kw)):
        result = await _precheck().aenforce("openai", "gpt-4o")
    assert result.decision == "allow" and result.degraded


# ── budget caps (opt-in hard budget stop) ─────────────────────────────────────

def test_run_id_is_sent_when_given_and_left_out_when_not():
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        _precheck().check("openai", "gpt-4o", agent_run_id="run-1")
        _precheck().check("openai", "gpt-4o")
    assert post.call_args_list[0].kwargs["json"]["agent_run_id"] == "run-1"
    assert "agent_run_id" not in post.call_args_list[1].kwargs["json"]


def test_run_id_comes_from_the_active_span_context():
    from savi.context import SpanContext

    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        with SpanContext(workflow_id="wf", run_id="run-from-context"):
            _precheck().check("openai", "gpt-4o")
            _precheck().check("openai", "gpt-4o", agent_run_id="run-explicit")
    assert post.call_args_list[0].kwargs["json"]["agent_run_id"] == "run-from-context"
    assert post.call_args_list[1].kwargs["json"]["agent_run_id"] == "run-explicit"


def test_different_runs_are_cached_separately():
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        pc = _precheck()
        pc.check("openai", "gpt-4o", agent_run_id="run-1")
        pc.check("openai", "gpt-4o", agent_run_id="run-2")
        pc.check("openai", "gpt-4o", agent_run_id="run-1")
    assert post.call_count == 2


def test_budget_fields_are_exposed_and_a_shadow_result_does_not_raise():
    cap = {"kind": "team", "id": "eng", "name": "eng", "spend_usd": 120.0, "cap_usd": 100.0, "period": "monthly"}
    reply = _reply("allow", reason_code="budget_cap", deciding_cap=cap,
                   shadow_would_block=True, budget_enforced=True)
    with patch("savi.precheck.httpx.post", return_value=reply):
        result = _precheck().enforce("openai", "gpt-4o")
    assert result.decision == "allow"
    assert result.shadow_would_block is True
    assert result.reason_code == "budget_cap"
    assert result.deciding_cap == cap


def test_a_budget_block_raises_with_the_cap_attached():
    cap = {"kind": "pool", "id": "p1", "name": "research", "spend_usd": 50.0, "cap_usd": 50.0, "period": "monthly"}
    reply = _reply("block", reason_code="budget_cap", deciding_cap=cap, budget_enforced=True)
    with patch("savi.precheck.httpx.post", return_value=reply):
        with pytest.raises(SaviPolicyBlocked) as err:
            _precheck().enforce("openai", "gpt-4o", agent_run_id="run-1")
    assert err.value.result.deciding_cap["name"] == "research"
    assert err.value.result.reason_code == "budget_cap"


def test_answers_that_involved_a_budget_use_the_short_cache():
    now = [0.0]
    with patch("savi.precheck.httpx.post", return_value=_reply(budget_enforced=True)) as post:
        pc = _precheck(cache_ttl_seconds=30, budget_cache_ttl_seconds=2, _clock=lambda: now[0])
        pc.check("openai", "gpt-4o")
        now[0] = 1
        pc.check("openai", "gpt-4o")
        assert post.call_count == 1          # still inside the 2 second budget window
        now[0] = 3
        pc.check("openai", "gpt-4o")
        assert post.call_count == 2          # a cap can be crossed in seconds


def test_answers_with_no_budget_still_use_the_normal_cache():
    now = [0.0]
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        pc = _precheck(cache_ttl_seconds=30, budget_cache_ttl_seconds=2, _clock=lambda: now[0])
        pc.check("openai", "gpt-4o")
        now[0] = 20
        pc.check("openai", "gpt-4o")
    assert post.call_count == 1


def test_default_is_allow_when_unavailable():
    with patch("savi.precheck.httpx.post", side_effect=ConnectionError("down")):
        result = _precheck().enforce("openai", "gpt-4o")
    assert result.decision == "allow" and result.degraded and result.reason_code is None


def test_on_unavailable_block_refuses_when_savi_is_unreachable():
    with patch("savi.precheck.httpx.post", side_effect=ConnectionError("down")):
        with pytest.raises(SaviPolicyBlocked) as err:
            _precheck(on_unavailable="block").enforce("openai", "gpt-4o")
    assert err.value.result.reason_code == "unavailable"
    assert err.value.result.degraded is True


def test_on_unavailable_block_also_refuses_a_degraded_answer_from_savi():
    with patch("savi.precheck.httpx.post", return_value=_reply("allow", degraded=True)):
        result = _precheck(on_unavailable="block").check("openai", "gpt-4o")
    assert result.decision == "block" and result.reason_code == "unavailable"


def test_on_unavailable_block_does_not_touch_a_normal_answer():
    with patch("savi.precheck.httpx.post", return_value=_reply("allow")):
        assert _precheck(on_unavailable="block").enforce("openai", "gpt-4o").decision == "allow"


def test_a_degraded_refusal_is_not_cached():
    with patch("savi.precheck.httpx.post", side_effect=ConnectionError("down")) as post:
        pc = _precheck(on_unavailable="block")
        pc.check("openai", "gpt-4o")
        pc.check("openai", "gpt-4o")
    assert post.call_count == 2


def test_on_unavailable_must_be_allow_or_block():
    with pytest.raises(ValueError):
        _precheck(on_unavailable="maybe")


@pytest.mark.asyncio
async def test_async_on_unavailable_block_and_budget_fields():
    real = httpx.AsyncClient

    def boom(request):
        raise httpx.ConnectError("down")

    with patch("savi.precheck.httpx.AsyncClient", lambda **kw: real(transport=httpx.MockTransport(boom), **kw)):
        with pytest.raises(SaviPolicyBlocked):
            await _precheck(on_unavailable="block").aenforce("openai", "gpt-4o")

    def handler(request):
        assert json.loads(request.content)["agent_run_id"] == "run-9"
        return httpx.Response(200, json={
            "decision": "block", "reason": "cap reached", "reason_code": "budget_cap",
            "deciding_cap": {"kind": "team", "id": "eng"}, "budget_enforced": True,
        })

    with patch("savi.precheck.httpx.AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)):
        with pytest.raises(SaviPolicyBlocked) as err:
            await _precheck().aenforce("openai", "gpt-4o", agent_run_id="run-9")
    assert err.value.result.reason_code == "budget_cap"


def test_a_paused_answer_is_exposed_and_is_not_a_block():
    reply = _reply("allow", budget_enforced=True, enforcement_paused=True)
    with patch("savi.precheck.httpx.post", return_value=reply):
        result = _precheck().enforce("openai", "gpt-4o")
    assert result.decision == "allow"
    assert result.enforcement_paused is True
    assert result.shadow_would_block is False


def test_enforcement_paused_defaults_to_false_for_an_older_server():
    with patch("savi.precheck.httpx.post", return_value=_reply("allow")):
        assert _precheck().check("openai", "gpt-4o").enforcement_paused is False


def test_a_paused_answer_is_cached_only_for_the_short_budget_time():
    reply = _reply("allow", budget_enforced=True, enforcement_paused=True)
    now = [0.0]
    pc = _precheck(cache_ttl_seconds=30.0, budget_cache_ttl_seconds=2.0, _clock=lambda: now[0])
    with patch("savi.precheck.httpx.post", return_value=reply) as post:
        pc.check("openai", "gpt-4o")
        now[0] = 1.0
        pc.check("openai", "gpt-4o")
        assert post.call_count == 1
        now[0] = 3.0
        pc.check("openai", "gpt-4o")
        assert post.call_count == 2   # resuming in SAVI takes effect within seconds


def test_workflow_id_comes_from_the_active_span_context_and_can_be_given():
    from savi.context import SpanContext

    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        with SpanContext(workflow_id="wf-from-context", run_id="r1"):
            _precheck().check("openai", "gpt-4o")
            _precheck().check("openai", "gpt-4o", workflow_id="wf-explicit")
        _precheck().check("openai", "gpt-4o")
    assert post.call_args_list[0].kwargs["json"]["workflow_id"] == "wf-from-context"
    assert post.call_args_list[1].kwargs["json"]["workflow_id"] == "wf-explicit"
    assert "workflow_id" not in post.call_args_list[2].kwargs["json"]


def test_different_workflows_are_cached_separately():
    with patch("savi.precheck.httpx.post", return_value=_reply()) as post:
        pc = _precheck()
        pc.check("openai", "gpt-4o", workflow_id="a")
        pc.check("openai", "gpt-4o", workflow_id="b")
        pc.check("openai", "gpt-4o", workflow_id="a")
    assert post.call_count == 2


def test_a_spend_cap_refusal_is_never_cached_so_every_refused_call_is_counted():
    cap = {"kind": "team", "id": "t1", "name": "Eng", "spend_usd": 10, "cap_usd": 10, "period": "monthly"}
    refusal = _reply("block", reason_code="budget_cap", deciding_cap=cap, budget_enforced=True)
    with patch("savi.precheck.httpx.post", return_value=refusal) as post:
        pc = _precheck()
        for _ in range(3):
            assert pc.check("openai", "gpt-4o").decision == "block"
    assert post.call_count == 3


def test_an_agent_answer_uses_the_short_cache_because_the_agent_can_be_paused_in_seconds():
    now = [0.0]
    with patch("savi.precheck.httpx.post", return_value=_reply(short_lived=True)) as post:
        pc = _precheck(cache_ttl_seconds=30, budget_cache_ttl_seconds=2, _clock=lambda: now[0])
        pc.check("openai", "gpt-4o", agent_id="a1")
        now[0] = 1
        pc.check("openai", "gpt-4o", agent_id="a1")
        assert post.call_count == 1          # inside the 2 second window
        now[0] = 3
        pc.check("openai", "gpt-4o", agent_id="a1")
        assert post.call_count == 2          # an agent can be paused between two checks


def test_a_refusal_because_the_agent_is_paused_carries_the_reason_and_is_never_cached():
    refusal = _reply("block", reason_code="agent_paused", short_lived=True)
    with patch("savi.precheck.httpx.post", return_value=refusal) as post:
        pc = _precheck()
        with pytest.raises(SaviPolicyBlocked) as err:
            pc.enforce("openai", "gpt-4o", agent_id="a1")
        assert err.value.result.reason_code == "agent_paused"
        for _ in range(2):
            assert pc.check("openai", "gpt-4o", agent_id="a1").decision == "block"
    assert post.call_count == 3              # each repeat asks again, so the call resumes when the pause clears


def test_an_older_server_without_the_field_still_works():
    with patch("savi.precheck.httpx.post", return_value=_reply()):
        assert _precheck().check("openai", "gpt-4o", agent_id="a1").short_lived is False


def test_many_runs_do_not_grow_the_cache_without_limit():
    with patch("savi.precheck.httpx.post", return_value=_reply()):
        pc = _precheck()
        for i in range(10_000):
            pc.check("openai", "gpt-4o", agent_run_id=f"run-{i}")
    assert len(pc._cache) <= 1024


def test_a_full_cache_drops_expired_answers_first_then_the_oldest():
    now = [0.0]
    normal, budget = _reply(), _reply(budget_enforced=True)
    with patch("savi.precheck.httpx.post", return_value=normal) as post:
        pc = _precheck(max_cache_entries=3, cache_ttl_seconds=30, budget_cache_ttl_seconds=2,
                       _clock=lambda: now[0])
        pc.check("openai", "gpt-4o", agent_run_id="a")          # oldest, held 30 s
        post.return_value = budget
        pc.check("openai", "gpt-4o", agent_run_id="short")      # held 2 s
        post.return_value = normal
        pc.check("openai", "gpt-4o", agent_run_id="b")
        now[0] = 5.0                                              # "short" has expired, "a" has not
        pc.check("openai", "gpt-4o", agent_run_id="c")
        calls = post.call_count
        pc.check("openai", "gpt-4o", agent_run_id="a")
        assert post.call_count == calls                          # "a" kept: the expired answer made room
        pc.check("openai", "gpt-4o", agent_run_id="d")           # full, nothing expired: oldest ("a") goes
        pc.check("openai", "gpt-4o", agent_run_id="a")
        assert post.call_count == calls + 2
