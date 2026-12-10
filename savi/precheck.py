"""PolicyPrecheck, opt-in "would SAVI block this call?" before you make it.

The provider wrappers report each call after it returns, so a SAVI block policy
or a spend cap takes effect at intake and cannot stop that call. Call this first
if you want a policy or a budget cap to stop the call itself:

    precheck = PolicyPrecheck(savi_key="sk_...", team_id="engineering")
    precheck.enforce("openai", "gpt-4o")        # raises SaviPolicyBlocked on a block
    client.chat.completions.create(...)

Nothing here runs unless you call it, so the wrappers keep their latency and
behaviour. The check is read-only on the server (no event is recorded; the real
call is recorded when the wrapper reports it).

Budget caps: a pool or team cap set to "block" in SAVI makes the check answer
"block" once its spend has reached the cap; one set to "shadow" answers "allow"
and sets `shadow_would_block`. If the account owner has paused enforcement in SAVI,
a cap that would have acted answers "allow" with `enforcement_paused=True`. Pool caps need the run: pass `agent_run_id`, or call
inside an active `SpanContext` and its run id is used. Team caps need only the
team. The SDK's own `team_id` is always sent.

When SAVI cannot answer (a timeout, an unreachable SAVI, any error, or an answer
the server marks degraded) the default is to fail open: "allow" with
degraded=True, never an exception, because a policy service outage must not stop
your application. If you would rather refuse than risk overspend, pass
`on_unavailable="block"`: an unavailable answer then becomes a "block" with
reason_code "unavailable". That choice is yours; SAVI defaults to allow.

Answers are cached briefly per (provider, model, team, agent, run). Policy
answers use `cache_ttl_seconds`. An answer that involved a budget cap in shadow or
block mode, or that is about an agent (loop protection can pause an agent at any
moment), can go stale in seconds, so it uses the shorter
`budget_cache_ttl_seconds` instead. A refusal because loop protection paused the
agent (reason_code "agent_paused") is never cached. A cap is not an exact ceiling: spend is added
when a call is reported, so calls already in flight when it is reached can push
spend past it. Use `enforce` to raise on a block, or `check` to look at the
decision yourself.
"""
import logging
import os
import threading
import time
from typing import NamedTuple, Optional

import httpx

_log = logging.getLogger(__name__)

_DEFAULT_ENDPOINT = os.environ.get("SAVI_ENDPOINT", "https://api.datagras.com")


class PrecheckResult(NamedTuple):
    decision: str  # "allow" | "alert" | "warn" | "block"
    reason: str
    deciding_policy_id: Optional[str] = None
    degraded: bool = False
    # Budget fields. reason_code is "budget_cap" when a cap decided or would have
    # decided, and "unavailable" when on_unavailable="block" refused an answer
    # SAVI could not give. deciding_cap names the cap (kind, id, name, spend_usd,
    # cap_usd, period).
    reason_code: Optional[str] = None
    deciding_cap: Optional[dict] = None
    shadow_would_block: bool = False
    # True when a cap in shadow or block mode was consulted, even if the call was
    # under it.
    budget_enforced: bool = False
    # True when a cap in shadow or block mode would have acted but the tenant-wide off
    # switch is on in SAVI, so the answer is "allow" as if every cap were alert only.
    enforcement_paused: bool = False
    # True when the answer is about an agent, so it can change within seconds: loop protection can pause an agent at
    # any moment. reason_code is "agent_paused" when it has.
    short_lived: bool = False


class SaviPolicyBlocked(Exception):
    """A SAVI block policy or a spend cap applies to this call."""

    def __init__(self, result: PrecheckResult):
        super().__init__(result.reason)
        self.result = result


def _allow_degraded(reason: str) -> PrecheckResult:
    return PrecheckResult("allow", reason, None, True)


class PolicyPrecheck:
    def __init__(
        self,
        savi_key: str,
        team_id: str,
        endpoint: str = _DEFAULT_ENDPOINT,
        timeout: float = 0.25,
        cache_ttl_seconds: float = 30.0,
        budget_cache_ttl_seconds: float = 2.0,
        on_unavailable: str = "allow",
        max_cache_entries: int = 1024,
        _clock=time.monotonic,
    ):
        if on_unavailable not in ("allow", "block"):
            raise ValueError("on_unavailable must be 'allow' or 'block'")
        self._url = f"{endpoint.rstrip('/')}/v1/governance/check"
        self._headers = {"Authorization": f"Bearer {savi_key}"}
        self._team_id = team_id
        self._timeout = timeout
        self._ttl = cache_ttl_seconds
        self._budget_ttl = budget_cache_ttl_seconds
        self._on_unavailable = on_unavailable
        self._clock = _clock
        self._max_entries = max(1, int(max_cache_entries))
        self._lock = threading.Lock()
        self._cache: "dict[tuple, tuple[float, PrecheckResult]]" = {}

    def _key(self, provider, model, agent_id, agent_run_id, workflow_id=None, data_types=(), data_masked=False):
        return (provider, model, self._team_id, agent_id, agent_run_id, workflow_id, tuple(sorted(data_types)), data_masked)

    def _cached(self, key) -> "Optional[PrecheckResult]":
        hit = self._cache.get(key)
        if hit is not None and self._clock() < hit[0]:
            return hit[1]
        return None

    def _remember(self, key, result: PrecheckResult) -> None:
        # A degraded answer is not a real decision, so it is never cached: the
        # next call should ask again once SAVI is reachable.
        if result.degraded:
            return
        # A call a spend cap refused is recorded by SAVI only when the check reaches it, so a cached refusal would
        # leave every repeat out of the Savings block count. Refusals are never cached; each one asks again.
        if result.decision == "block" and result.reason_code == "budget_cap":
            return
        # A paused agent is paused for a short, fixed time. Caching the refusal would keep refusing after the pause
        # clears, so each call asks again.
        if result.decision == "block" and result.reason_code == "agent_paused":
            return
        # An answer about an agent can flip to "paused" within seconds, so it is held no longer than a budget answer.
        ttl = min(self._ttl, self._budget_ttl) if (result.budget_enforced or result.short_lived) else self._ttl
        if ttl > 0:
            now = self._clock()
            with self._lock:
                self._cache.pop(key, None)
                if len(self._cache) >= self._max_entries:
                    self._prune(now)
                self._cache[key] = (now + ttl, result)

    def _prune(self, now: float) -> None:
        # Each agent run gets its own key, so a long-lived service would grow the cache without end.
        for k in [k for k, (expires, _) in self._cache.items() if expires <= now]:
            del self._cache[k]
        while len(self._cache) >= self._max_entries:
            del self._cache[next(iter(self._cache))]

    @staticmethod
    def _current_run_id() -> "Optional[str]":
        # Imported here so this module has no import-time dependency on the
        # context module.
        from savi.context import get_current_context

        ctx = get_current_context()
        return ctx.run_id if ctx else None

    @staticmethod
    def _current_workflow_id() -> "Optional[str]":
        from savi.context import get_current_context

        ctx = get_current_context()
        return ctx.workflow_id if ctx else None

    def _body(self, provider, model, agent_id, agent_run_id, event_id, estimated_cost_usd, workflow_id=None,
              data_types=(), data_masked=False) -> dict:
        body = {"provider": provider, "model": model, "team_id": self._team_id}
        if data_types:
            # Type names only ("AU_TFN"), never the values.
            body["data_types"] = sorted(data_types)
            body["data_masked"] = bool(data_masked)
        if agent_id:
            body["agent_id"] = agent_id
        if agent_run_id:
            body["agent_run_id"] = agent_run_id
        if workflow_id:
            body["workflow_id"] = workflow_id
        if event_id:
            body["event_id"] = event_id
        if estimated_cost_usd:
            body["estimated_cost_usd"] = str(estimated_cost_usd)
        return body

    @staticmethod
    def _parse(resp: "httpx.Response") -> PrecheckResult:
        resp.raise_for_status()
        data = resp.json()
        return PrecheckResult(
            decision=data["decision"], reason=data.get("reason", ""),
            deciding_policy_id=data.get("deciding_policy_id"), degraded=bool(data.get("degraded", False)),
            reason_code=data.get("reason_code"), deciding_cap=data.get("deciding_cap"),
            shadow_would_block=bool(data.get("shadow_would_block", False)),
            budget_enforced=bool(data.get("budget_enforced", False)),
            enforcement_paused=bool(data.get("enforcement_paused", False)),
            short_lived=bool(data.get("short_lived", False)),
        )

    def _unavailable(self, reason: str) -> PrecheckResult:
        if self._on_unavailable == "block":
            return PrecheckResult(
                "block", f"{reason} Refusing the call because on_unavailable='block'.",
                None, True, reason_code="unavailable",
            )
        return _allow_degraded(f"{reason} Allowing the call.")

    def _apply_unavailable_policy(self, result: PrecheckResult) -> PrecheckResult:
        """A degraded answer from SAVI itself is an unavailable answer too."""
        if result.degraded and result.decision != "block":
            return self._unavailable(result.reason or "SAVI could not fully check this call.")
        return result

    def _resolve_run(self, agent_run_id):
        return agent_run_id or self._current_run_id()

    def check(self, provider: str, model: str, agent_id: "str | None" = None,
              event_id: "str | None" = None, estimated_cost_usd=None,
              agent_run_id: "str | None" = None, workflow_id: "str | None" = None,
              data_types=None, data_masked: bool = False) -> PrecheckResult:
        """Never raises. A per-call `event_id` or cost estimate bypasses the cache,
        since either can change the answer. `workflow_id` defaults to the active
        run context's workflow; SAVI records it with a refused call, nothing decides on it."""
        agent_run_id = self._resolve_run(agent_run_id)
        workflow_id = workflow_id or self._current_workflow_id()
        data_types = tuple(data_types or ())
        key = self._key(provider, model, agent_id, agent_run_id, workflow_id, data_types, data_masked)
        use_cache = event_id is None and not estimated_cost_usd
        if use_cache:
            hit = self._cached(key)
            if hit is not None:
                return hit
        try:
            resp = httpx.post(
                self._url, headers=self._headers, timeout=self._timeout,
                json=self._body(provider, model, agent_id, agent_run_id, event_id, estimated_cost_usd, workflow_id,
                                 data_types, data_masked),
            )
            result = self._parse(resp)
        except Exception as exc:
            _log.debug("savi.precheck: unavailable - %s: %s", type(exc).__name__, exc)
            return self._unavailable("Could not reach SAVI to check policies.")
        result = self._apply_unavailable_policy(result)
        if use_cache:
            self._remember(key, result)
        return result

    async def acheck(self, provider: str, model: str, agent_id: "str | None" = None,
                     event_id: "str | None" = None, estimated_cost_usd=None,
                     agent_run_id: "str | None" = None, workflow_id: "str | None" = None,
                     data_types=None, data_masked: bool = False) -> PrecheckResult:
        agent_run_id = self._resolve_run(agent_run_id)
        workflow_id = workflow_id or self._current_workflow_id()
        data_types = tuple(data_types or ())
        key = self._key(provider, model, agent_id, agent_run_id, workflow_id, data_types, data_masked)
        use_cache = event_id is None and not estimated_cost_usd
        if use_cache:
            hit = self._cached(key)
            if hit is not None:
                return hit
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    self._url, headers=self._headers,
                    json=self._body(provider, model, agent_id, agent_run_id, event_id, estimated_cost_usd, workflow_id,
                                 data_types, data_masked),
                )
            result = self._parse(resp)
        except Exception as exc:
            _log.debug("savi.precheck: unavailable - %s: %s", type(exc).__name__, exc)
            return self._unavailable("Could not reach SAVI to check policies.")
        result = self._apply_unavailable_policy(result)
        if use_cache:
            self._remember(key, result)
        return result

    def enforce(self, provider: str, model: str, **kwargs) -> PrecheckResult:
        """`check`, raising SaviPolicyBlocked when the decision is "block"."""
        result = self.check(provider, model, **kwargs)
        if result.decision == "block":
            raise SaviPolicyBlocked(result)
        return result

    async def aenforce(self, provider: str, model: str, **kwargs) -> PrecheckResult:
        result = await self.acheck(provider, model, **kwargs)
        if result.decision == "block":
            raise SaviPolicyBlocked(result)
        return result


def resolve_precheck(precheck, savi_key, team_id, endpoint) -> "Optional[PolicyPrecheck]":
    """The wrappers' `precheck=` option: None or False is off, True builds one from the client's own key, team and
    endpoint, and a PolicyPrecheck is used as given (for a custom timeout or on_unavailable)."""
    if precheck is None or precheck is False:
        return None
    if precheck is True:
        if not savi_key:
            raise ValueError("precheck=True needs savi_key; local mode has no SAVI to ask")
        return PolicyPrecheck(savi_key=savi_key, team_id=team_id, endpoint=endpoint)
    if isinstance(precheck, PolicyPrecheck):
        return precheck
    raise TypeError("precheck must be True, False, None or a PolicyPrecheck")


def _context_agent() -> "Optional[str]":
    from savi.context import get_current_context

    ctx = get_current_context()
    return ctx.agent_id if ctx else None


def guard(precheck: "Optional[PolicyPrecheck]", provider: str, model: str, pii_types=None, data_masked=False) -> None:
    """Called by a wrapper before the provider call; raises SaviPolicyBlocked on a block. The active run's agent is
    sent so agent rules and a paused agent apply, and the types of personal data found so data-type rules apply."""
    if precheck is not None:
        precheck.enforce(provider, model, agent_id=_context_agent(), data_types=list(pii_types or ()),
                         data_masked=data_masked)


async def aguard(precheck: "Optional[PolicyPrecheck]", provider: str, model: str, pii_types=None, data_masked=False) -> None:
    if precheck is not None:
        await precheck.aenforce(provider, model, agent_id=_context_agent(), data_types=list(pii_types or ()),
                                data_masked=data_masked)


def masked_reporter(emit, send_masked: bool, masker):
    """send_masked=True sends the provider the masked prompt. Each report that found personal data then says it was
    masked before sending, which a data-type rule that allows masked data checks at intake."""
    if not send_masked:
        return emit
    if masker is None:
        raise ValueError("send_masked=True needs PII masking: install 'savi-sdk[pii]' and leave mask_pii on")

    def _emit(payload):
        if payload.get("pii_flagged"):
            payload = {**payload, "pii_masked_before_send": True}
        return emit(payload)
    return _emit
