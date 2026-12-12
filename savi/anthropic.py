import logging
import os
import time
import uuid
from datetime import datetime, timezone
from anthropic import Anthropic as _Anthropic
from anthropic.types import Message
from savi.context import attribution_fields
from savi.precheck import PolicyPrecheck, aguard, guard, masked_reporter, resolve_precheck
from savi.local import resolve_emitter
from savi.pii import fingerprint
from savi.cache import ResponseCache
from savi import usage as _usage
from savi import anthropic_stream
from savi._passthrough import ClientPassThrough, PassThrough, mark_anthropic_instrumented
from savi.content import ContentCapture, resolve_capture, AnthropicContentMixin

try:
    from anthropic import AsyncAnthropic as _AsyncAnthropic
except ImportError:  # pragma: no cover, anthropic always ships both; defensive only
    _AsyncAnthropic = None

_log = logging.getLogger(__name__)

_DEFAULT_ENDPOINT = os.environ.get("SAVI_ENDPOINT", "https://api.datagras.com")


def _build_masker(mask_pii, pii_entities, pii_exclude_entities=None):
    # mask_pii is None (the default) means "on if possible" - Presidio missing
    # degrades to unmasked with a warning. mask_pii=True is an explicit ask
    # for the compliance guarantee, so a missing dependency stays a hard
    # failure rather than a silent gap. mask_pii=False skips masking entirely.
    if mask_pii is False:
        return None
    from savi.pii import PiiMasker
    try:
        return PiiMasker(entities=pii_entities, exclude_entities=pii_exclude_entities)
    except ImportError:
        if mask_pii is True:
            raise
        _log.warning(
            "PII masking is on by default but Presidio isn't installed - "
            "continuing without masking. Install with: pip install 'savi-sdk[pii]', "
            "or pass mask_pii=False to silence this warning."
        )
        return None


def _client_kwargs(api_key, timeout, max_retries, base_url=None):
    kwargs = {"api_key": api_key}
    # A company AI gateway in front of Anthropic. Left out, Anthropic's client reads ANTHROPIC_BASE_URL.
    if base_url is not None:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = timeout
    if max_retries is not None:
        kwargs["max_retries"] = max_retries
    return kwargs


class SaviAnthropic(ClientPassThrough):
    """Drop-in Anthropic replacement. Tracks cache_read_input_tokens for
    accurate cost, and (with mask_pii, on by default) detects PII in prompts
    so SAVI's own telemetry never stores it. The request Anthropic itself
    receives is never modified by this; see _scan_system_for_pii below."""
    _mark = staticmethod(mark_anthropic_instrumented)

    def __init__(self, api_key: str, savi_key: "str | None" = None, tenant_id: "str | None" = None,
                 team_id: str = "default",
                 endpoint: str = _DEFAULT_ENDPOINT,
                 batch_size: int = 100,
                 flush_interval_secs: float = 5.0,
                 mask_pii: "bool | None" = None,
                 pii_entities: "list | None" = None,
                 pii_exclude_entities: "list | None" = None,
                 workload_type: "str | None" = None,
                 timeout: "float | None" = None,
                 max_retries: "int | None" = None,
                 base_url: "str | None" = None,
                 enable_cache: bool = False,
                 cache_scope: str = "user",
                 cache_ttl_seconds: float = 300.0,
                 cache_max_size: int = 1000,
                 local_mode: bool = False,
                 local_pricing: "dict[str, tuple[float, float]] | None" = None,
                 capture_content: "bool | ContentCapture" = False,
                 # True checks SAVI's policies and caps before each call and raises SaviPolicyBlocked on a block.
                 precheck: "bool | PolicyPrecheck | None" = None,
                 # True sends the provider the prompt with personal data masked, so a rule that allows masked data lets it through.
                 send_masked: bool = False,
                 _collector=None):
        self._inner     = _Anthropic(**_client_kwargs(api_key, timeout, max_retries, base_url))
        self._tenant_id = tenant_id
        self._team_id   = team_id
        self._collector = _collector or resolve_emitter(
            savi_key, tenant_id, local_mode, endpoint,
            batch_size, flush_interval_secs, local_pricing,
        )
        masker = _build_masker(mask_pii, pii_entities, pii_exclude_entities)
        emit   = masked_reporter(self._collector.emit, send_masked, masker)
        cache  = ResponseCache(cache_ttl_seconds, cache_max_size, cache_scope) if enable_cache else None
        # Prevent auto_instrument from wrapping this client a second time.
        self._inner.messages._savi_instrumented = True
        self.messages = _MessagesProxy(self._inner, emit, tenant_id, team_id, masker, workload_type, cache)
        self.messages._content = resolve_capture(capture_content)
        self.messages._precheck = resolve_precheck(precheck, savi_key, team_id, endpoint)
        self.messages._send_masked = send_masked


class _StreamOpener:
    def _open_stream(self, model, messages, max_tokens, kwargs, is_async):
        """Masking, personal-data flags and fingerprint as create() does them; the request is sent when the stream opens."""
        masked_msgs, pii_flagged, pii_types = _mask(self._masker, messages)
        sent = getattr(self, "_send_masked", False)
        check = ("anthropic", model, pii_types, sent and pii_flagged)
        pii_flagged, pii_types = _merge_pii(pii_flagged, pii_types, _scan_system_for_pii(self._masker, kwargs.get("system")))
        fp = _prompt_fingerprint(masked_msgs, model, max_tokens, kwargs)
        def manager():
            return self._inner.messages.stream(model=model, messages=masked_msgs if sent else messages,
                                               max_tokens=max_tokens, **kwargs)
        wrap = anthropic_stream.wrapper_for(model=model, emit=self._emit, tenant=self._tenant, team=self._team, fp=fp,
                                            pii_flagged=pii_flagged, pii_types=pii_types,
                                            workload_type=self._workload_type, is_async=is_async)
        return manager, wrap, check


class _MessagesProxy(_StreamOpener, AnthropicContentMixin, PassThrough):
    _target_path = ("messages",)

    def __init__(self, inner, emit_fn, tenant_id, team_id, masker, workload_type=None, cache=None):
        self._inner        = inner
        self._emit         = emit_fn
        self._tenant       = tenant_id
        self._team         = team_id
        self._masker       = masker
        self._workload_type = workload_type
        self._cache         = cache

    def create(self, model: str, messages: list, max_tokens: int, **kwargs) -> Message:
        masked_msgs, pii_flagged, pii_types = _mask(self._masker, messages)
        sent = getattr(self, "_send_masked", False)
        guard(getattr(self, "_precheck", None), "anthropic", model, pii_types, sent and pii_flagged)
        pii_flagged, pii_types = _merge_pii(
            pii_flagged, pii_types, _scan_system_for_pii(self._masker, kwargs.get("system"))
        )
        fp = _prompt_fingerprint(masked_msgs, model, max_tokens, kwargs)
        ck = (model, messages, max_tokens, kwargs)  # exact cache key input: the raw request, see savi/cache.py
        cacheable = self._cache is not None and not kwargs.get("stream")

        if cacheable:
            cached = self._cache.get(ck, pii_flagged)
            if cached is not None:
                try:
                    self._emit_with_content(messages, kwargs.get("system"), cached, _build_payload(
                        self._tenant, self._team, cached, 0,
                        fp, pii_flagged, pii_types, self._workload_type,
                        is_cache_hit=True,
                    ))
                except Exception:
                    _log.debug("savi.anthropic: emit failed", exc_info=True)
                return cached

        t0         = time.monotonic()
        response   = self._inner.messages.create(
            model=model, messages=masked_msgs if sent else messages, max_tokens=max_tokens, **kwargs
        )
        if kwargs.get("stream"):
            # One event when the stream ends, fails or is closed (savi/streaming.py).
            return _track_stream(response, False, model, self._emit, self._tenant, self._team, fp,
                                 pii_flagged, pii_types, self._workload_type)
        latency_ms = int((time.monotonic() - t0) * 1000)

        if cacheable:
            self._cache.set(ck, pii_flagged, response)

        try:
            self._emit_with_content(messages, kwargs.get("system"), response, _build_payload(
                self._tenant, self._team, response, latency_ms,
                fp, pii_flagged, pii_types, self._workload_type,
            ))
        except Exception:
            _log.debug("savi.anthropic: emit failed", exc_info=True)
        return response

    def stream(self, *, model: str, messages: list, max_tokens: int, **kwargs):
        """messages.stream(): counted once when the stream ends, fails or is closed."""
        manager, wrap, check = self._open_stream(model, messages, max_tokens, kwargs, is_async=False)
        return anthropic_stream.StreamManager(manager, wrap, before=lambda: guard(getattr(self, "_precheck", None), *check))


def _track_stream(stream, is_async, model, emit, tenant, team, fp, pii_flagged, pii_types, workload_type):
    from savi import streaming
    state = streaming.StreamState("anthropic", model)

    def make(state, *, latency_ms, outcome, exc):
        return streaming.build_payload(state, tenant_id=tenant, team_id=team, latency_ms=latency_ms, fingerprint=fp,
                                       pii_flagged=pii_flagged, pii_types=pii_types, workload_type=workload_type,
                                       outcome=outcome, exc=exc)
    return streaming.track(stream, is_async=is_async, state=state, observe=streaming.observe_anthropic,
                           emit=emit, make_payload=make)


def _mask(masker, messages: list):
    if masker is not None:
        return masker.mask_messages(messages)
    return messages, False, None


def _prompt_fingerprint(masked_msgs, model: str, max_tokens: int, kwargs: dict) -> str:
    # Similarity fingerprint sent with the event to group similar prompts (loop detection, clustering). Not the cache
    # key: the response cache uses an exact hash of the raw request (savi/cache.py).
    return fingerprint((masked_msgs, model, max_tokens, kwargs))


def _scan_system_for_pii(masker, system) -> "dict | None":
    """Count PII entities in Anthropic's separate system prompt (not part of
    `messages`, so mask_messages() never sees it).

    Like message masking, this only affects what SAVI's own telemetry
    receives: `system` is always sent to Anthropic unmodified, since
    redacting a customer's own prompt before the model sees it would break
    the call. Accepts a plain string or a list of content blocks
    ([{"type": "text", "text": "..."}, ...])."""
    if masker is None or not system:
        return None
    counts: dict = {}

    def _accumulate(block_counts: dict) -> None:
        for entity_type, count in block_counts.items():
            counts[entity_type] = counts.get(entity_type, 0) + count

    if isinstance(system, str):
        _, block_counts = masker.mask(system)
        _accumulate(block_counts)
    elif isinstance(system, list):
        for block in system:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                _, block_counts = masker.mask(block["text"])
                _accumulate(block_counts)
    return counts or None


def _merge_pii(pii_flagged: bool, pii_types: "dict | None", extra_types: "dict | None"):
    if not extra_types:
        return pii_flagged, pii_types
    merged = dict(pii_types or {})
    for entity_type, count in extra_types.items():
        merged[entity_type] = merged.get(entity_type, 0) + count
    return True, merged


def _build_payload(tenant_id, team_id, response, latency_ms, fp, pii_flagged, pii_types, workload_type=None, is_cache_hit=False):
    # Anthropic exposes stop_reason directly on the response.
    _raw_stop_reason = getattr(response, "stop_reason", None)
    finish_reason = _raw_stop_reason[:32] if isinstance(_raw_stop_reason, str) else None
    payload = {
        "event_id":        f"evt_{uuid.uuid4().hex[:24]}",
        "tenant_id":       tenant_id,
        "team_id":         team_id,
        "provider":        "anthropic",
        "model":           response.model,
        # A local-cache hit sends the original call's tokens; the backend stores them apart and bills the hit 0.
        # Anthropic's input_tokens leaves out cache reads and writes; savi/usage.py adds them back.
        **_usage_fields(_usage.anthropic(response.usage), response.usage.output_tokens),
        "latency_ms":      latency_ms,
        "finish_reason":   finish_reason,
        "timestamp_utc":   datetime.now(timezone.utc).isoformat(),
        **attribution_fields(),
        "lsh_fingerprint": fp,
        "pii_flagged":     pii_flagged,
        "pii_types":       pii_types,
        "is_cache_hit":    is_cache_hit,
        "schema_version":  "1.0",
    }
    if workload_type is not None:
        payload["workload_type"] = workload_type
    return payload


class SaviAsyncAnthropic(ClientPassThrough):
    """Async-native equivalent of SaviAnthropic, wraps anthropic.AsyncAnthropic
    so it can be awaited from async application code (SaviAnthropic wraps the
    *synchronous* anthropic.Anthropic client and cannot be awaited). Same
    constructor shape and emitted-event contract as SaviAnthropic.

    Usage:
        client = SaviAsyncAnthropic(api_key=..., savi_key=..., tenant_id=...)
        response = await client.messages.create(model=..., messages=..., max_tokens=...)
    """
    _mark = staticmethod(mark_anthropic_instrumented)

    def __init__(self, api_key: str, savi_key: "str | None" = None, tenant_id: "str | None" = None,
                 team_id: str = "default",
                 endpoint: str = _DEFAULT_ENDPOINT,
                 batch_size: int = 100,
                 flush_interval_secs: float = 5.0,
                 mask_pii: "bool | None" = None,
                 pii_entities: "list | None" = None,
                 pii_exclude_entities: "list | None" = None,
                 workload_type: "str | None" = None,
                 timeout: "float | None" = None,
                 max_retries: "int | None" = None,
                 base_url: "str | None" = None,
                 enable_cache: bool = False,
                 cache_scope: str = "user",
                 cache_ttl_seconds: float = 300.0,
                 cache_max_size: int = 1000,
                 local_mode: bool = False,
                 local_pricing: "dict[str, tuple[float, float]] | None" = None,
                 capture_content: "bool | ContentCapture" = False,
                 # True checks SAVI's policies and caps before each call and raises SaviPolicyBlocked on a block.
                 precheck: "bool | PolicyPrecheck | None" = None,
                 # True sends the provider the prompt with personal data masked, so a rule that allows masked data lets it through.
                 send_masked: bool = False,
                 _collector=None):
        if _AsyncAnthropic is None:
            raise ImportError("anthropic>=0.40 with AsyncAnthropic support is required for SaviAsyncAnthropic")
        self._inner     = _AsyncAnthropic(**_client_kwargs(api_key, timeout, max_retries, base_url))
        self._tenant_id = tenant_id
        self._team_id   = team_id
        self._collector = _collector or resolve_emitter(
            savi_key, tenant_id, local_mode, endpoint,
            batch_size, flush_interval_secs, local_pricing,
        )
        masker = _build_masker(mask_pii, pii_entities, pii_exclude_entities)
        emit   = masked_reporter(self._collector.emit, send_masked, masker)
        cache  = ResponseCache(cache_ttl_seconds, cache_max_size, cache_scope) if enable_cache else None
        # Prevent auto_instrument from wrapping this client a second time.
        self._inner.messages._savi_instrumented = True
        self.messages = _AsyncMessagesProxy(self._inner, emit, tenant_id, team_id, masker, workload_type, cache)
        self.messages._content = resolve_capture(capture_content)
        self.messages._precheck = resolve_precheck(precheck, savi_key, team_id, endpoint)
        self.messages._send_masked = send_masked


class _AsyncMessagesProxy(_StreamOpener, AnthropicContentMixin, PassThrough):
    _target_path = ("messages",)

    def __init__(self, inner, emit_fn, tenant_id, team_id, masker, workload_type=None, cache=None):
        self._inner        = inner
        self._emit         = emit_fn
        self._tenant       = tenant_id
        self._team         = team_id
        self._masker       = masker
        self._workload_type = workload_type
        self._cache         = cache

    async def create(self, model: str, messages: list, max_tokens: int, **kwargs) -> Message:
        masked_msgs, pii_flagged, pii_types = _mask(self._masker, messages)
        sent = getattr(self, "_send_masked", False)
        await aguard(getattr(self, "_precheck", None), "anthropic", model, pii_types, sent and pii_flagged)
        pii_flagged, pii_types = _merge_pii(
            pii_flagged, pii_types, _scan_system_for_pii(self._masker, kwargs.get("system"))
        )
        fp = _prompt_fingerprint(masked_msgs, model, max_tokens, kwargs)
        ck = (model, messages, max_tokens, kwargs)  # exact cache key input: the raw request, see savi/cache.py
        cacheable = self._cache is not None and not kwargs.get("stream")

        if cacheable:
            cached = self._cache.get(ck, pii_flagged)
            if cached is not None:
                try:
                    self._emit_with_content(messages, kwargs.get("system"), cached, _build_payload(
                        self._tenant, self._team, cached, 0,
                        fp, pii_flagged, pii_types, self._workload_type,
                        is_cache_hit=True,
                    ))
                except Exception:
                    _log.debug("savi.anthropic: emit failed", exc_info=True)
                return cached

        t0         = time.monotonic()
        response   = await self._inner.messages.create(
            model=model, messages=masked_msgs if sent else messages, max_tokens=max_tokens, **kwargs
        )
        if kwargs.get("stream"):
            # One event when the stream ends, fails or is closed (savi/streaming.py).
            return _track_stream(response, True, model, self._emit, self._tenant, self._team, fp,
                                 pii_flagged, pii_types, self._workload_type)
        latency_ms = int((time.monotonic() - t0) * 1000)

        if cacheable:
            self._cache.set(ck, pii_flagged, response)

        # emit() is synchronous (a plain buffer append), so it's called
        # directly here rather than awaited.
        try:
            self._emit_with_content(messages, kwargs.get("system"), response, _build_payload(
                self._tenant, self._team, response, latency_ms,
                fp, pii_flagged, pii_types, self._workload_type,
            ))
        except Exception:
            _log.debug("savi.anthropic: emit failed", exc_info=True)
        return response

    def stream(self, *, model: str, messages: list, max_tokens: int, **kwargs):
        """messages.stream(), used with `async with`: counted once when the stream ends, fails or is closed."""
        manager, wrap, check = self._open_stream(model, messages, max_tokens, kwargs, is_async=True)
        return anthropic_stream.StreamManager(manager, wrap, abefore=lambda: aguard(getattr(self, "_precheck", None), *check))


def _usage_fields(u, tokens_out) -> dict:
    return {"tokens_in": u.tokens_in, "tokens_out": tokens_out, "tokens_cached": u.tokens_cached,
            "tokens_cache_write": u.tokens_cache_write, "tokens_cache_write_1h": u.tokens_cache_write_1h,
            "total_tokens": u.tokens_in + (tokens_out or 0)}
