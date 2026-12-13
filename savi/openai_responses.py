"""OpenAI's Responses API (client.responses.create): counted like chat completions.

Other calls on client.responses (retrieve, stream, parse, input_items and so on) go straight to OpenAI uncounted.
"""
import logging
import time
import uuid
from datetime import datetime, timezone

from savi import usage as _usage
from savi._passthrough import PassThrough
from savi.content import add_content
from savi.context import attribution_fields
from savi.pii import fingerprint
from savi.precheck import aguard, guard

_log = logging.getLogger(__name__)

_TEXT_PARTS = ("text", "input_text", "output_text")


def mask_input(masker, input, instructions):
    """(masked input, masked instructions, pii_flagged, pii_types). input is a string or a list of items."""
    if masker is None:
        return input, instructions, False, None
    counts: dict = {}

    def text(value):
        new, found = masker.mask(value)
        for k, v in found.items():
            counts[k] = counts.get(k, 0) + v
        return new

    def item(it):
        if not isinstance(it, dict):
            return it
        content = it.get("content")
        if isinstance(content, str):
            return {**it, "content": text(content)}
        if isinstance(content, list):
            return {**it, "content": [
                {**p, "text": text(p["text"])}
                if isinstance(p, dict) and p.get("type") in _TEXT_PARTS and isinstance(p.get("text"), str) else p
                for p in content
            ]}
        return it

    if isinstance(input, str):
        masked_input = text(input)
    elif isinstance(input, list):
        masked_input = [item(it) for it in input]
    else:
        masked_input = input
    masked_instructions = text(instructions) if isinstance(instructions, str) else instructions
    return masked_input, masked_instructions, bool(counts), (counts or None)


def as_messages(input) -> list:
    """The input as chat-style messages, for content capture."""
    if isinstance(input, str):
        return [{"role": "user", "content": input}]
    if isinstance(input, list):
        return [it for it in input if isinstance(it, dict) and "role" in it]
    return []


def response_text(response) -> str:
    try:
        text = response.output_text
        return text if isinstance(text, str) else ""
    except Exception:
        return ""


def finish_reason(response) -> "str | None":
    """Named as chat completions name it, so SAVI's truncation check ("length") works the same."""
    try:
        status = getattr(response, "status", None)
        if status == "completed":
            return "stop"
        if status == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
            reason = "length" if reason == "max_output_tokens" else reason
            return reason[:32] if isinstance(reason, str) else "incomplete"
        return status[:32] if isinstance(status, str) else None
    except Exception:
        return None


def build_payload(provider, tenant_id, team_id, response, latency_ms, fp, pii_flagged, pii_types, workload_type):
    u = _usage.openai_responses(response.usage)
    tokens_out = _usage._n(_usage._get(response.usage, "output_tokens"))
    payload = {
        "event_id":        f"evt_{uuid.uuid4().hex[:24]}",
        "tenant_id":       tenant_id,
        "team_id":         team_id,
        "provider":        provider,
        "model":           response.model,
        "tokens_in":       u.tokens_in,
        "tokens_out":      tokens_out,
        "tokens_cached":   u.tokens_cached,
        "total_tokens":    u.tokens_in + tokens_out,
        "latency_ms":      latency_ms,
        "finish_reason":   finish_reason(response),
        "timestamp_utc":   datetime.now(timezone.utc).isoformat(),
        **attribution_fields(),
        "lsh_fingerprint": fp,
        "pii_flagged":     pii_flagged,
        "pii_types":       pii_types,
        "is_cache_hit":    False,
        "schema_version":  "1.0",
    }
    if workload_type is not None:
        payload["workload_type"] = workload_type
    return payload


def build_error_payload(provider, tenant_id, team_id, model, latency_ms, fp, pii_flagged, pii_types, workload_type, exc):
    status = getattr(exc, "status_code", None)
    payload = {
        "event_id":        f"evt_{uuid.uuid4().hex[:24]}",
        "tenant_id":       tenant_id,
        "team_id":         team_id,
        "provider":        provider,
        "model":           model,
        "tokens_in":       0,
        "tokens_out":      0,
        "tokens_cached":   0,
        "latency_ms":      latency_ms,
        "timestamp_utc":   datetime.now(timezone.utc).isoformat(),
        **attribution_fields(),
        "lsh_fingerprint": fp,
        "pii_flagged":     pii_flagged,
        "pii_types":       pii_types,
        "is_cache_hit":    False,
        "is_error":        True,
        "error_code":      (str(status) if status is not None else type(exc).__name__)[:64],
        "error_message":   str(exc)[:512],
        "schema_version":  "1.0",
    }
    if workload_type is not None:
        payload["workload_type"] = workload_type
    return payload


def observe(state, event) -> None:
    """Stream reader: the final response event carries the model, the token counts and the status."""
    kind = getattr(event, "type", None)
    if kind == "response.output_text.delta":
        state.text_chunks += 1
    elif kind in ("response.completed", "response.incomplete", "response.failed"):
        response = getattr(event, "response", None)
        if getattr(response, "model", None):
            state.model = response.model
        usage = getattr(response, "usage", None)
        if usage is not None:
            u = _usage.openai_responses(usage)
            state.tokens_in, state.tokens_cached = u.tokens_in, u.tokens_cached
            state.tokens_out = _usage._n(_usage._get(usage, "output_tokens"))
            state.usage_reported = True
        state.finish_reason = finish_reason(response)


class _Prepared:
    __slots__ = ("model", "input", "instructions", "call_kwargs", "fp", "pii_flagged", "pii_types")


class _ResponsesBase(PassThrough):
    _target_path = ("responses",)
    _content = None

    def __init__(self, inner, emit_fn, tenant_id, team_id, masker, workload_type=None, provider="openai"):
        self._inner         = inner
        self._emit          = emit_fn
        self._tenant        = tenant_id
        self._team          = team_id
        self._masker        = masker
        self._workload_type = workload_type
        self._provider      = provider

    def _prepare(self, kwargs) -> _Prepared:
        p = _Prepared()
        p.model, p.input, p.instructions = kwargs.get("model"), kwargs.get("input"), kwargs.get("instructions")
        masked_input, masked_instructions, p.pii_flagged, p.pii_types = mask_input(self._masker, p.input, p.instructions)
        rest = {k: v for k, v in kwargs.items() if k not in ("input", "instructions")}
        p.fp = fingerprint((masked_input, masked_instructions, rest))
        p.call_kwargs = dict(kwargs)
        if getattr(self, "_send_masked", False):
            if "input" in kwargs:
                p.call_kwargs["input"] = masked_input
            if "instructions" in kwargs:
                p.call_kwargs["instructions"] = masked_instructions
        return p

    def _failed(self, p: _Prepared, t0, exc) -> None:
        try:
            self._emit(build_error_payload(self._provider, self._tenant, self._team, p.model,
                                           int((time.monotonic() - t0) * 1000), p.fp, p.pii_flagged, p.pii_types,
                                           self._workload_type, exc))
        except Exception:
            _log.debug("savi.openai_responses: emit failed", exc_info=True)

    def _done(self, p: _Prepared, t0, response, is_async):
        if p.call_kwargs.get("stream"):
            from savi import streaming
            return streaming.track_stream(response, provider=self._provider, model=p.model, emit=self._emit,
                                          tenant=self._tenant, team=self._team, fp=p.fp, pii_flagged=p.pii_flagged,
                                          pii_types=p.pii_types, workload_type=self._workload_type,
                                          is_async=is_async, observe=observe)
        try:
            payload = build_payload(self._provider, self._tenant, self._team, response,
                                    int((time.monotonic() - t0) * 1000), p.fp, p.pii_flagged, p.pii_types,
                                    self._workload_type)
            self._emit(add_content(payload, self._content, self._masker, messages=as_messages(p.input),
                                   system=p.instructions, response_text=response_text(response)))
        except Exception:
            _log.debug("savi.openai_responses: emit failed", exc_info=True)
        return response


class ResponsesProxy(_ResponsesBase):
    def create(self, **kwargs):
        p = self._prepare(kwargs)
        guard(getattr(self, "_precheck", None), self._provider, p.model, p.pii_types,
              getattr(self, "_send_masked", False) and p.pii_flagged)
        t0 = time.monotonic()
        try:
            response = self._inner.responses.create(**p.call_kwargs)
        except Exception as exc:
            self._failed(p, t0, exc)
            raise
        return self._done(p, t0, response, False)


class AsyncResponsesProxy(_ResponsesBase):
    async def create(self, **kwargs):
        p = self._prepare(kwargs)
        await aguard(getattr(self, "_precheck", None), self._provider, p.model, p.pii_types,
                     getattr(self, "_send_masked", False) and p.pii_flagged)
        t0 = time.monotonic()
        try:
            response = await self._inner.responses.create(**p.call_kwargs)
        except Exception as exc:
            self._failed(p, t0, exc)
            raise
        return self._done(p, t0, response, True)
