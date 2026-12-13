"""SAVI wrapper for Google's newer library, google-genai (`from google import genai`).

    client = SaviGenAI(api_key="...", savi_key="sk_...", tenant_id="ten_acme")
    response = client.models.generate_content(model="gemini-2.5-flash", contents="Hello")

Everything else on the client goes to google-genai unchanged. Counted: models.generate_content and
models.generate_content_stream, and the same two under client.aio.
"""
import logging
import os
import time
import uuid
from datetime import datetime, timezone

from savi import streaming
from savi._passthrough import PassThrough
from savi.content import ContentCapture, VertexContentMixin, resolve_capture
from savi.google_vertex import _build_masker
from savi.pii import fingerprint

_log = logging.getLogger(__name__)

_DEFAULT_ENDPOINT = os.environ.get("SAVI_ENDPOINT", "https://api.datagras.com")


def tokens(meta) -> tuple[int, int, int, int]:
    """(in, out, cached, total). Gemini bills thinking tokens as output, but reports them apart from the answer's
    tokens, so they are added to out. The prompt count already includes cached tokens."""
    get = lambda name: int(getattr(meta, name, 0) or 0)  # noqa: E731
    tokens_in = get("prompt_token_count") + get("tool_use_prompt_token_count")
    tokens_out = get("candidates_token_count") + get("thoughts_token_count")
    total = get("total_token_count") or (tokens_in + tokens_out)
    return tokens_in, tokens_out, get("cached_content_token_count"), total


def _finish_reason(response) -> "str | None":
    try:
        candidates = getattr(response, "candidates", None) or []
        raw = getattr(candidates[0], "finish_reason", None) if candidates else None
        if raw is None:
            return None
        name = getattr(raw, "name", None) or str(raw)
        return None if name == "FINISH_REASON_UNSPECIFIED" else name.lower()[:32]
    except Exception:
        return None


def observe_genai(state: streaming.StreamState, chunk) -> None:
    meta = getattr(chunk, "usage_metadata", None)
    if meta is not None and getattr(meta, "prompt_token_count", None):
        state.tokens_in, state.tokens_out, state.tokens_cached, _ = tokens(meta)
        state.usage_reported = True
    if getattr(chunk, "text", None):
        state.text_chunks += 1
    reason = _finish_reason(chunk)
    if reason:
        state.finish_reason = reason


class SaviGenAI(PassThrough):
    """Drop-in for google.genai.Client. Takes the same arguments (api_key, or vertexai=True with project and
    location, http_options, ...), or an existing client as `client`."""

    def __init__(self, *, client=None, savi_key: "str | None" = None, tenant_id: "str | None" = None,
                 team_id: str = "default", endpoint: str = _DEFAULT_ENDPOINT, batch_size: int = 100,
                 flush_interval_secs: float = 5.0, mask_pii: "bool | None" = None,
                 pii_entities: "list | None" = None, pii_exclude_entities: "list | None" = None,
                 workload_type: "str | None" = None, local_mode: bool = False,
                 local_pricing: "dict[str, tuple[float, float]] | None" = None,
                 capture_content: "bool | ContentCapture" = False, _collector=None, **client_kwargs):
        if client is None:
            from google import genai
            client = genai.Client(**client_kwargs)
        self._inner = client
        from savi.local import resolve_emitter
        collector = _collector or resolve_emitter(savi_key, tenant_id, local_mode, endpoint,
                                                  batch_size, flush_interval_secs, local_pricing)
        self._collector = collector
        common = dict(emit=collector.emit, tenant=tenant_id, team=team_id,
                      masker=_build_masker(mask_pii, pii_entities, pii_exclude_entities),
                      workload_type=workload_type, content=resolve_capture(capture_content))
        self.models = _Models(client, ("models",), is_async=False, **common)
        self.aio = _Aio(client, _Models(client, ("aio", "models"), is_async=True, **common))


class _Aio(PassThrough):
    _target_path = ("aio",)

    def __init__(self, inner, models):
        self._inner = inner
        self.models = models


class _Models(VertexContentMixin, PassThrough):
    def __init__(self, inner, path, *, is_async, emit, tenant, team, masker, workload_type, content):
        self._inner = inner
        self._target_path = path
        self._is_async = is_async
        self._emit = emit
        self._tenant = tenant
        self._team = team
        self._masker = masker
        self._workload_type = workload_type
        self._content = content

    def _target(self):
        target = self._inner
        for part in self._target_path:
            target = getattr(target, part)
        return target

    def _prepare(self, contents, kwargs):
        """Personal-data flags and the fingerprint. The request Google receives is never changed."""
        if self._masker is not None and isinstance(contents, str):
            masked, counts = self._masker.mask(contents)
            return bool(counts), (counts or None), fingerprint((masked, kwargs))
        return False, None, fingerprint((contents, kwargs))

    def _payload(self, model, response, latency_ms, fp, pii_flagged, pii_types):
        from savi.context import attribution_fields
        tokens_in, tokens_out, tokens_cached, total = tokens(getattr(response, "usage_metadata", None))
        payload = {
            "event_id": f"evt_{uuid.uuid4().hex[:24]}", "tenant_id": self._tenant, "team_id": self._team,
            "provider": "google", "model": model,
            "tokens_in": tokens_in, "tokens_out": tokens_out, "tokens_cached": tokens_cached,
            "total_tokens": total, "latency_ms": latency_ms, "finish_reason": _finish_reason(response),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), **attribution_fields(),
            "lsh_fingerprint": fp, "pii_flagged": pii_flagged, "pii_types": pii_types,
            "is_cache_hit": False, "schema_version": "1.0",
        }
        if self._workload_type is not None:
            payload["workload_type"] = self._workload_type
        return payload

    def _report(self, model, contents, response, t0, fp, pii_flagged, pii_types):
        try:
            payload = self._payload(model, response, int((time.monotonic() - t0) * 1000), fp, pii_flagged, pii_types)
            self._emit_with_content(contents, response, payload)
        except Exception:
            _log.debug("savi.google_genai: emit failed", exc_info=True)

    def _track(self, stream, model, fp, pii_flagged, pii_types):
        return streaming.track_stream(stream, provider="google", model=model, emit=self._emit, tenant=self._tenant,
                                      team=self._team, fp=fp, pii_flagged=pii_flagged, pii_types=pii_types,
                                      workload_type=self._workload_type, is_async=self._is_async,
                                      observe=observe_genai)

    def generate_content(self, *, model: str, contents, **kwargs):
        pii_flagged, pii_types, fp = self._prepare(contents, kwargs)
        if self._is_async:
            return self._agenerate(model, contents, kwargs, fp, pii_flagged, pii_types)
        t0 = time.monotonic()
        response = self._target().generate_content(model=model, contents=contents, **kwargs)
        self._report(model, contents, response, t0, fp, pii_flagged, pii_types)
        return response

    async def _agenerate(self, model, contents, kwargs, fp, pii_flagged, pii_types):
        t0 = time.monotonic()
        response = await self._target().generate_content(model=model, contents=contents, **kwargs)
        self._report(model, contents, response, t0, fp, pii_flagged, pii_types)
        return response

    def generate_content_stream(self, *, model: str, contents, **kwargs):
        pii_flagged, pii_types, fp = self._prepare(contents, kwargs)
        if self._is_async:
            return self._astream(model, contents, kwargs, fp, pii_flagged, pii_types)
        stream = self._target().generate_content_stream(model=model, contents=contents, **kwargs)
        return self._track(stream, model, fp, pii_flagged, pii_types)

    async def _astream(self, model, contents, kwargs, fp, pii_flagged, pii_types):
        stream = await self._target().generate_content_stream(model=model, contents=contents, **kwargs)
        return self._track(stream, model, fp, pii_flagged, pii_types)
