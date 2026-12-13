"""
savi/otel_export.py

Optional, additive OTLP export: alongside SAVI's own custom-schema
ingestion, also emit each event as a standard OpenTelemetry GenAI-semconv
span to a customer-configured OTLP endpoint (their own Datadog/Honeycomb/
Grafana Tempo/Jaeger/etc). Off by default, enabled only by setting
SAVI_OTLP_EXPORT_ENDPOINT - this does not change or replace SAVI's own
event schema, /v1/events/ingest, or anything in the 7 provider wrappers.

The translated span is built from the same already-PII-masked event dict
every wrapper already sends to SAVI, so this never exposes raw prompt/
completion content that wasn't already leaving the process for SAVI itself.

A misconfigured or unreachable customer OTLP collector must never affect
SAVI's own pipeline - every failure here is caught and logged, not raised.
"""
import logging
import os

_log = logging.getLogger(__name__)

OTLP_ENDPOINT_ENV     = "SAVI_OTLP_EXPORT_ENDPOINT"
OTLP_SERVICE_NAME_ENV = "SAVI_OTLP_SERVICE_NAME"
OTLP_HEADERS_ENV      = "SAVI_OTLP_EXPORT_HEADERS"


def _parse_headers(raw: "str | None") -> dict:
    """"key1=val1,key2=val2" -> dict, e.g. an auth header for the customer's
    own collector. Malformed pairs (no "=") are skipped, not fatal."""
    if not raw:
        return {}
    headers = {}
    for pair in raw.split(","):
        if "=" in pair:
            key, value = pair.split("=", 1)
            headers[key.strip()] = value.strip()
    return headers


def _set_if_present(span, event: dict, key: str, attr_name: str) -> None:
    value = event.get(key)
    if value is None:
        return
    # OTel span attributes must be a primitive or a homogeneous sequence -
    # pii_types is a dict (entity -> count), so it's summarized to its keys
    # rather than passed through raw.
    if isinstance(value, dict):
        span.set_attribute(attr_name, ",".join(sorted(value.keys())))
    else:
        span.set_attribute(attr_name, value)


class OtlpEventTranslator:
    """Builds one OTel span per SAVI event using GenAI semantic-convention
    attribute names, so it's readable by any standard OTel backend, not
    just SAVI's own. Sets both `gen_ai.system` and `gen_ai.provider.name`,
    since semconv v1.36 renamed the former to the latter and a customer's
    own backend may still be on either."""

    def __init__(self, tracer, provider=None):
        self._tracer   = tracer
        self._provider = provider

    def flush(self, timeout_millis: int = 5000) -> None:
        """Push any buffered spans out now instead of waiting for the batch
        interval. No-op when built without a provider (e.g. in tests)."""
        if self._provider is not None:
            self._provider.force_flush(timeout_millis)

    def export(self, event: dict) -> None:
        from opentelemetry.trace import SpanKind, Status, StatusCode

        operation = "chat" if "finish_reason" in event else "embeddings"
        model = event.get("model") or "unknown"

        with self._tracer.start_as_current_span(f"{operation} {model}", kind=SpanKind.CLIENT) as span:
            provider = event.get("provider")
            if provider:
                span.set_attribute("gen_ai.system", provider)
                span.set_attribute("gen_ai.provider.name", provider)
            span.set_attribute("gen_ai.operation.name", operation)
            span.set_attribute("gen_ai.request.model", model)

            _set_if_present(span, event, "tokens_in",      "gen_ai.usage.input_tokens")
            _set_if_present(span, event, "tokens_out",      "gen_ai.usage.output_tokens")
            _set_if_present(span, event, "tokens_cached",      "gen_ai.usage.cache_read.input_tokens")
            _set_if_present(span, event, "tokens_cache_write", "gen_ai.usage.cache_creation.input_tokens")
            _set_if_present(span, event, "finish_reason",   "gen_ai.response.finish_reasons")
            # Not part of GenAI semconv - SAVI-specific correlation/governance
            # fields, namespaced so they never collide with a standard key.
            _set_if_present(span, event, "latency_ms",      "savi.latency_ms")
            _set_if_present(span, event, "workflow_id",     "savi.workflow_id")
            _set_if_present(span, event, "agent_id",        "savi.agent_id")
            _set_if_present(span, event, "agent_run_id",    "savi.agent_run_id")
            _set_if_present(span, event, "parent_span_id",  "savi.parent_span_id")
            _set_if_present(span, event, "tenant_id",       "savi.tenant_id")
            _set_if_present(span, event, "team_id",         "savi.team_id")
            _set_if_present(span, event, "pii_flagged",     "savi.pii_flagged")
            _set_if_present(span, event, "pii_types",       "savi.pii_types")
            _set_if_present(span, event, "is_cache_hit",    "savi.is_cache_hit")

            if event.get("is_error"):
                span.set_status(Status(StatusCode.ERROR, event.get("error_message")))
                _set_if_present(span, event, "error_code", "error.type")


def build_otlp_exporter(endpoint: str, service_name: "str | None" = None, headers: "dict | None" = None):
    """Best-effort construction of an OTLP span exporter + tracer. Returns
    None (never raises) if the `otel` extra isn't installed or setup fails -
    falling back to "no OTLP export" is always safe, since nothing in
    SAVI's own pipeline depends on this succeeding."""
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:
        _log.warning(
            "savi-sdk: %s is set but the 'otel' extra isn't installed - OTLP "
            "export is disabled. Install with: pip install 'savi-sdk[otel]'",
            OTLP_ENDPOINT_ENV,
        )
        return None

    try:
        resource = Resource.create({"service.name": service_name or "savi-instrumented-app"})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, headers=headers or None)))
        return OtlpEventTranslator(provider.get_tracer("savi-sdk"), provider)
    except Exception:
        _log.warning("savi-sdk: failed to configure OTLP export for endpoint %s", endpoint, exc_info=True)
        return None


class DualEmitter:
    """Wraps a real SAVI emitter (AsyncEventEmitter or LocalEventEmitter) so
    every event is ALSO exported as an OTel span, without changing anything
    about the primary pipeline. SAVI's own emitter always runs first and is
    never affected by anything below - a misconfigured or unreachable
    customer OTLP collector must never delay or drop SAVI's own telemetry.
    """

    def __init__(self, base_emitter, translator: OtlpEventTranslator):
        self._base       = base_emitter
        self._translator = translator

    def emit(self, event: dict) -> None:
        self._base.emit(event)
        try:
            self._translator.export(event)
        except Exception:
            _log.debug("savi-sdk: OTLP export failed for one event", exc_info=True)

    def flush(self, *args, **kwargs):
        flush_fn = getattr(self._base, "flush", None)
        result = flush_fn(*args, **kwargs) if flush_fn is not None else None
        try:
            self._translator.flush()
        except Exception:
            _log.debug("savi-sdk: OTLP flush failed", exc_info=True)
        return result


def maybe_wrap_with_otlp_export(base_emitter):
    """Called once from resolve_emitter() for every provider wrapper.
    Returns base_emitter unchanged unless SAVI_OTLP_EXPORT_ENDPOINT is set -
    this feature is off by default and touches nothing until a customer
    opts in. Applies the same whether the base emitter is local or a real
    SAVI account - it's an independent output channel the customer pointed
    at their own infrastructure, not tied to local_mode."""
    endpoint = os.environ.get(OTLP_ENDPOINT_ENV)
    if not endpoint:
        return base_emitter
    translator = build_otlp_exporter(
        endpoint,
        service_name=os.environ.get(OTLP_SERVICE_NAME_ENV),
        headers=_parse_headers(os.environ.get(OTLP_HEADERS_ENV)),
    )
    if translator is None:
        return base_emitter
    return DualEmitter(base_emitter, translator)
