import logging
from unittest.mock import MagicMock, patch

import pytest

from savi.local import LocalEventEmitter, resolve_emitter
from savi.otel_export import (
    DualEmitter,
    OtlpEventTranslator,
    _parse_headers,
    build_otlp_exporter,
    maybe_wrap_with_otlp_export,
)

otel_sdk = pytest.importorskip("opentelemetry.sdk.trace", reason="requires the 'otel' extra")


# ---------------------------------------------------------------------------
# maybe_wrap_with_otlp_export() - off by default, the whole feature hinges on this
# ---------------------------------------------------------------------------

def test_off_by_default_returns_base_emitter_unchanged(monkeypatch):
    monkeypatch.delenv("SAVI_OTLP_EXPORT_ENDPOINT", raising=False)
    base = LocalEventEmitter()
    assert maybe_wrap_with_otlp_export(base) is base


def test_wraps_in_dual_emitter_when_endpoint_set(monkeypatch):
    monkeypatch.setenv("SAVI_OTLP_EXPORT_ENDPOINT", "http://localhost:4318/v1/traces")
    base = LocalEventEmitter()
    wrapped = maybe_wrap_with_otlp_export(base)
    assert isinstance(wrapped, DualEmitter)


def test_falls_back_to_base_emitter_if_otel_extra_missing(monkeypatch):
    monkeypatch.setenv("SAVI_OTLP_EXPORT_ENDPOINT", "http://localhost:4318/v1/traces")
    with patch("savi.otel_export.build_otlp_exporter", return_value=None):
        base = LocalEventEmitter()
        assert maybe_wrap_with_otlp_export(base) is base


def test_resolve_emitter_applies_otlp_wrapping_in_local_mode(monkeypatch):
    monkeypatch.setenv("SAVI_OTLP_EXPORT_ENDPOINT", "http://localhost:4318/v1/traces")
    emitter = resolve_emitter(None, None, True, "https://api.savi.io", 100, 5.0)
    assert isinstance(emitter, DualEmitter)
    assert isinstance(emitter._base, LocalEventEmitter)


def test_resolve_emitter_applies_otlp_wrapping_with_real_credentials(monkeypatch):
    monkeypatch.setenv("SAVI_OTLP_EXPORT_ENDPOINT", "http://localhost:4318/v1/traces")
    from savi.collector import AsyncEventEmitter
    emitter = resolve_emitter("sk_real", "ten_real", False, "https://api.savi.io", 100, 5.0)
    assert isinstance(emitter, DualEmitter)
    assert isinstance(emitter._base, AsyncEventEmitter)


# ---------------------------------------------------------------------------
# _parse_headers()
# ---------------------------------------------------------------------------

def test_parse_headers_empty_string_returns_empty_dict():
    assert _parse_headers(None) == {}
    assert _parse_headers("") == {}


def test_parse_headers_parses_key_value_pairs():
    assert _parse_headers("Authorization=Bearer abc,X-Tenant=acme") == {
        "Authorization": "Bearer abc", "X-Tenant": "acme",
    }


def test_parse_headers_skips_malformed_pairs():
    assert _parse_headers("valid=1,malformed,also=2") == {"valid": "1", "also": "2"}


# ---------------------------------------------------------------------------
# DualEmitter - the base emitter must always run, OTLP export must never
# be able to block or break it
# ---------------------------------------------------------------------------

def test_dual_emitter_always_calls_base_emit():
    base = MagicMock()
    translator = MagicMock()
    DualEmitter(base, translator).emit({"model": "gpt-4o"})
    base.emit.assert_called_once_with({"model": "gpt-4o"})


def test_dual_emitter_calls_translator_export():
    base = MagicMock()
    translator = MagicMock()
    event = {"model": "gpt-4o"}
    DualEmitter(base, translator).emit(event)
    translator.export.assert_called_once_with(event)


def test_dual_emitter_swallows_translator_exception(caplog):
    base = MagicMock()
    translator = MagicMock()
    translator.export.side_effect = RuntimeError("collector unreachable")
    with caplog.at_level(logging.DEBUG, logger="savi.otel_export"):
        DualEmitter(base, translator).emit({"model": "gpt-4o"})  # must not raise
    base.emit.assert_called_once()


def test_dual_emitter_forwards_flush_to_base():
    base = MagicMock()
    DualEmitter(base, MagicMock()).flush(timeout=1.0)
    base.flush.assert_called_once_with(timeout=1.0)


def test_dual_emitter_flush_noop_if_base_has_none():
    base = object()  # no flush() attribute at all (e.g. a bare stub)
    DualEmitter(base, MagicMock()).flush()  # must not raise


# ---------------------------------------------------------------------------
# OtlpEventTranslator - attribute mapping onto GenAI semconv names
# ---------------------------------------------------------------------------

@pytest.fixture
def recording_tracer():
    """A real OTel tracer wired to an in-memory span exporter, so spans can
    be inspected directly instead of mocking the OTel API surface."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


def test_translator_maps_chat_completion_fields(recording_tracer):
    tracer, exporter = recording_tracer
    event = {
        "provider": "openai", "model": "gpt-4o", "tokens_in": 100, "tokens_out": 50,
        "finish_reason": "stop", "latency_ms": 250, "workflow_id": "wf_1",
        "agent_id": "agent_1", "agent_run_id": "run_1", "parent_span_id": "span_1",
        "tenant_id": "ten_1", "team_id": "default", "pii_flagged": False,
        "is_cache_hit": False,
    }
    OtlpEventTranslator(tracer).export(event)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "chat gpt-4o"
    attrs = span.attributes
    assert attrs["gen_ai.system"] == "openai"
    assert attrs["gen_ai.provider.name"] == "openai"
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.request.model"] == "gpt-4o"
    assert attrs["gen_ai.usage.input_tokens"] == 100
    assert attrs["gen_ai.usage.output_tokens"] == 50
    assert attrs["gen_ai.response.finish_reasons"] == "stop"
    assert attrs["savi.workflow_id"] == "wf_1"
    assert attrs["savi.agent_run_id"] == "run_1"


def test_translator_infers_embeddings_operation_when_no_finish_reason(recording_tracer):
    tracer, exporter = recording_tracer
    OtlpEventTranslator(tracer).export({"provider": "openai", "model": "text-embedding-3-small", "tokens_in": 10})

    span = exporter.get_finished_spans()[0]
    assert span.name == "embeddings text-embedding-3-small"
    assert span.attributes["gen_ai.operation.name"] == "embeddings"


def test_translator_summarizes_pii_types_dict_to_entity_names(recording_tracer):
    tracer, exporter = recording_tracer
    OtlpEventTranslator(tracer).export({
        "provider": "openai", "model": "gpt-4o", "finish_reason": "stop",
        "pii_types": {"EMAIL": 2, "PERSON": 1},
    })

    span = exporter.get_finished_spans()[0]
    assert span.attributes["savi.pii_types"] == "EMAIL,PERSON"


def test_translator_sets_error_status_on_error_events(recording_tracer):
    from opentelemetry.trace import StatusCode
    tracer, exporter = recording_tracer
    OtlpEventTranslator(tracer).export({
        "provider": "openai", "model": "gpt-4o", "finish_reason": None,
        "is_error": True, "error_code": "429", "error_message": "rate limited",
    })

    span = exporter.get_finished_spans()[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "429"


def test_translator_never_receives_raw_prompt_content(recording_tracer):
    """The event dict handed to the translator is the same one already sent
    to SAVI's own ingest endpoint - it must never contain raw prompt/
    completion text, only a fingerprint, matching every provider wrapper's
    existing payload shape."""
    tracer, exporter = recording_tracer
    event = {
        "provider": "openai", "model": "gpt-4o", "finish_reason": "stop",
        "lsh_fingerprint": "abc123",
    }
    OtlpEventTranslator(tracer).export(event)

    span = exporter.get_finished_spans()[0]
    assert not any(k.startswith("gen_ai.prompt") or k.startswith("gen_ai.completion") for k in span.attributes)


# ---------------------------------------------------------------------------
# build_otlp_exporter() - must degrade gracefully, never raise
# ---------------------------------------------------------------------------

def test_build_otlp_exporter_returns_translator_for_valid_endpoint():
    translator = build_otlp_exporter("http://localhost:4318/v1/traces")
    assert isinstance(translator, OtlpEventTranslator)


def test_build_otlp_exporter_returns_none_when_otel_not_installed():
    with patch.dict("sys.modules", {"opentelemetry.sdk.resources": None}):
        assert build_otlp_exporter("http://localhost:4318/v1/traces") is None


# ---------------------------------------------------------------------------
# Real OTLP round trip - spans really cross HTTP to a listening endpoint
# ---------------------------------------------------------------------------

@pytest.fixture
def otlp_endpoint():
    """A throwaway HTTP server that records every OTLP/HTTP export it gets."""
    import gzip
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    received = {"requests": [], "headers": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            request = ExportTraceServiceRequest()
            request.ParseFromString(body)
            received["requests"].append(request)
            # Header names are case-insensitive; newer exporters send them lowercased.
            received["headers"].append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/traces", received
    finally:
        server.shutdown()
        server.server_close()


def _received_span_names(received) -> list[str]:
    return [
        span.name
        for request in received["requests"]
        for resource_spans in request.resource_spans
        for scope_spans in resource_spans.scope_spans
        for span in scope_spans.spans
    ]


def test_round_trip_delivers_genai_span_over_http(otlp_endpoint):
    endpoint, received = otlp_endpoint
    translator = build_otlp_exporter(endpoint, service_name="round-trip-test")
    assert translator is not None

    translator.export({
        "provider": "openai", "model": "gpt-4o", "tokens_in": 12, "tokens_out": 7,
        "finish_reason": "stop", "agent_run_id": "run_rt",
    })
    translator.flush()

    assert _received_span_names(received) == ["chat gpt-4o"]
    span = received["requests"][0].resource_spans[0].scope_spans[0].spans[0]
    attrs = {a.key: a.value for a in span.attributes}
    assert attrs["gen_ai.request.model"].string_value == "gpt-4o"
    assert attrs["gen_ai.usage.input_tokens"].int_value == 12
    assert attrs["savi.agent_run_id"].string_value == "run_rt"


def test_round_trip_sends_configured_headers_and_service_name(otlp_endpoint):
    endpoint, received = otlp_endpoint
    translator = build_otlp_exporter(
        endpoint, service_name="round-trip-test", headers={"X-Tenant": "acme"},
    )
    translator.export({"provider": "openai", "model": "gpt-4o", "finish_reason": "stop"})
    translator.flush()

    assert received["headers"][0]["x-tenant"] == "acme"
    resource = received["requests"][0].resource_spans[0].resource
    service = {a.key: a.value.string_value for a in resource.attributes}
    assert service["service.name"] == "round-trip-test"


def test_round_trip_carries_a_standard_execute_tool_span_name(otlp_endpoint):
    """The SDK's own exporter never emits execute_tool spans, but any span the
    same pipeline carries keeps its name intact on the wire. This payload is
    the shape the backend collector's filter must let through (see the
    collector-config tests in the backend suite)."""
    endpoint, received = otlp_endpoint
    translator = build_otlp_exporter(endpoint, service_name="round-trip-test")

    with translator._tracer.start_as_current_span("execute_tool lookup-customer") as span:
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gen_ai.tool.name", "lookup-customer")
    translator.flush()

    assert _received_span_names(received) == ["execute_tool lookup-customer"]


def test_dual_emitter_flush_also_flushes_the_otlp_side(otlp_endpoint):
    endpoint, received = otlp_endpoint
    translator = build_otlp_exporter(endpoint, service_name="round-trip-test")
    base = MagicMock()
    emitter = DualEmitter(base, translator)

    emitter.emit({"provider": "openai", "model": "gpt-4o", "finish_reason": "stop"})
    emitter.flush()

    base.flush.assert_called_once()
    assert _received_span_names(received) == ["chat gpt-4o"]
