"""Local costs for calls that used the provider's prompt cache. Prices here are round test numbers, not real ones."""
import json

import pytest

from savi import local, local_report, log_import
from savi.local import LocalEventEmitter, _clean_rates, load_pricing_file

M = 1_000_000
FULL = {"input": 10, "output": 100, "cached_input": 1, "cache_write": 20, "cache_write_1h": 40}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("SAVI_LOCAL_PRICING", raising=False)
    local_report.stop()
    local.set_default_pricing(None)
    yield
    local_report.stop()
    local.set_default_pricing(None)


def _priced(price, **tokens):
    event = {"model": "m", "tokens_in": 0, "tokens_out": 0, **tokens}
    local.apply_pricing(event, _clean_rates({"m": price}, "test"))
    return event


def test_each_kind_of_token_is_charged_at_its_own_price():
    # 4M in: 1M plain (10) + 1M read (1) + 1M 5-minute write (20) + 1M 1-hour write (40); 1M out (100)
    e = _priced(FULL, tokens_in=4 * M, tokens_out=M, tokens_cached=M, tokens_cache_write=2 * M, tokens_cache_write_1h=M)
    assert e["cost_usd"] == pytest.approx(171)
    assert "cost_cache_unpriced" not in e


def test_two_numbers_still_cost_what_they_did_and_say_the_cache_was_not_priced():
    e = _priced([10, 100], tokens_in=4 * M, tokens_out=M, tokens_cached=M, tokens_cache_write=2 * M)
    assert e["cost_usd"] == pytest.approx(140)
    assert e["cost_cache_unpriced"] is True
    assert e["cost_rates"] == [10, 100]


def test_a_call_that_used_no_cache_is_not_marked():
    assert "cost_cache_unpriced" not in _priced([10, 100], tokens_in=M, tokens_cached=0, tokens_cache_write=0)


@pytest.mark.parametrize("missing, tokens", [
    ("cached_input", {"tokens_cached": M}),
    ("cache_write", {"tokens_cache_write": M}),
    ("cache_write_1h", {"tokens_cache_write": M, "tokens_cache_write_1h": M}),
])
def test_a_missing_cache_price_falls_back_to_input_and_is_marked(missing, tokens):
    price = {k: v for k, v in FULL.items() if k != missing}
    e = _priced(price, tokens_in=M, **tokens)
    assert e["cost_usd"] == pytest.approx(10) and e["cost_cache_unpriced"] is True


def test_cache_counts_never_exceed_the_input_they_are_part_of():
    e = _priced(FULL, tokens_in=M, tokens_cached=5 * M, tokens_cache_write=5 * M, tokens_cache_write_1h=9 * M)
    assert e["cost_usd"] == pytest.approx(1)


def test_a_free_cached_price_is_zero_not_missing():
    e = _priced({**FULL, "cached_input": 0}, tokens_in=M, tokens_cached=M)
    assert e["cost_usd"] == 0 and "cost_cache_unpriced" not in e


def test_an_answer_from_savis_own_cache_costs_nothing_and_is_not_marked():
    e = _priced([10, 100], tokens_in=M, tokens_cached=M, is_cache_hit=True)
    assert e["cost_usd"] == 0 and e["cost_saved_usd"] == pytest.approx(10) and "cost_cache_unpriced" not in e


def test_named_prices_work_passed_to_a_client_and_from_a_file(tmp_path):
    seen = []
    keep = seen.append
    local.add_listener(keep)
    try:
        LocalEventEmitter(local_pricing={"m": FULL}).emit({"model": "m", "tokens_in": M, "tokens_out": 0, "tokens_cached": M})
        f = tmp_path / "p.json"
        f.write_text(json.dumps({"m": FULL}), encoding="utf-8")
        local.set_default_pricing(str(f))
        LocalEventEmitter().emit({"model": "m", "tokens_in": M, "tokens_out": 0, "tokens_cached": M})
    finally:
        local.remove_listener(keep)
    assert [e["cost_usd"] for e in seen] == [pytest.approx(1), pytest.approx(1)]


@pytest.mark.parametrize("price, message", [
    ({"input": 1}, 'both "input" and "output"'),
    ({"input": 1, "output": 2, "cache_input": 3}, '"cache_input", which is not one of'),
    ({"input": 1, "output": 2, "cached_input": "x"}, "must be a number"),
    ({"input": 1, "output": 2, "cached_input": None}, "must be a number"),
    ({"input": 1, "output": 2, "cached_input": float("nan")}, "must be a number"),
    ({"input": 1, "output": 2, "cached_input": -1}, "cannot be negative"),
])
def test_a_wrong_named_price_says_what_is_wrong(tmp_path, price, message):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"m": price}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_pricing_file(str(f))


# --- the report ------------------------------------------------------------------------------------------------------

def _report(price, **tokens):
    e = _priced(price, tokens_in=M, **tokens)
    return local_report.build_html([e]), e


def test_the_report_says_when_cached_tokens_had_no_price(capsys):
    html, e = _report([10, 100], tokens_cached=M)
    assert "1 call used the provider&#x27;s prompt cache with no cache price given" in html
    local_report.print_summary([e])
    assert "no cache price given" in capsys.readouterr().out
    assert "Cached input" not in html


def test_the_report_shows_the_cache_prices_it_used():
    html, _ = _report({"input": 10, "output": 100, "cached_input": 1}, tokens_cached=M)
    assert "no cache price given" not in html
    assert "Cached input per 1M tokens (USD)" in html and "$1.00" in html
    assert "Cache write per 1M" not in html


# --- imported logs ---------------------------------------------------------------------------------------------------

def _read(tmp_path, record):
    f = tmp_path / "log.jsonl"
    f.write_text(json.dumps(record) + "\n", encoding="utf-8")
    (call,), _ = log_import.read_logs([str(f)])
    return call


def _cache(call):
    return call["tokens_cached"], call["tokens_cache_write"], call["tokens_cache_write_1h"]


def test_a_saved_anthropic_response_keeps_its_cache_writes(tmp_path):
    call = _read(tmp_path, {"id": "x", "type": "message", "model": "m", "usage": {
        "input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 300, "cache_creation_input_tokens": 50,
        "cache_creation": {"ephemeral_5m_input_tokens": 20, "ephemeral_1h_input_tokens": 30}}})
    assert call["tokens_in"] == 450 and _cache(call) == (300, 50, 30)


def test_a_savi_event_keeps_its_cache_writes(tmp_path):
    call = _read(tmp_path, {"event_id": "evt_1", "schema_version": "1.0", "provider": "anthropic", "model": "m",
                            "tokens_in": 450, "tokens_out": 20, "latency_ms": 5, "timestamp_utc": "2026-12-01T09:00:00+00:00",
                            "tokens_cached": 300, "tokens_cache_write": 50, "tokens_cache_write_1h": 30})
    assert _cache(call) == (300, 50, 30)


def test_a_litellm_log_keeps_its_cache_writes(tmp_path):
    # LiteLLM's prompt_tokens already includes the cache tokens (1.113.1, llms/anthropic/chat/transformation.py).
    call = _read(tmp_path, {"id": "c", "call_type": "acompletion", "status": "success", "custom_llm_provider": "anthropic",
                            "model": "m", "prompt_tokens": 450, "completion_tokens": 20, "total_tokens": 470,
                            "startTime": 1765350000.0, "endTime": 1765350001.0, "response_cost": 0.1, "metadata": {"usage_object": {
                                "prompt_tokens": 450, "prompt_tokens_details": {"cached_tokens": 300},
                                "cache_creation_input_tokens": 50}}})
    assert call["tokens_in"] == 450 and _cache(call)[:2] == (300, 50)


def test_savis_own_otel_export_carries_cache_tokens():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import savi.otel_export as otel
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    otel.OtlpEventTranslator(provider.get_tracer("t")).export({"model": "m", "provider": "anthropic", "tokens_in": 450, "tokens_out": 20,
                                               "tokens_cached": 300, "tokens_cache_write": 50, "finish_reason": "end_turn"})
    attrs = spans.get_finished_spans()[0].attributes
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 300
    assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 50
    call = log_import._from_span({}, dict(attrs))
    assert _cache(call)[:2] == (300, 50)
