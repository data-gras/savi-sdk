"""Reading existing logs into the local report: LiteLLM, OpenTelemetry (OTLP/JSON), SAVI events and saved API responses.

The records below follow each tool's own shape: LiteLLM's StandardLoggingPayload (litellm/types/utils.py, 1.113.1),
the OTLP/JSON example in opentelemetry-proto v1.12.0 (examples/trace.json) with GenAI attribute names, and the
OpenAI and Anthropic response bodies. CANARY sits in every field that can hold text from a prompt or answer.
"""
import gzip
import json

import pytest

from savi import local, local_report, log_import

CANARY = "CANARY-7f3a-private-text"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("SAVI_LOCAL_PRICING", raising=False)
    local_report.stop()
    local.set_default_pricing(None)
    yield
    local_report.stop()
    local.set_default_pricing(None)


def litellm(**kw):
    base = {
        "id": "chatcmpl-1", "trace_id": "t1", "call_type": "acompletion", "status": "success",
        "custom_llm_provider": "openai", "model": "gpt-4o-mini", "model_group": "fast",
        "prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500,
        "startTime": 1765350000.0, "endTime": 1765350001.25, "completionStartTime": 1765350000.4,
        "response_cost": 0.00036, "cache_hit": None, "saved_cache_cost": 0.0, "end_user": "customer-42",
        "api_base": f"https://{CANARY}.example/v1", "requester_ip_address": "203.0.113.9",
        "metadata": {"user_api_key_alias": "support-bot", "user_api_key_team_alias": "support",
                     "user_api_key_hash": f"hash-{CANARY}", "user_api_key_user_email": f"{CANARY}@example.com",
                     "spend_logs_metadata": {"note": CANARY}, "requester_metadata": {"x": CANARY}},
        "messages": [{"role": "user", "content": f"Refund order 1234 {CANARY}"}],
        "response": {"choices": [{"message": {"content": f"Done {CANARY}"}}]},
        "error_str": None, "error_information": None, "model_parameters": {"temperature": 0},
        "hidden_params": {"api_base": CANARY, "response_cost": "0.00036"}, "request_tags": [CANARY],
    }
    base.update(kw)
    return base


def attr(key, value):
    if isinstance(value, bool):
        v = {"boolValue": value}
    elif isinstance(value, int):
        v = {"intValue": str(value)}  # OTLP/JSON writes 64-bit integers as strings
    elif isinstance(value, float):
        v = {"doubleValue": value}
    else:
        v = {"stringValue": value}
    return {"key": key, "value": v}


def span(span_id, attrs, start=1765350000_000000000, end=1765350002_500000000, status=None):
    s = {"traceId": "5B8EFFF798038103D269B633813FC60C", "spanId": span_id, "name": "chat gpt-4o", "kind": 3,
         "startTimeUnixNano": str(start), "endTimeUnixNano": str(end),
         "attributes": [attr(k, v) for k, v in attrs.items()]}
    if status is not None:
        s["status"] = status
    return s


def otlp(*spans):
    return {"resourceSpans": [{"resource": {"attributes": [attr("service.name", "agent-app")]},
                               "scopeSpans": [{"scope": {"name": "opentelemetry.instrumentation.openai"}, "spans": list(spans)}]}]}


CHAT = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai", "gen_ai.request.model": "gpt-4o",
        "gen_ai.response.model": "gpt-4o-2024-08-06", "gen_ai.usage.input_tokens": 900, "gen_ai.usage.output_tokens": 120,
        "gen_ai.usage.cache_read.input_tokens": 400, "gen_ai.agent.name": "planner",
        "gen_ai.input.messages": json.dumps([{"role": "user", "parts": [{"content": CANARY}]}]),
        "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": [{"content": CANARY}]}])}


def write_lines(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def read(tmp_path, records, name="logs.jsonl"):
    return log_import.read_logs(write_lines(tmp_path / name, records))


# --- LiteLLM ---------------------------------------------------------------------------------------------------------

def test_a_litellm_call_keeps_its_counts_timing_and_labels(tmp_path):
    (call,), stats = read(tmp_path, [litellm()])
    assert stats.calls == {"litellm": 1}
    assert (call["provider"], call["model"], call["tokens_in"], call["tokens_out"]) == ("openai", "gpt-4o-mini", 1200, 300)
    assert call["latency_ms"] == 1250  # endTime - startTime, both epoch seconds
    assert call["timestamp_utc"] == "2025-12-10T07:00:00+00:00"
    assert (call["workflow_id"], call["agent_id"], call["user_id"]) == ("support", "support-bot", "customer-42")
    assert call["pii_flagged"] is None  # LiteLLM does not check for personal data


def test_litellm_cost_is_used_only_when_you_have_no_price_and_is_marked(tmp_path):
    write_lines(tmp_path / "a.jsonl", [litellm()])
    local_report.import_logs(tmp_path / "a.jsonl", save=str(tmp_path / "r.html"), quiet=True)
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "$0.0004 (log)" in page and "~$0.0004" not in page  # ~ means your own estimate
    assert "All of them use the cost LiteLLM recorded in its log, marked (log)." in page
    assert "They are estimates, not a bill" not in page  # nothing here used your prices


def test_a_total_mixing_your_prices_and_log_costs_is_marked_as_an_estimate(tmp_path):
    other = litellm(id="b", model="claude-haiku-4-5")
    write_lines(tmp_path / "a.jsonl", [litellm(), other])
    local_report.import_logs(tmp_path / "a.jsonl", pricing={"gpt-4o-mini": (1.0, 2.0)}, save=str(tmp_path / "r.html"), quiet=True)
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "<b>~$0.0022</b><span>Estimated cost</span>" in page  # 0.0018 from your price + 0.00036 from the log
    assert "1 of them use the cost LiteLLM recorded in its log" in page and "They are estimates, not a bill" in page


def test_your_price_wins_over_the_cost_in_the_log(tmp_path):
    write_lines(tmp_path / "a.jsonl", [litellm()])
    local_report.import_logs(tmp_path / "a.jsonl", pricing={"gpt-4o-mini": (1.0, 2.0)}, save=str(tmp_path / "r.html"), quiet=True)
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "~$0.0018" in page and "(log)" not in page  # 1200 x $1/M + 300 x $2/M


def test_a_failed_litellm_call_has_no_cost_and_only_its_error_code(tmp_path):
    rec = litellm(status="failure", response_cost=0.5, error_str=f"Bad request about {CANARY}",
                  error_information={"error_code": "429", "error_class": "RateLimitError", "llm_provider": "openai",
                                     "error_message": CANARY})
    (call,), _ = read(tmp_path, [rec])
    assert call["is_error"] and call["error_code"] == "429" and call["log_cost_usd"] is None


def test_an_error_code_that_looks_like_free_text_is_replaced(tmp_path):
    rec = litellm(status="failure", error_information={"error_code": None, "error_class": f"Prompt said {CANARY} here"})
    (call,), _ = read(tmp_path, [rec])
    assert call["error_code"] == "error"


def test_a_litellm_cache_hit_costs_nothing_and_shows_the_saving(tmp_path):
    write_lines(tmp_path / "a.jsonl", [litellm(cache_hit=True, response_cost=0.0, saved_cache_cost=0.002)])
    local_report.import_logs(tmp_path / "a.jsonl", save=str(tmp_path / "r.html"), quiet=True)
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "$0.00 (saved $0.0020) (log)" in page


def test_an_s3_record_that_wraps_the_payload_is_unwrapped(tmp_path):
    (call,), stats = read(tmp_path, [{"model": "x", "standard_logging_object": litellm()}])
    assert stats.calls == {"litellm": 1} and call["model"] == "gpt-4o-mini"


def test_the_same_prompt_sent_twice_through_litellm_is_noticed(tmp_path):
    calls, _ = read(tmp_path, [litellm(id="a"), litellm(id="b")])
    assert calls[0]["lsh_fingerprint"] and calls[0]["lsh_fingerprint"] == calls[1]["lsh_fingerprint"]
    assert len(local_report.summarize(calls)["repeats"]) == 1


def test_prompts_redacted_by_litellm_are_not_taken_for_repeats(tmp_path):
    redacted = [{"role": "user", "content": "redacted-by-litellm"}]
    calls, _ = read(tmp_path, [litellm(id="a", messages=redacted), litellm(id="b", messages=redacted)])
    assert calls[0]["lsh_fingerprint"] is None and local_report.summarize(calls)["repeats"] == []


def test_the_same_litellm_id_in_two_files_is_counted_once(tmp_path):
    write_lines(tmp_path / "a.jsonl", [litellm()])
    write_lines(tmp_path / "b.jsonl", [litellm()])
    calls, stats = log_import.read_logs(tmp_path)
    assert len(calls) == 1 and stats.duplicates == 1


# --- OpenTelemetry -----------------------------------------------------------------------------------------------------

def test_an_otel_chat_span_becomes_a_call(tmp_path):
    (call,), stats = read(tmp_path, [otlp(span("EEE19B7EC3C1B174", CHAT))])
    assert stats.calls == {"otel": 1}
    assert (call["provider"], call["model"]) == ("openai", "gpt-4o-2024-08-06")  # the response model, when present
    assert (call["tokens_in"], call["tokens_out"], call["tokens_cached"]) == (900, 120, 400)
    assert call["latency_ms"] == 2500 and call["agent_id"] == "planner"
    assert call["timestamp_utc"] == "2025-12-10T07:00:00+00:00"


def test_agent_tool_and_non_ai_spans_are_skipped_so_tokens_are_not_counted_twice(tmp_path):
    agent = span("A1", {"gen_ai.operation.name": "invoke_agent", "gen_ai.usage.input_tokens": 900})
    tool = span("A2", {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search"})
    http = span("A3", {"http.request.method": "POST", "url.full": "https://example.com"})
    calls, stats = read(tmp_path, [otlp(span("A0", CHAT), agent, tool, http)])
    assert len(calls) == 1 and stats.not_model_calls == 3


def test_a_span_without_an_operation_name_still_counts_if_it_names_a_model(tmp_path):
    old = {"gen_ai.system": "anthropic", "gen_ai.request.model": "claude-sonnet-5",
           "gen_ai.usage.prompt_tokens": 50, "gen_ai.usage.completion_tokens": 7}
    (call,), _ = read(tmp_path, [otlp(span("B0", old))])
    assert (call["provider"], call["tokens_in"], call["tokens_out"]) == ("anthropic", 50, 7)


def test_an_otel_error_span_is_a_failed_call(tmp_path):
    failed = dict(CHAT, **{"error.type": "timeout"})
    (call,), _ = read(tmp_path, [otlp(span("C0", failed, status={"code": 2, "message": CANARY}))])
    assert call["is_error"] and call["error_code"] == "timeout"
    (call2,), _ = read(tmp_path, [otlp(span("C1", CHAT, status={"code": 2}))], name="b.jsonl")
    assert call2["is_error"] and call2["error_code"] == "error"


def test_the_collector_file_exporter_layout_one_batch_per_line_is_read(tmp_path):
    calls, _ = read(tmp_path, [otlp(span("D0", CHAT), span("D1", CHAT)), otlp(span("D2", CHAT))])
    assert len(calls) == 3


def test_the_same_span_in_two_exports_is_counted_once(tmp_path):
    calls, stats = read(tmp_path, [otlp(span("E0", CHAT)), otlp(span("E0", CHAT))])
    assert len(calls) == 1 and stats.duplicates == 1


def test_savi_fields_in_its_own_otel_export_come_back(tmp_path):
    a = dict(CHAT, **{"savi.workflow_id": "kyc", "savi.agent_id": "extractor", "savi.pii_flagged": True,
                      "savi.pii_types": "EMAIL_ADDRESS", "savi.is_cache_hit": False})
    (call,), _ = read(tmp_path, [otlp(span("F0", a))])
    assert (call["workflow_id"], call["agent_id"], call["pii_flagged"]) == ("kyc", "extractor", True)


# --- SAVI events and saved API responses -------------------------------------------------------------------------------

def test_savi_local_mode_lines_are_read_with_their_prefix(tmp_path):
    ev = {"event_id": "evt_1", "provider": "openai", "model": "gpt-4o-mini", "tokens_in": 1_000_000, "tokens_out": 0,
          "latency_ms": 640, "timestamp_utc": "2026-12-01T09:00:00+00:00", "pii_flagged": True,
          "pii_types": {"EMAIL_ADDRESS": 2}, "cost_usd": 99.0, "schema_version": "1.0", "prompt": CANARY}
    path = tmp_path / "run.log"
    path.write_text("[savi:local] " + json.dumps(ev) + "\n", encoding="utf-8")
    (call,), stats = log_import.read_logs(path)
    assert stats.calls == {"savi": 1} and call["pii_types"] == {"EMAIL_ADDRESS": 2} and "cost_usd" not in call
    local_report.import_logs(path, pricing={"gpt-4o-mini": (0.15, 0.6)}, save=str(tmp_path / "r.html"), quiet=True)
    assert "~$0.15" in (tmp_path / "r.html").read_text(encoding="utf-8")  # priced again from your rates, not the old 99.0


def test_a_saved_openai_response_counts_its_cached_tokens(tmp_path):
    r = {"id": "chatcmpl-9", "object": "chat.completion", "created": 1765350000, "model": "gpt-4o-mini-2024-07-18",
         "choices": [{"message": {"content": CANARY}}],
         "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 600}}}
    (call,), stats = read(tmp_path, [r])
    assert stats.calls == {"response": 1}
    assert (call["tokens_in"], call["tokens_cached"], call["latency_ms"]) == (1000, 600, None)


def test_a_saved_anthropic_response_counts_cache_reads_and_writes_as_input(tmp_path):
    r = {"id": "msg_1", "type": "message", "model": "claude-haiku-4-5-20251001", "content": [{"type": "text", "text": CANARY}],
         "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 300, "cache_creation_input_tokens": 50}}
    (call,), _ = read(tmp_path, [r])
    assert (call["provider"], call["tokens_in"], call["tokens_cached"], call["tokens_out"]) == ("anthropic", 450, 300, 20)


def test_a_saved_responses_api_body_is_read(tmp_path):
    r = {"id": "resp_1", "object": "response", "created_at": 1765350000, "model": "gpt-5",
         "usage": {"input_tokens": 70, "output_tokens": 9, "input_tokens_details": {"cached_tokens": 10}}}
    (call,), _ = read(tmp_path, [r])
    assert (call["tokens_in"], call["tokens_out"], call["tokens_cached"]) == (70, 9, 10)


# --- files ---------------------------------------------------------------------------------------------------------------

def test_a_json_list_a_pretty_printed_object_and_gzip_are_all_read(tmp_path):
    (tmp_path / "list.json").write_text(json.dumps([litellm(id="l1"), litellm(id="l2")]), encoding="utf-8")
    (tmp_path / "one.json").write_text(json.dumps(litellm(id="p1"), indent=2), encoding="utf-8")
    with gzip.open(tmp_path / "batch.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps(litellm(id="g1")) + "\n")
    calls, stats = log_import.read_logs(tmp_path)
    assert len(calls) == 4 and stats.unreadable == 0


def test_a_folder_is_searched_only_for_log_files(tmp_path):
    (tmp_path / "sub").mkdir()
    write_lines(tmp_path / "sub" / "x.ndjson", [litellm()])
    (tmp_path / "notes.md").write_text(json.dumps(litellm(id="md")), encoding="utf-8")
    calls, stats = log_import.read_logs(tmp_path)
    assert len(calls) == 1 and len(stats.files) == 1


def test_bad_lines_unknown_records_and_missing_files_are_counted_not_fatal(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text(json.dumps(litellm()) + "\nnot json at all\n[1, 2]\n" + json.dumps({"hello": "world"}) + "\n", encoding="utf-8")
    calls, stats = log_import.read_logs([path, tmp_path / "missing.jsonl"])
    assert len(calls) == 1
    assert (stats.unreadable, stats.unknown) == (3, 1)  # the text line and the two numbers in the list; the dict
    assert stats.failed_files == [(str(tmp_path / "missing.jsonl"), "not found")]


# --- the report ----------------------------------------------------------------------------------------------------------

def test_nothing_from_a_prompt_answer_key_or_error_text_reaches_the_calls_or_the_report(tmp_path):
    recs = [litellm(), litellm(id="f", status="failure", error_str=CANARY,
                               error_information={"error_class": "BadRequestError", "error_message": CANARY}),
            otlp(span("G0", CHAT, status={"code": 2, "message": CANARY}))]
    path = write_lines(tmp_path / "a.jsonl", recs)
    calls, _ = log_import.read_logs(path)
    assert CANARY not in json.dumps(calls)
    local_report.import_logs(path, save=str(tmp_path / "r.html"), quiet=True)
    assert CANARY not in (tmp_path / "r.html").read_text(encoding="utf-8")


def test_calls_without_timings_are_left_out_of_the_average_not_counted_as_zero(tmp_path):
    timed = litellm(id="t")
    untimed = {"id": "chatcmpl-u", "object": "chat.completion", "model": "gpt-4o-mini", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    calls, _ = read(tmp_path, [timed, untimed])
    s = local_report.summarize(calls)
    assert (s["avg_latency_ms"], s["timed_calls"]) == (1250, 1)
    calls_none, _ = read(tmp_path, [untimed], name="b.jsonl")
    assert local_report.summarize(calls_none)["avg_latency_ms"] is None
    page = local_report.build_html(calls, import_stats=log_import.ImportStats())
    assert "Average response uses the 1 call whose logs record a time." in page


def test_unchecked_calls_say_not_checked_instead_of_zero_personal_data(tmp_path):
    calls, _ = read(tmp_path, [litellm()])
    page = local_report.build_html(calls)
    assert "<b>not checked</b><span>Calls with personal data</span>" in page
    assert "1 call not checked for personal data." in page


def test_a_mix_of_checked_and_unchecked_calls_says_how_many_were_checked(tmp_path):
    savi = {"event_id": "e1", "provider": "openai", "model": "m", "tokens_in": 1, "tokens_out": 1, "pii_flagged": False}
    calls, _ = read(tmp_path, [litellm(), savi])
    assert "<b>0 of 1 checked</b>" in local_report.build_html(calls)


def test_the_report_says_where_its_calls_came_from_and_what_was_skipped(tmp_path):
    path = write_lines(tmp_path / "a.jsonl", [litellm(), otlp(span("H0", CHAT), span("H1", {"gen_ai.operation.name": "execute_tool"}))])
    local_report.import_logs(path, save=str(tmp_path / "r.html"), quiet=True)
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Read from log files on one computer." in page
    assert "<b>2 calls</b> read from 1 file: 1 LiteLLM, 1 OpenTelemetry." in page
    assert "Skipped 1 OpenTelemetry spans that are not a model call" in page


def test_calls_over_several_days_show_the_date(tmp_path):
    calls, _ = read(tmp_path, [litellm(id="a"), litellm(id="b", startTime=1765350000.0 + 3 * 86400, endTime=1765350001.0 + 3 * 86400)])
    page = local_report.build_html(calls)
    assert "Dec 0" in page or "Dec 1" in page


def test_a_live_run_report_is_unchanged_by_the_import_wording():
    page = local_report.build_html([{"provider": "openai", "model": "m", "tokens_in": 1, "tokens_out": 1, "latency_ms": 5,
                                     "pii_flagged": False, "timestamp_utc": "2026-10-05T07:10:00+00:00"}])
    assert "Captured on one computer." in page and "Read from your logs" not in page and "This is one run on one computer" in page


# --- command line ----------------------------------------------------------------------------------------------------------

def test_the_import_command_writes_a_report(tmp_path, capsys):
    write_lines(tmp_path / "a.jsonl", [litellm()])
    out = tmp_path / "r.html"
    assert local_report.main(["--import", str(tmp_path), "--out", str(out), "--quiet"]) == 0
    assert out.exists() and "Read 1 call from 1 file" in capsys.readouterr().out


def test_the_import_command_with_no_calls_writes_nothing_and_says_so(tmp_path, capsys):
    (tmp_path / "a.jsonl").write_text('{"hello": 1}\n', encoding="utf-8")
    out = tmp_path / "r.html"
    assert local_report.main(["--import", str(tmp_path / "a.jsonl"), "--out", str(out)]) == 1
    assert not out.exists() and "No AI calls found" in capsys.readouterr().out


def test_a_broken_prices_file_is_a_clear_error_not_a_traceback(tmp_path, capsys):
    write_lines(tmp_path / "a.jsonl", [litellm()])
    (tmp_path / "p.json").write_text("{bad", encoding="utf-8")
    assert local_report.main(["--import", str(tmp_path / "a.jsonl"), "--pricing", str(tmp_path / "p.json")]) == 2
    assert "is not valid JSON" in capsys.readouterr().err


def test_demo_and_import_cannot_be_combined(tmp_path):
    with pytest.raises(SystemExit):
        local_report.main(["--demo", "--import", str(tmp_path)])


# --- real encodings ----------------------------------------------------------------------------------------------------

def test_spans_from_savis_own_otel_export_in_the_official_otlp_json_encoding_come_back(tmp_path):
    """SAVI events go out through OtlpEventTranslator and the OpenTelemetry SDK, are encoded by the official OTLP
    encoder and written as protobuf JSON, then read back. Protobuf JSON writes enums as names and IDs in base64."""
    pytest.importorskip("opentelemetry.exporter.otlp.proto.common")
    from google.protobuf.json_format import MessageToJson
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from savi.otel_export import OtlpEventTranslator

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    translator = OtlpEventTranslator(provider.get_tracer("test"))
    translator.export({"provider": "anthropic", "model": "claude-haiku-4-5", "tokens_in": 640, "tokens_out": 90,
                       "finish_reason": "end_turn", "workflow_id": "kyc", "agent_id": "extractor", "pii_flagged": True,
                       "pii_types": {"EMAIL_ADDRESS": 1}, "is_cache_hit": False})
    translator.export({"provider": "openai", "model": "gpt-4o", "tokens_in": 0, "tokens_out": 0, "finish_reason": None,
                       "is_error": True, "error_code": "timeout", "error_message": CANARY})
    (tmp_path / "otel.json").write_text(MessageToJson(encode_spans(memory.get_finished_spans()), indent=None) + "\n",
                                        encoding="utf-8")
    calls, stats = log_import.read_logs(tmp_path / "otel.json")
    assert stats.calls == {"otel": 2} and stats.unreadable == 0
    ok, failed = sorted(calls, key=lambda c: c["is_error"])
    assert (ok["provider"], ok["model"], ok["tokens_in"], ok["tokens_out"]) == ("anthropic", "claude-haiku-4-5", 640, 90)
    assert (ok["workflow_id"], ok["agent_id"], ok["pii_flagged"]) == ("kyc", "extractor", True)
    assert ok["latency_ms"] is not None and ok["timestamp_utc"]
    assert failed["is_error"] and failed["error_code"] == "timeout"
    assert CANARY not in json.dumps(calls)
