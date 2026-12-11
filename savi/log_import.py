"""Read AI calls from log files you already have, so the local report can show them.

    python -m savi.local_report --import logs/ traces.jsonl

Four kinds of record are read, one JSON object per line, or a file holding one object or a list of them:

- LiteLLM: the StandardLoggingPayload its loggers write (GCS bucket batches, S3 objects, custom callbacks).
- OpenTelemetry: OTLP/JSON traces, as the collector's file exporter writes them. Only spans that are model calls under
  the GenAI conventions count; agent, tool and other spans are skipped so tokens are not counted twice.
- SAVI: the events local mode prints after "[savi:local]", or your own copy of them.
- API responses: OpenAI or Anthropic response bodies saved as they came back.

Each call is rebuilt from a fixed list of fields (see _call). Prompts, answers, error text, keys and everything else in a
record are never copied, so they cannot reach the report. Nothing here uses the network.
"""
import datetime
import gzip
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field

from savi import usage as _usage
from savi.pii import fingerprint

FORMAT_NAMES = {"litellm": "LiteLLM", "otel": "OpenTelemetry", "savi": "SAVI events", "response": "API responses"}
LOG_EXTENSIONS = (".jsonl", ".ndjson", ".json", ".log")

# GenAI operation names that are a call to a model. invoke_agent, execute_tool, create_agent, invoke_workflow and
# retrieval wrap or sit beside those calls, and an agent span may repeat its children's token totals.
_MODEL_OPERATIONS = {"chat", "text_completion", "generate_content", "embeddings", "realtime_inference"}
_REDACTED = "redacted-by-litellm"
_ERROR_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,40}")


@dataclass
class ImportStats:
    """What was read, so the report can say where every figure came from."""
    files: list = field(default_factory=list)
    calls: Counter = field(default_factory=Counter)   # calls read, by format
    not_model_calls: int = 0    # OpenTelemetry spans that are not a model call
    unreadable: int = 0         # lines that are not JSON, or JSON that is not an object
    unknown: int = 0            # JSON objects that match none of the formats
    duplicates: int = 0         # the same call found twice (same id), counted once
    failed_files: list = field(default_factory=list)  # (path, reason)

    @property
    def total(self):
        return sum(self.calls.values())


def read_logs(paths):
    """Read every file (folders are searched for .jsonl, .ndjson, .json and .log, also gzipped). Returns (calls, stats)."""
    stats = ImportStats()
    calls, seen = [], set()
    for path in _files(paths, stats):
        stats.files.append(path)
        try:
            values = list(_values(path, stats))
        except OSError as exc:
            stats.failed_files.append((path, exc.strerror or str(exc)))
            continue
        for value in values:
            for kind, key, call in _calls(value, stats):
                if key is not None:
                    if (kind, key) in seen:
                        stats.duplicates += 1
                        continue
                    seen.add((kind, key))
                stats.calls[kind] += 1
                calls.append(call)
    calls.sort(key=lambda c: (c.get("timestamp_utc") is None, c.get("timestamp_utc") or ""))
    return calls, stats


def _files(paths, stats):
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    for p in map(os.fspath, paths):
        if os.path.isdir(p):
            found = []
            for root, _dirs, names in os.walk(p):
                found += [os.path.join(root, n) for n in names if n.lower().removesuffix(".gz").endswith(LOG_EXTENSIONS)]
            yield from sorted(found)
        elif os.path.exists(p):
            yield p
        else:
            stats.failed_files.append((p, "not found"))


def _open(path):
    if path.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace")
    return open(path, encoding="utf-8-sig", errors="replace")


def _values(path, stats):
    """JSON values in a file: one per line, or the whole file when it is one object or list over several lines."""
    with _open(path) as f:
        first = True
        for line in f:
            text = line.strip()
            if not text:
                continue
            if "[savi:local]" in text and "{" in text:
                text = text[text.index("{"):]
            try:
                yield json.loads(text)
            except json.JSONDecodeError:
                if first:
                    whole = _whole_file(path)
                    if whole is not None:
                        yield whole
                        return
                stats.unreadable += 1
            first = False


def _whole_file(path):
    with _open(path) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return None


def _calls(value, stats):
    """(format, id for spotting duplicates, call) for each call in one JSON value."""
    if isinstance(value, list):
        for item in value:
            yield from _calls(item, stats)
        return
    if not isinstance(value, dict):
        stats.unreadable += 1
        return
    if isinstance(value.get("standard_logging_object"), dict):
        value = value["standard_logging_object"]
    if isinstance(value.get("resourceSpans"), list):
        yield from _from_otlp(value, stats)
    elif {"call_type", "startTime", "prompt_tokens"} <= value.keys():
        yield "litellm", value.get("id"), _from_litellm(value)
    elif "schema_version" in value or {"provider", "model", "tokens_in"} <= value.keys():
        yield "savi", value.get("event_id"), _from_savi(value)
    elif isinstance(value.get("usage"), dict) and isinstance(value.get("model"), str):
        yield "response", value.get("id"), _from_response(value)
    else:
        stats.unknown += 1


def _call(source, provider=None, model=None, tokens_in=0, tokens_out=0, tokens_cached=0, tokens_cache_write=0,
          tokens_cache_write_1h=0, latency_ms=None, timestamp_utc=None, is_error=False, error_code=None, is_cache_hit=False, workflow_id=None, agent_id=None,
          user_id=None, lsh_fingerprint=None, pii_flagged=None, pii_types=None, log_cost_usd=None,
          log_saved_usd=None):
    """The only fields an imported call can carry. pii_flagged None means the source was not checked for personal data."""
    return {
        "source": source, "provider": _text(provider) or "unknown", "model": _text(model) or "unknown",
        "tokens_in": _count(tokens_in), "tokens_out": _count(tokens_out), "tokens_cached": _count(tokens_cached),
        "tokens_cache_write": _count(tokens_cache_write), "tokens_cache_write_1h": _count(tokens_cache_write_1h),
        "latency_ms": latency_ms, "timestamp_utc": timestamp_utc, "is_error": bool(is_error),
        "error_code": _error_code(error_code) if is_error else None, "is_cache_hit": bool(is_cache_hit),
        "workflow_id": _text(workflow_id), "agent_id": _text(agent_id), "user_id": _text(user_id),
        "lsh_fingerprint": lsh_fingerprint or None, "pii_flagged": pii_flagged,
        "pii_types": pii_types if isinstance(pii_types, dict) else None,
        "log_cost_usd": _money(log_cost_usd), "log_saved_usd": _money(log_saved_usd),
    }


def _from_litellm(d):
    md = d.get("metadata") if isinstance(d.get("metadata"), dict) else {}
    err = d.get("error_information") if isinstance(d.get("error_information"), dict) else {}
    failed = d.get("status") == "failure"
    hit = d.get("cache_hit") is True
    usage_object = md.get("usage_object") if isinstance(md.get("usage_object"), dict) else None
    start, end = _number(d.get("startTime")), _number(d.get("endTime"))
    return _call(
        "litellm", provider=d.get("custom_llm_provider") or err.get("llm_provider"), model=d.get("model"),
        tokens_in=d.get("prompt_tokens"), tokens_out=d.get("completion_tokens"),
        tokens_cached=_usage.openai(usage_object).tokens_cached if usage_object else 0,
        tokens_cache_write=usage_object.get("cache_creation_input_tokens") if usage_object else 0,
        latency_ms=round((end - start) * 1000) if start is not None and end is not None and end >= start else None,
        timestamp_utc=_from_epoch(start), is_error=failed,
        error_code=err.get("error_code") or err.get("error_class"), is_cache_hit=hit,
        workflow_id=md.get("user_api_key_team_alias") or md.get("user_api_key_team_id"),
        agent_id=md.get("user_api_key_alias"), user_id=d.get("end_user") or md.get("user_api_key_user_id"),
        lsh_fingerprint=_prompt_print(d.get("messages"), d.get("model")),
        log_cost_usd=None if failed else d.get("response_cost"),
        log_saved_usd=d.get("saved_cache_cost") if hit else None,
    )


def _from_otlp(d, stats):
    for rs in d["resourceSpans"]:
        if not isinstance(rs, dict):
            continue
        for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
            for span in (ss.get("spans") or []) if isinstance(ss, dict) else []:
                if not isinstance(span, dict):
                    continue
                a = _attributes(span.get("attributes"))
                op = a.get("gen_ai.operation.name")
                is_model_call = op in _MODEL_OPERATIONS or (op is None and any(
                    k in a for k in ("gen_ai.request.model", "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens")))
                if not is_model_call:
                    stats.not_model_calls += 1
                    continue
                key = (span.get("traceId"), span.get("spanId")) if span.get("spanId") else None
                yield "otel", key, _from_span(span, a)


def _from_span(span, a):
    start, end = _number(span.get("startTimeUnixNano")), _number(span.get("endTimeUnixNano"))
    status = span.get("status") if isinstance(span.get("status"), dict) else {}
    failed = status.get("code") in (2, "2", "STATUS_CODE_ERROR") or "error.type" in a
    model = a.get("gen_ai.response.model") or a.get("gen_ai.request.model")
    flagged = a.get("savi.pii_flagged")
    return _call(
        "otel", provider=a.get("gen_ai.provider.name") or a.get("gen_ai.system"), model=model,
        tokens_in=_first(a, "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens"),
        tokens_out=_first(a, "gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens"),
        tokens_cached=a.get("gen_ai.usage.cache_read.input_tokens"),
        tokens_cache_write=a.get("gen_ai.usage.cache_creation.input_tokens"),
        latency_ms=round((end - start) / 1_000_000) if start is not None and end is not None and end >= start else None,
        timestamp_utc=_from_epoch(start / 1e9 if start is not None else None), is_error=failed,
        error_code=a.get("error.type") or "error", is_cache_hit=a.get("savi.is_cache_hit") is True,
        workflow_id=a.get("savi.workflow_id"), agent_id=a.get("savi.agent_id") or a.get("gen_ai.agent.name"),
        lsh_fingerprint=_prompt_print(a.get("gen_ai.input.messages"), model),
        # SAVI's own export carries the types found but not their counts, so only "found" is shown.
        pii_flagged=flagged if isinstance(flagged, bool) else None,
    )


def _from_savi(d):
    flagged = d.get("pii_flagged")
    return _call(
        "savi", provider=d.get("provider"), model=d.get("model"), tokens_in=d.get("tokens_in"),
        tokens_out=d.get("tokens_out"), tokens_cached=d.get("tokens_cached"),
        tokens_cache_write=d.get("tokens_cache_write"), tokens_cache_write_1h=d.get("tokens_cache_write_1h"),
        latency_ms=_count(d["latency_ms"]) if _number(d.get("latency_ms")) is not None else None,
        timestamp_utc=_iso(d.get("timestamp_utc")), is_error=d.get("is_error") is True, error_code=d.get("error_code"),
        is_cache_hit=d.get("is_cache_hit") is True, workflow_id=d.get("workflow_id"), agent_id=d.get("agent_id"),
        user_id=d.get("user_id"), lsh_fingerprint=d.get("lsh_fingerprint") if isinstance(d.get("lsh_fingerprint"), str) else None,
        pii_flagged=flagged if isinstance(flagged, bool) else None,
        pii_types={str(k): _count(v) for k, v in d["pii_types"].items()} if isinstance(d.get("pii_types"), dict) else None,
    )


def _from_response(d):
    u = d["usage"]
    write = write_1h = 0
    if d.get("type") == "message" or "cache_creation_input_tokens" in u or "cache_read_input_tokens" in u:
        n = _usage.anthropic(u)
        provider, tokens_in, tokens_out, cached = "anthropic", n.tokens_in, u.get("output_tokens"), n.tokens_cached
        write, write_1h = n.tokens_cache_write, n.tokens_cache_write_1h
    elif "prompt_tokens" in u:
        n = _usage.openai(u)
        provider, tokens_in, tokens_out, cached = "openai-format", n.tokens_in, u.get("completion_tokens"), n.tokens_cached
    else:
        details = u.get("input_tokens_details") if isinstance(u.get("input_tokens_details"), dict) else {}
        provider, tokens_in, tokens_out, cached = "openai-format", u.get("input_tokens"), u.get("output_tokens"), details.get("cached_tokens")
    return _call("response", provider=provider, model=d.get("model"), tokens_in=tokens_in, tokens_out=tokens_out,
                 tokens_cached=cached, tokens_cache_write=write, tokens_cache_write_1h=write_1h,
                 timestamp_utc=_from_epoch(_number(d.get("created") or d.get("created_at"))))


def _attributes(items):
    out = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("key"), str):
            out[item["key"]] = _any_value(item.get("value"))
    return out


def _any_value(v):
    if not isinstance(v, dict):
        return None
    if "stringValue" in v:
        return v["stringValue"]
    if "boolValue" in v:
        return v["boolValue"] is True
    if "intValue" in v:
        return _number(v["intValue"])  # OTLP/JSON writes 64-bit integers as strings
    if "doubleValue" in v:
        return _number(v["doubleValue"])
    if isinstance(v.get("arrayValue"), dict):
        return [_any_value(x) for x in v["arrayValue"].get("values") or []]
    return None


def _prompt_print(messages, model):
    """Similarity fingerprint of the prompt, for spotting repeats. None when the log has no prompt or LiteLLM redacted it."""
    if not messages:
        return None
    if _REDACTED in json.dumps(messages, default=str):
        return None
    return fingerprint((messages, model)) or None


def _first(a, *keys):
    return next((a[k] for k in keys if a.get(k) is not None), 0)


def _number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    if isinstance(v, str):
        try:
            return _number(int(v)) if v.strip().lstrip("-").isdigit() else _number(float(v))
        except ValueError:
            return None
    return None


def _count(v):
    n = _number(v)
    return max(0, int(n)) if n is not None else 0


def _money(v):
    n = _number(v)
    return float(n) if n is not None and n >= 0 else None


def _text(v):
    if isinstance(v, str):
        return v.strip()[:200] or None
    return str(v) if isinstance(v, int) and not isinstance(v, bool) else None


def _error_code(v):
    text = str(v).strip() if isinstance(v, (str, int)) and not isinstance(v, bool) else ""
    # Error codes and class names only: a free-text message could quote the prompt.
    return text if _ERROR_CODE.fullmatch(text) else "error"


def _from_epoch(seconds):
    if seconds is None:
        return None
    try:
        return datetime.datetime.fromtimestamp(seconds, tz=datetime.timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _iso(v):
    if not isinstance(v, str):
        return None
    try:
        return datetime.datetime.fromisoformat(v.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return None
