# Read logs you already have

[Back to the README](https://github.com/data-gras/savi-sdk#readme)

If your calls already go through LiteLLM or an OpenTelemetry setup, or you saved the responses, you can skip the code change. Point the report at the files or a folder:

```
python -m savi.local_report --import ./logs
```

To show costs, [make a prices file](https://github.com/data-gras/savi-sdk/blob/main/docs/getting-started.md#8-add-your-own-prices) and add `--pricing my-prices.json`.

It reads JSON lines (one record per line), a file holding one JSON object, or a JSON list, and gzipped copies of any of these. In a folder it reads files ending in `.jsonl`, `.ndjson`, `.json` and `.log`. Four kinds of record are recognised:

| Log | What it is | Where the report's figures come from |
|---|---|---|
| LiteLLM | the logging payload its loggers write (GCS bucket, S3, your own callback) | tokens: `prompt_tokens`, `completion_tokens`. Time: `endTime` minus `startTime`. Labels: team alias as workflow, key alias as agent, `end_user` as user. Failures: `status` is `failure`, with `error_code` or `error_class` |
| OpenTelemetry | OTLP/JSON traces, as the collector's file exporter writes them | spans whose `gen_ai.operation.name` is a model call (`chat`, `text_completion`, `generate_content`, `embeddings`, `realtime_inference`): `gen_ai.usage.input_tokens` and `output_tokens`, the span's start and end time. A span with no operation name counts when it names a model or its tokens. Agent, tool and other spans are skipped, because an agent span can repeat its calls' token totals |
| SAVI events | what local mode prints after `[savi:local]` | the same fields as a live run |
| API responses | OpenAI or Anthropic response bodies saved as they came back | the `usage` block. These carry no timing, so they are left out of the average response time |

What to expect:

- **Cost.** Your prices are used first, the same way as in a live run, and are marked `~`. A LiteLLM call with no matching price uses the cost LiteLLM recorded in its log, marked `(log)`. The report says how many calls used each.
- **Personal data.** LiteLLM logs, saved responses and most OpenTelemetry spans do not record whether a prompt held personal data, so those calls show as "not checked" rather than 0. SAVI events, and spans from SAVI's own OpenTelemetry export, keep what SAVI found at the time.
- **Repeated prompts.** When a log holds the prompt (LiteLLM does unless message logging is off), SAVI uses it to spot the same prompt sent again, then drops it. Prompts LiteLLM redacted are not compared.
- **What the report keeps.** Each call is rebuilt from the fields in the table. Prompts, answers, error messages, API keys and everything else in the log are never copied into the report. The report lists how many records it read from each kind of log, and how many it skipped and why.
- **Duplicates.** The same call found twice (same LiteLLM id, same span, same event id) is counted once.

From Python:

```python
from savi import local_report

local_report.import_logs(["./logs"], pricing="my-prices.json", hide_names=True)
```
