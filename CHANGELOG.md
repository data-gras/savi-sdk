# Changelog

## 0.23.0

### Fixed

- `SaviOpenAI`, `SaviAsyncOpenAI`, `SaviAzureOpenAI` and `SaviAsyncAzureOpenAI` no longer crash an agent that uses a call the wrapper does not wrap, such as `client.responses`, `client.beta`, `client.models` or `client.chat.completions.parse()`. These calls now go to OpenAI's own client. SAVI does not count them.
- `SaviAnthropic` and `SaviAsyncAnthropic` no longer crash an agent that uses `client.messages.stream()`, `client.messages.count_tokens()`, `client.messages.batches`, `client.models` or `client.beta`. Calls other than `stream` go to Anthropic's own client uncounted.
- `client.with_options(...)` and `client.copy(...)` return a SAVI client instead of failing, so calls made through them are counted.
- One call record that cannot be sent as JSON, such as one holding a `datetime` or `NaN`, no longer stops all sending until the agent restarts. That record is skipped and logged with its event ID, and the rest of the batch is sent. Any other unexpected error is logged and the sender keeps running.
- Calls held through an outage longer than 24 hours are stored. SAVI's live ingest refuses calls over 24 hours old, and savi-sdk used to log them as not stored and drop them. They now go to `/v1/events/bulk-import` once more than 24 hours and 5 minutes old, up to 500 at a time. A call refused by either route for its age, as happens when this machine's clock and SAVI's differ, is kept and tried on the other.
- Calls made in worker processes are sent. A client created before the workers start (Gunicorn `--preload`, Celery, `multiprocessing` with fork) used to lose every call made in a worker, because the sender thread did not carry over, and a worker could stall if the parent held the buffer lock at the fork. Each worker now starts its own sender with an empty buffer. A `multiprocessing` worker also sends what is left when it ends normally, which `atexit` did not do.
- Local costs can now price the provider's prompt cache. Every input token used to be charged at the full input price, so calls that read from a cache looked too expensive and calls that wrote to one could look too cheap. Add `cached_input`, `cache_write` and `cache_write_1h` to a model's price: `{"your-model": {"input": 3, "output": 15, "cached_input": 0.3}}`. Prices given as two numbers work as before.
- The report and the printed summary say how many calls used a provider cache with no cache price.
- Imported logs keep their cache-write counts (LiteLLM, OpenTelemetry, SAVI events and saved Anthropic responses).

### Added

- `SaviGenAI` for Google's newer library, `google-genai` (`pip install "savi-sdk[genai]"`). Counts `models.generate_content` and `models.generate_content_stream`, sync and async (`client.aio`). Thinking tokens are counted as output, as Gemini bills them. Other calls, including chats, go to google-genai uncounted. `SaviVertexAI` still covers the older `vertexai` library.
- `SaviAzureOpenAI` and `SaviAsyncAzureOpenAI` work without a key: `azure_ad_token_provider` (Microsoft Entra sign-in, a new token on each call) or `azure_ad_token`. `api_key` and `api_version` are now optional; left out, OpenAI's client reads `AZURE_OPENAI_API_KEY` and `OPENAI_API_VERSION`. Calls that pass all three by position still work.
- `base_url` on `SaviAnthropic` and `SaviAsyncAnthropic`, for Claude calls sent through a company AI gateway. The OpenAI wrappers already had it. Left out, Anthropic's client still reads `ANTHROPIC_BASE_URL`.
- `SAVI_SEND_NOW=1` sends each call before it returns, for AWS Lambda and other functions that are paused or stopped before the background sender runs. On by default inside AWS Lambda; `SAVI_SEND_NOW=0` turns it off. `AsyncEventEmitter(send_now=...)` sets it in code.
- `client.responses.create()` is counted on the OpenAI and Azure OpenAI wrappers, sync and async, streamed or not, with the same personal-data check, policy check, `send_masked` and content capture as chat. A reply cut short by `max_output_tokens` is reported as `length`, the value SAVI's truncation check reads.
- `enable_auto_instrumentation()` also counts `responses.create()` on plain `openai.OpenAI()` clients.
- `client.messages.stream()` is counted on the Anthropic wrappers and under `enable_auto_instrumentation()`: one event when the stream ends, fails or is closed, however it is read. The policy check runs when the stream is opened, and `send_masked` applies.
- SAVI's OpenTelemetry export includes `gen_ai.usage.cache_read.input_tokens` and `gen_ai.usage.cache_creation.input_tokens`.

## 0.22.0

### Fixed

- Australian ID numbers (`AU_ABN`, `AU_ACN`, `AU_TFN`, `AU_MEDICARE`) are now detected. They were in the default list, but Presidio ships those recognizers switched off and savi-sdk did not switch them on, so with Presidio 2.2.366 none of them was found. savi-sdk now registers its own recognizer for them.
- One identifier counts once: a phone number or date found inside an ID number is no longer reported as a second kind of personal data.

### Added

- `python -m savi.local_report --import PATH...` and `local_report.import_logs()`: build the local report from logs you already have. Reads LiteLLM logging payloads, OpenTelemetry OTLP/JSON traces (GenAI model-call spans only), SAVI events and saved OpenAI or Anthropic responses, as JSON lines, one object, a list, or gzipped. Each call is rebuilt from a fixed list of fields, so prompts, answers, error messages and keys in the log never reach the report. The report says how many records it read from each kind of log and how many it skipped, and why. Duplicates (same id) are counted once. New module `savi.log_import`.
- `--pricing FILE` and `--quiet` on the command line.
- Indian identifiers `IN_AADHAAR` (Verhoeff check), `IN_PAN` and `IN_UPI_ID`, on by default with the `pii` add-on. New module `savi.pii_ids`.
- Rules that keep ordinary numbers from being flagged: a bare run of digits, the 3-3-3 form shared by TFN and ACN, a lower-case PAN and a UPI ID need a naming word such as `tfn` or `upi` nearby. Method, sources and measured rates: [docs/personal-data-ids.md](docs/personal-data-ids.md).
- A warning names any entity in `pii_entities` that no loaded recognizer can find, instead of detecting nothing silently.

### Changed

- Local report: a call with no recorded time is left out of the average response time, and the slowest-call note, instead of counting as 0 ms. Calls whose logs never checked for personal data show "not checked" rather than 0. Neither case occurs in a live run.
- Local report: a total made only of costs recorded in a log has no `~`, the mark for an estimate from your prices.
- `savi.local.apply_pricing()` is the one place a call is priced from your rates, used by live runs and imports.

## 0.21.0

Changes since 0.16.0, the previous release on PyPI.

### Changed: check these if you upgrade

- **Response cache key.** With `enable_cache=True`, the key is now an exact SHA-256 of the whole request (model, every message, tools and settings), not a similarity fingerprint. Two prompts that differ by one character no longer share an answer, so expect fewer cache hits.
- **Who can get a cached answer.** New `cache_scope`, default `"user"`: an answer is reused only for the same user from `savi.start_run(..., user_id=...)`. A call with no user in context is not cached, and the SDK logs one warning saying so. `cache_scope="tenant"` restores sharing across everyone using the client.
- **Token counts.** Anthropic `tokens_in` now includes cache reads and cache writes. OpenAI and Azure OpenAI read cached tokens from `prompt_tokens_details`. Bedrock uses `totalTokens` to tell whether `inputTokens` already includes the cache tokens. Costs for cached calls change to match.
- **Local report.** A prompt counts as repeated only when it reached the provider twice or more; answers from the cache are listed but no longer counted. The line now says the agent may be stuck if the answers were the same, instead of calling every repeat a loop.

### Added

- `precheck=` on the OpenAI and Anthropic wrappers, and `PolicyPrecheck`: asks SAVI before a call is made and stops it if a policy, a spend cap or loop protection refuses. Fails open by default (`on_unavailable="allow"`). Its answer cache holds at most `max_cache_entries` answers (default 1,024).
- `send_masked=True` on the OpenAI and Anthropic wrappers sends the provider the masked prompt, and says so to the check and the report. Needs the `pii` extra.
- Opt-in content capture: `capture_content=True`, or `ContentCapture(...)` to choose the parts. Off unless you ask.
- OTLP trace export: set `SAVI_OTLP_EXPORT_ENDPOINT`. Needs the `otel` extra.
- When SAVI's backend stores the valid events of a batch and rejects some, the SDK logs each rejected event and its reason.

### Fixed

- The local report's embedded fonts (Inter and Plus Jakarta Sans) now carry their SIL Open Font License notice, which 0.16.0 left out.

### Packaging and tests

- Licence declared as `license_expression="MIT"`; needs setuptools 77 or later to build.
- `mistralai` is pinned below 2.
- CI also builds the wheel, installs it alone in a clean environment and runs the sample report from outside the source folder.
- Local mode's "sends nothing" is tested at the socket, not only at `httpx.post`.
