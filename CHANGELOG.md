# Changelog

## 0.22.0

### Added

- `python -m savi.local_report --import PATH...` and `local_report.import_logs()`: build the local report from logs you already have. Reads LiteLLM logging payloads, OpenTelemetry OTLP/JSON traces (GenAI model-call spans only), SAVI events and saved OpenAI or Anthropic responses, as JSON lines, one object, a list, or gzipped. Each call is rebuilt from a fixed list of fields, so prompts, answers, error messages and keys in the log never reach the report. The report says how many records it read from each kind of log and how many it skipped, and why. Duplicates (same id) are counted once. New module `savi.log_import`.
- `--pricing FILE` and `--quiet` on the command line.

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
