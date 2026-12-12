# savi/usage.py
"""Each provider's token counts, normalised to what SAVI's price calculation expects.

SAVI's rule (backend services/billing/cost_calculator.py): tokens_in is ALL input tokens, and tokens_cached is the
part of tokens_in that was read from the provider's prompt cache; the calculator prices tokens_in - tokens_cached at
the input rate and tokens_cached at the cached rate. Providers do not agree on what their own input field holds, so
each one is converted here and nowhere else. Fixed 13 Nov 2026 (Savings plan point 4):

- Anthropic's input_tokens excludes cache reads and cache writes, so the calculator subtracted the cache reads a second
  time and priced real input at 0, and cache writes were never counted.
- OpenAI and Azure OpenAI report cached tokens in usage.prompt_tokens_details.cached_tokens; the non-streaming
  wrappers read usage.cached_tokens, which does not exist, so every cache discount was missed.

tokens_cache_write and tokens_cache_write_1h are sent so the backend can add the provider's write premium (Anthropic
charges 1.25 times input for a 5-minute write and 2 times for a 1-hour write; backend
services/billing/cache_write_rates.py). An SDK from 13 Nov always sends tokens_cache_write for Anthropic: the backend
treats its absence as the older, wrong reading and corrects it.
"""
from typing import Any, NamedTuple


class Usage(NamedTuple):
    tokens_in: int           # all input tokens, cached and uncached
    tokens_cached: int       # cache reads, a part of tokens_in
    tokens_cache_write: int  # cache writes, a part of tokens_in
    tokens_cache_write_1h: int = 0  # the part of the writes kept for 1 hour (Anthropic charges more for these)


def _n(v: Any) -> int:
    # Numbers only: anything else (None, a missing field on a proxy object) counts as 0, never int()-coerced.
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0
    return max(0, int(v))


def _get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def anthropic(usage: Any) -> Usage:
    """input_tokens + cache_read_input_tokens + cache_creation_input_tokens is the whole input (Anthropic docs)."""
    inp, read, write = (_n(_get(usage, k)) for k in
                        ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    # usage.cache_creation splits the writes by lifetime; absent on older API versions, then all count as 5-minute.
    split = _get(usage, "cache_creation")
    write_1h = min(_n(_get(split, "ephemeral_1h_input_tokens")), write) if split is not None else 0
    return Usage(inp + read + write, read, write, write_1h)


def openai(usage: Any) -> Usage:
    """prompt_tokens already includes the cached part, reported under prompt_tokens_details.cached_tokens."""
    total = _n(_get(usage, "prompt_tokens"))
    details = _get(usage, "prompt_tokens_details")
    read = _n(_get(details, "cached_tokens")) if details is not None else 0
    return Usage(total, min(read, total), 0)


def openai_responses(usage: Any) -> Usage:
    """Responses API: input_tokens includes the cached part, reported under input_tokens_details.cached_tokens."""
    total = _n(_get(usage, "input_tokens"))
    details = _get(usage, "input_tokens_details")
    read = _n(_get(details, "cached_tokens")) if details is not None else 0
    return Usage(total, min(read, total), 0)


def bedrock(usage: dict) -> Usage:
    """Converse: inputTokens, cacheReadInputTokens, cacheWriteInputTokens, totalTokens.

    Whether inputTokens includes the cache tokens is decided from the response itself, not assumed: when totalTokens
    equals input + output + cache read + cache write, inputTokens left the cache tokens out and they are added back.
    When totalTokens equals input + output, inputTokens already held them. When neither holds (or there are no cache
    tokens), inputTokens is taken as the whole input, the reading that never prices real input at 0.
    """
    inp, out, read, write, total = (_n(usage.get(k)) for k in
                                    ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens",
                                     "totalTokens"))
    if (read or write) and total == inp + out + read + write:
        return Usage(inp + read + write, read, write)
    return Usage(inp, min(read, inp), min(write, max(inp - read, 0)))
