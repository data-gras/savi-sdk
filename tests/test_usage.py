"""Provider usage normalised to SAVI's rule: tokens_in is all input, tokens_cached a part of it (13 Nov 2026)."""
from types import SimpleNamespace as NS

from savi import usage


def test_anthropic_adds_reads_and_writes():
    assert usage.anthropic(NS(input_tokens=200, cache_read_input_tokens=8000, cache_creation_input_tokens=1500)) == (9700, 8000, 1500, 0)


def test_anthropic_with_no_cache_fields():
    assert usage.anthropic(NS(input_tokens=200)) == (200, 0, 0, 0)


def test_openai_reads_prompt_tokens_details():
    u = NS(prompt_tokens=10_000, completion_tokens=50, prompt_tokens_details=NS(cached_tokens=8192))
    assert usage.openai(u) == (10_000, 8192, 0, 0)


def test_openai_without_details_or_with_none():
    assert usage.openai(NS(prompt_tokens=100)) == (100, 0, 0, 0)
    assert usage.openai(NS(prompt_tokens=100, prompt_tokens_details=None)) == (100, 0, 0, 0)
    assert usage.openai(NS(prompt_tokens=100, prompt_tokens_details=NS(cached_tokens=None))) == (100, 0, 0, 0)


def test_openai_the_old_field_is_ignored():
    # usage.cached_tokens is not an OpenAI field; the old code read it and always got 0.
    assert usage.openai(NS(prompt_tokens=100, cached_tokens=99)) == (100, 0, 0, 0)


def test_openai_cached_never_exceeds_prompt():
    assert usage.openai(NS(prompt_tokens=10, prompt_tokens_details=NS(cached_tokens=50))).tokens_cached == 10


def test_bedrock_input_excluding_cache_is_detected_from_total():
    u = {"inputTokens": 200, "outputTokens": 80, "cacheReadInputTokens": 8000, "cacheWriteInputTokens": 1500,
         "totalTokens": 200 + 80 + 8000 + 1500}
    assert usage.bedrock(u) == (9700, 8000, 1500, 0)


def test_bedrock_input_including_cache_is_detected_from_total():
    u = {"inputTokens": 9700, "outputTokens": 80, "cacheReadInputTokens": 8000, "cacheWriteInputTokens": 1500,
         "totalTokens": 9780}
    assert usage.bedrock(u) == (9700, 8000, 1500, 0)


def test_bedrock_without_total_never_prices_input_at_zero():
    u = {"inputTokens": 200, "outputTokens": 80, "cacheReadInputTokens": 8000}
    t = usage.bedrock(u)
    assert t.tokens_in - t.tokens_cached >= 0 and t.tokens_cached <= t.tokens_in


def test_bedrock_with_no_cache():
    assert usage.bedrock({"inputTokens": 50, "outputTokens": 5, "totalTokens": 55}) == (50, 0, 0, 0)


def test_non_numbers_count_as_zero():
    assert usage.anthropic(NS(input_tokens="12", cache_read_input_tokens=object(), cache_creation_input_tokens=True)) == (0, 0, 0, 0)


def test_anthropic_splits_one_hour_writes():
    u = NS(input_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=3000,
           cache_creation=NS(ephemeral_5m_input_tokens=1000, ephemeral_1h_input_tokens=2000))
    assert usage.anthropic(u) == (3010, 0, 3000, 2000)


def test_anthropic_one_hour_never_exceeds_writes():
    u = NS(input_tokens=10, cache_creation_input_tokens=100, cache_creation=NS(ephemeral_1h_input_tokens=999))
    assert usage.anthropic(u).tokens_cache_write_1h == 100
