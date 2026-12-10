import json
import os
from unittest.mock import MagicMock, patch

import pytest

from savi.judge import (
    RUBRICS, RubricEvaluator, RubricResult, SampledEvaluator, _parse_rubric_reply,
)

_GROUNDED_LABELS = RUBRICS["groundedness"][1]


def _ollama(reply: str):
    resp = MagicMock()
    resp.json.return_value = {"response": reply}
    resp.raise_for_status.return_value = None
    return patch("savi.judge.httpx.post", return_value=resp)


def _evaluate(rubric="relevance", **overrides):
    kwargs = dict(rubric=rubric, prompt="p", response="r", backend="local", model="m")
    kwargs.update(overrides)
    return RubricEvaluator().evaluate(**kwargs)


# ── parsing ──────────────────────────────────────────────────────────────────

def test_parse_returns_score_and_label():
    assert _parse_rubric_reply('{"score": 4, "label": "grounded"}', _GROUNDED_LABELS) == (4, "grounded")


def test_parse_keeps_score_but_drops_a_label_outside_the_rubric():
    assert _parse_rubric_reply('{"score": 4, "label": "great"}', _GROUNDED_LABELS) == (4, None)


@pytest.mark.parametrize("reply", ["nope", '{"label": "grounded"}', '{"score": 9, "label": "grounded"}', ""])
def test_parse_unusable_reply_is_none_none(reply):
    assert _parse_rubric_reply(reply, _GROUNDED_LABELS) == (None, None)


def test_parse_tolerates_prose_around_the_json():
    assert _parse_rubric_reply('Sure: {"score": 1, "label": "Ungrounded"} done', _GROUNDED_LABELS) == (1, "ungrounded")


# ── evaluate ─────────────────────────────────────────────────────────────────

def test_evaluate_returns_only_rubric_score_and_label():
    with _ollama('{"score": 5, "label": "relevant", "explanation": "quotes the prompt: SECRET"}'):
        result = _evaluate("relevance")
    assert result == RubricResult("relevance", 5, "relevant")
    assert "SECRET" not in repr(result)


def test_groundedness_without_context_is_not_scored():
    with _ollama('{"score": 5, "label": "grounded"}') as post:
        assert _evaluate("groundedness") is None
    post.assert_not_called()


def test_groundedness_prompt_carries_the_context_and_the_rubric_labels():
    with _ollama('{"score": 1, "label": "ungrounded"}') as post:
        result = _evaluate("groundedness", context="Refunds within 30 days.")
    assert result == RubricResult("groundedness", 1, "ungrounded")
    sent = post.call_args.kwargs["json"]["prompt"]
    assert "Refunds within 30 days." in sent and "ungrounded" in sent


def test_unknown_rubric_is_none_without_calling_the_judge():
    with _ollama("{}") as post:
        assert _evaluate("vibes") is None
    post.assert_not_called()


def test_judge_failure_returns_none_never_raises():
    with patch("savi.judge.httpx.post", side_effect=ConnectionError("down")):
        assert _evaluate("pass_fail") is None


def test_unknown_backend_returns_none():
    assert _evaluate("pass_fail", backend="nope") is None


# ── sampling ─────────────────────────────────────────────────────────────────

def _sampled(rate, draw):
    inner = MagicMock(spec=RubricEvaluator)
    inner.evaluate.return_value = RubricResult("pass_fail", 5, "pass")
    return SampledEvaluator(inner, sample_rate=rate, rng=lambda: draw), inner


def test_default_rate_is_off_and_never_calls_the_judge():
    inner = MagicMock(spec=RubricEvaluator)
    sampled = SampledEvaluator(inner)
    assert all(sampled.evaluate("pass_fail", "p", "r") is None for _ in range(50))
    inner.evaluate.assert_not_called()


def test_draw_under_the_rate_is_judged():
    sampled, inner = _sampled(0.05, 0.04)
    assert sampled.evaluate("pass_fail", "p", "r") is not None
    inner.evaluate.assert_called_once()


def test_draw_at_or_over_the_rate_is_skipped():
    sampled, inner = _sampled(0.05, 0.05)
    assert sampled.evaluate("pass_fail", "p", "r") is None
    inner.evaluate.assert_not_called()


def test_full_rate_judges_everything():
    sampled, _ = _sampled(1.0, 0.999)
    assert sampled.evaluate("pass_fail", "p", "r") is not None


@pytest.mark.parametrize("rate", [-0.1, 1.1])
def test_invalid_rate_is_rejected(rate):
    with pytest.raises(ValueError):
        SampledEvaluator(MagicMock(spec=RubricEvaluator), sample_rate=rate)


# ── golden set: agreement with human labels, needs a real judge ──────────────
# Skipped unless a local judge is configured:
#   SAVI_JUDGE_GOLDEN_MODEL=<ollama model>  [SAVI_JUDGE_GOLDEN_URL=http://host:11434]

with open(os.path.join(os.path.dirname(__file__), "golden", "groundedness.json"), encoding="utf-8") as _f:
    _GOLDEN = json.load(_f)


@pytest.mark.skipif(not os.environ.get("SAVI_JUDGE_GOLDEN_MODEL"), reason="needs a real judge model")
def test_judge_agrees_with_human_labels_on_the_golden_set():
    evaluator = RubricEvaluator(timeout=120)
    hits = 0
    for case in _GOLDEN:
        result = evaluator.evaluate(
            "groundedness", case["prompt"], case["response"], backend="local",
            model=os.environ["SAVI_JUDGE_GOLDEN_MODEL"], context=case["context"],
            ollama_url=os.environ.get("SAVI_JUDGE_GOLDEN_URL", "http://localhost:11434"),
        )
        verdict = None if result is None else result.score >= 3
        hits += verdict == case["grounded"]
    agreement = hits / len(_GOLDEN)
    print(f"judge agreement with human labels: {agreement:.0%} over {len(_GOLDEN)} cases")
    assert agreement >= 0.80


def test_golden_set_is_balanced_and_well_formed():
    assert len(_GOLDEN) >= 10
    assert {c["grounded"] for c in _GOLDEN} == {True, False}
    assert all({"prompt", "context", "response", "grounded"} <= set(c) for c in _GOLDEN)
