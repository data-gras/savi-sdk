import random
import string
import time
from unittest.mock import patch
import pytest
from savi.cache import CACHE_KEY_VERSION, ResponseCache, exact_key
from savi.context import start_run
from savi.pii import fingerprint


def test_get_returns_none_when_empty():
    cache = ResponseCache(scope="tenant")
    assert cache.get("some_fp", pii_flagged=False) is None


def test_set_then_get_returns_stored_value():
    cache = ResponseCache(scope="tenant")
    cache.set("fp1", pii_flagged=False, snapshot="the response")
    assert cache.get("fp1", pii_flagged=False) == "the response"


def test_get_never_returns_a_value_for_pii_flagged_lookup():
    """The core safety guarantee: even if a response WAS stored under this
    fingerprint (by an earlier non-PII call that happened to collide), a
    pii_flagged=True lookup must never receive it back — two different
    real prompts masking to the same template must never cross-contaminate."""
    cache = ResponseCache(scope="tenant")
    cache.set("fp_shared", pii_flagged=False, snapshot="cached for John")
    assert cache.get("fp_shared", pii_flagged=True) is None


def test_set_never_stores_a_pii_flagged_response():
    cache = ResponseCache(scope="tenant")
    cache.set("fp2", pii_flagged=True, snapshot="should not be stored")
    assert cache.get("fp2", pii_flagged=False) is None
    assert len(cache) == 0


def test_get_and_set_are_no_ops_for_empty_fingerprint():
    cache = ResponseCache(scope="tenant")
    cache.set("", pii_flagged=False, snapshot="x")
    assert len(cache) == 0
    assert cache.get("", pii_flagged=False) is None


def test_ttl_expiry():
    cache = ResponseCache(ttl_seconds=100.0, scope="tenant")
    cache.set("fp3", pii_flagged=False, snapshot="stale soon")
    with patch("time.monotonic", return_value=time.monotonic() + 1000):
        assert cache.get("fp3", pii_flagged=False) is None
    assert len(cache) == 0  # expired entry is evicted on read, not just hidden


def test_lru_eviction_at_max_size():
    cache = ResponseCache(max_size=2, scope="tenant")
    cache.set("a", False, "1")
    cache.set("b", False, "2")
    cache.set("c", False, "3")  # evicts "a" (least recently used)
    assert cache.get("a", False) is None
    assert cache.get("b", False) == "2"
    assert cache.get("c", False) == "3"


def test_get_refreshes_lru_order():
    cache = ResponseCache(max_size=2, scope="tenant")
    cache.set("a", False, "1")
    cache.set("b", False, "2")
    cache.get("a", False)       # "a" is now most-recently-used
    cache.set("c", False, "3")  # evicts "b", not "a"
    assert cache.get("a", False) == "1"
    assert cache.get("b", False) is None


def test_len_reflects_store_size():
    cache = ResponseCache(scope="tenant")
    assert len(cache) == 0
    cache.set("x", False, "1")
    assert len(cache) == 1


# ── Exact key and scope (13 Nov 2026) ──────────────────────────────────────
# Until 13 Nov the key was savi.pii.fingerprint(), a MinHash similarity
# signature: with a long system prompt, two prompts differing only in an
# account number shared a key in 296 of 300 local trials.

def _long_system_prompt(seed):
    rnd = random.Random(seed)
    vocab = ["".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 9))) for _ in range(2000)]
    return " ".join(rnd.choice(vocab) for _ in range(300))


def _req(sys_prompt, account):
    return ("gpt-4o", [{"role": "system", "content": sys_prompt},
                       {"role": "user", "content": f"What is the balance on account {account}?"}], {})


def test_fingerprint_still_collides_so_it_must_never_be_the_key():
    # Guards the reason for the change: if this ever stops colliding, the
    # test below still holds, but this documents why MinHash was dropped.
    hits = sum(fingerprint(_req(_long_system_prompt(s), "40918812")) == fingerprint(_req(_long_system_prompt(s), "40918813"))
               for s in range(50))
    assert hits > 25


def test_exact_key_differs_for_one_digit_in_300_trials():
    for s in range(300):
        p = _long_system_prompt(s)
        assert exact_key(_req(p, "40918812"), "tenant") != exact_key(_req(p, "40918813"), "tenant")


def test_one_digit_never_returns_another_customers_answer():
    cache = ResponseCache(scope="tenant")
    p = _long_system_prompt(7)
    cache.set(_req(p, "40918812"), False, "balance for 40918812")
    assert cache.get(_req(p, "40918813"), False) is None
    assert cache.get(_req(p, "40918812"), False) == "balance for 40918812"


def test_key_covers_every_request_part():
    base = ("gpt-4o", [{"role": "user", "content": "hi"}], {"temperature": 0, "tools": [{"name": "a"}]})
    variants = [
        ("gpt-4o-mini", base[1], base[2]),
        (base[0], [{"role": "user", "content": "hi "}], base[2]),
        (base[0], base[1], {"temperature": 0.1, "tools": [{"name": "a"}]}),
        (base[0], base[1], {"temperature": 0, "tools": [{"name": "b"}]}),
        (base[0], [{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}], base[2]),
    ]
    k = exact_key(base, "tenant")
    assert all(exact_key(v, "tenant") != k for v in variants)


def test_key_is_stable_for_the_same_request_and_ignores_dict_order():
    a = ("m", [{"role": "user", "content": "hi"}], {"temperature": 0, "top_p": 1})
    b = ("m", [{"content": "hi", "role": "user"}], {"top_p": 1, "temperature": 0})
    assert exact_key(a, "tenant") == exact_key(b, "tenant")


def test_key_includes_version_and_partition():
    r = ("m", [], {})
    assert exact_key(r, "tenant") != exact_key(r, "user:u1")
    assert len(exact_key(r, "tenant")) == 64 and CACHE_KEY_VERSION


def test_user_scope_is_the_default():
    assert ResponseCache().scope == "user"


def test_user_scope_without_a_user_caches_nothing():
    cache = ResponseCache()
    cache.set("req", False, "answer")
    assert len(cache) == 0
    assert cache.get("req", False) is None


def test_user_scope_keeps_each_users_answers_apart():
    cache = ResponseCache()
    with start_run("wf", user_id="alice"):
        cache.set("req", False, "alice's answer")
        assert cache.get("req", False) == "alice's answer"
    with start_run("wf", user_id="bob"):
        assert cache.get("req", False) is None
    with start_run("wf"):  # a run with no user
        assert cache.get("req", False) is None


def test_tenant_scope_shares_within_the_client():
    cache = ResponseCache(scope="tenant")
    with start_run("wf", user_id="alice"):
        cache.set("req", False, "faq answer")
    with start_run("wf", user_id="bob"):
        assert cache.get("req", False) == "faq answer"


def test_unknown_scope_is_rejected():
    with pytest.raises(ValueError):
        ResponseCache(scope="shared")


# ── Values that are not plain JSON (found by probing, 13 Nov 2026) ─────────

class _Truncating:
    def __init__(self, v):
        self.v = v

    def __str__(self):
        return "[1.0, 2.0, ..., 9.0]"   # how numpy prints a long array


class _Plain:
    pass


def test_value_with_lossy_str_is_not_cached():
    # str() would give two different arrays one key.
    cache = ResponseCache(scope="tenant")
    cache.set(("m", [], {"x": _Truncating([1, 2])}), False, "answer for [1, 2]")
    assert len(cache) == 0
    assert cache.get(("m", [], {"x": _Truncating([1, 9])}), False) is None


def test_object_with_default_repr_is_not_cached():
    # A default repr's memory address is reused after the object is freed.
    cache = ResponseCache(scope="tenant")
    cache.set(("m", [], {"o": _Plain()}), False, "first")
    assert cache.get(("m", [], {"o": _Plain()}), False) is None


def test_pydantic_message_in_history_keys_on_its_content():
    pydantic = pytest.importorskip("pydantic")

    class Msg(pydantic.BaseModel):
        role: str
        content: str

    a = ("m", [Msg(role="assistant", content="Account 40918812 has $10")], {})
    b = ("m", [Msg(role="assistant", content="Account 40918813 has $99")], {})
    a2 = ("m", [Msg(role="assistant", content="Account 40918812 has $10")], {})
    assert exact_key(a, "tenant") != exact_key(b, "tenant")
    assert exact_key(a, "tenant") == exact_key(a2, "tenant")


def test_pydantic_class_as_response_format_keys_on_its_schema():
    pydantic = pytest.importorskip("pydantic")

    class A(pydantic.BaseModel):
        balance: float

    class B(pydantic.BaseModel):
        balance: float
        currency: str

    assert exact_key(("m", [], {"response_format": A}), "tenant") != exact_key(("m", [], {"response_format": B}), "tenant")


def test_bytes_key_on_their_contents():
    assert exact_key(("m", [b"img-1"], {}), "tenant") != exact_key(("m", [b"img-2"], {}), "tenant")
    assert exact_key(("m", [b"img-1"], {}), "tenant") == exact_key(("m", [b"img-1"], {}), "tenant")


def test_int_and_bool_and_float_do_not_collide():
    keys = {exact_key(("m", [], {"n": v}), "tenant") for v in (1, True, 1.0, "1")}
    assert len(keys) == 4
