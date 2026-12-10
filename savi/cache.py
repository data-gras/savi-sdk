# savi/cache.py
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

_log = logging.getLogger(__name__)

# Bump when the key's inputs or encoding change, so entries made under an
# older rule can never answer a lookup made under a newer one.
CACHE_KEY_VERSION = "2"

CACHE_SCOPES = ("user", "tenant")


class Uncacheable(Exception):
    """The request holds a value that cannot be encoded exactly."""


def _canon(value: Any) -> Any:
    # str() is never used: it can hide contents (numpy prints "..." for a long
    # array) or repeat (a default repr's memory address is reused), and either
    # would give two different requests one key.
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise Uncacheable("non-string dict key")
        return {k: _canon(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_sha256__": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, type):
        # A class, e.g. response_format=MyPydanticModel: its fields decide the answer, so key on its JSON schema.
        schema = getattr(value, "model_json_schema", None)
        if callable(schema):
            return {"__class__": value.__qualname__, "schema": _canon(schema())}
        raise Uncacheable(f"class {value.__qualname__}")
    dump = getattr(value, "model_dump", None)  # pydantic models (provider SDK message objects)
    if callable(dump):
        return {"__type__": type(value).__qualname__, "v": _canon(dump(mode="json"))}
    import dataclasses
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"__type__": type(value).__qualname__, "v": _canon(dataclasses.asdict(value))}
    raise Uncacheable(type(value).__qualname__)


def exact_key(request: Any, partition: str) -> str:
    """SHA-256 of the canonical request plus its partition and the key
    version. Any change to any input (one digit of an account number, a
    tool definition, a setting) gives a different key.

    Raises Uncacheable for a value it cannot encode exactly; the cache then
    skips the call rather than guess.
    """
    canonical = json.dumps(
        [CACHE_KEY_VERSION, partition, _canon(request)],
        sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """In-memory, per-process cache letting a wrapper replay a prior LLM
    response instead of calling the provider again. Opt-in only (see
    enable_cache on the client constructors): replaying a cached response
    changes what production code sees, so it is never a silent default.

    Exact match only. The key is a SHA-256 of the whole raw request (model,
    every message including the system prompt and retrieved text, tools and
    settings), see exact_key(). Until 13 Nov 2026 the key was the MinHash
    similarity fingerprint from savi.pii, which gave two prompts differing
    only in an account number the same key; that fingerprint is now used
    only to group similar prompts in telemetry.

    scope decides who may receive a cached answer:
      "user"   (default) only the user named in the active savi SpanContext.
               A call with no user_id in context is not cached at all.
      "tenant" anyone using this client. Use it only for answers that do not
               depend on who asks (a public FAQ, say).
    A cache never spans clients, so it never spans tenants.

    pii_flagged prompts are never cached (read or write).

    Cached answers are held in the app's memory and can contain sensitive
    text: they need the same access and retention care as the app's own data.

    Bounded (max_size, LRU eviction) and TTL-expiring. The expiry limits how
    stale an answer can be; it does not make reusing it correct.
    """

    def __init__(self, ttl_seconds: float = 300.0, max_size: int = 1000, scope: str = "user"):
        if scope not in CACHE_SCOPES:
            raise ValueError(f"cache_scope must be one of {CACHE_SCOPES}, got {scope!r}")
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._scope = scope
        self._store: "OrderedDict[str, tuple[Any, float]]" = OrderedDict()
        self._lock = threading.Lock()
        self._warned_no_user = False

    @property
    def scope(self) -> str:
        return self._scope

    def key(self, request: Any) -> str:
        """The exact key for this request in this cache's scope, or '' when
        the request must not be cached (user scope with no known user)."""
        if request is None or request == "":
            return ""
        try:
            return self._key(request)
        except Uncacheable as exc:
            _log.debug("savi cache: request not cached, %s cannot be encoded exactly", exc)
            return ""

    def _key(self, request: Any) -> str:
        if self._scope == "tenant":
            return exact_key(request, "tenant")
        from savi.context import get_current_context
        ctx = get_current_context()
        user_id = ctx.user_id if ctx is not None else None
        if not user_id:
            if not self._warned_no_user:
                self._warned_no_user = True
                _log.warning(
                    "savi cache: scope is 'user' but no user_id is in the savi context, so this call "
                    "is not cached. Wrap calls in savi.start_run(..., user_id=...) or pass "
                    "cache_scope='tenant' for answers that do not depend on who asks."
                )
            return ""
        return exact_key(request, f"user:{user_id}")

    def get(self, request: Any, pii_flagged: bool) -> Optional[Any]:
        if pii_flagged:
            return None
        k = self.key(request)
        if not k:
            return None
        with self._lock:
            entry = self._store.get(k)
            if entry is None:
                return None
            snapshot, expires_at = entry
            if time.monotonic() >= expires_at:
                del self._store[k]
                return None
            self._store.move_to_end(k)
            return snapshot

    def set(self, request: Any, pii_flagged: bool, snapshot: Any) -> None:
        if pii_flagged:
            return
        k = self.key(request)
        if not k:
            return
        with self._lock:
            self._store[k] = (snapshot, time.monotonic() + self._ttl)
            self._store.move_to_end(k)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
