# savi/collector.py
import atexit
import json
import logging
import multiprocessing.util
import os
import threading
import time
import weakref
from collections import deque
from datetime import datetime, timedelta, timezone
import httpx

# Get a logger, never configure one - the host application decides
# whether/where this goes.
_log = logging.getLogger(__name__)

# Transport-level failures and these status codes are treated as transient -
# the batch is requeued instead of dropped. Everything else (401/403/422/etc.)
# is a permanent rejection (dead key, malformed event) that would just fail
# the same way again, so it's logged and dropped as before.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

# SAVI's live ingest takes calls up to 24 hours old; older ones go to bulk import, which takes only older ones.
# Calls within 5 minutes either side of 24 hours wait, so a small clock difference cannot send one to the wrong route.
_INGEST = "/v1/events/ingest"
_BULK = "/v1/events/bulk-import"
_LIVE_LIMIT = timedelta(hours=24)
_EDGE = timedelta(minutes=5)
_BULK_BATCH = 500  # bulk import's own batch limit
_WINDOW_REFUSAL = "outside the allowed window"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _age(event) -> "timedelta | None":
    """How old the call is by this machine's clock, or None when it has no readable timestamp."""
    ts = event.get("timestamp_utc") if isinstance(event, dict) else None
    if not isinstance(ts, str):
        return None
    try:
        when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return _now() - when


def _atexit_flush(ref: "weakref.ReferenceType") -> None:
    """Registered against a weakref, not a bound method, so an emitter
    built per-request doesn't stay alive for the whole process. No-op if
    it was already garbage collected."""
    emitter = ref()
    if emitter is not None:
        emitter.flush()


def _send_now_default() -> bool:
    """SAVI_SEND_NOW=1 sends each event before the call returns, SAVI_SEND_NOW=0 never does. Unset, it is on
    inside AWS Lambda, where a paused function never runs the background sender."""
    value = os.environ.get("SAVI_SEND_NOW", "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))


# Every live emitter, so a forked child can restart each one's sender.
_EMITTERS: "weakref.WeakSet[AsyncEventEmitter]" = weakref.WeakSet()


def _restart_all_after_fork() -> None:
    for emitter in list(_EMITTERS):
        emitter._after_fork()


if hasattr(os, "register_at_fork"):  # not on Windows, which has no fork
    os.register_at_fork(after_in_child=_restart_all_after_fork)


class AsyncEventEmitter:
    """Non-blocking emitter. <2ms P99. Ring buffer of 10K events."""
    def __init__(self, endpoint: str, savi_key: str,
                 batch_size: int = 100, flush_interval_secs: float = 5.0,
                 send_now: "bool | None" = None):
        self._endpoint       = endpoint
        self._savi_key       = savi_key
        self._batch_size     = batch_size
        self._flush_interval = flush_interval_secs
        self._send_now       = _send_now_default() if send_now is None else send_now
        self._buffer: deque[dict] = deque(maxlen=10_000)
        # Calls too old for live ingest (a long outage), sent to bulk import once safely past 24 hours.
        self._late: deque[dict] = deque(maxlen=10_000)
        self._lock   = threading.Lock()
        self._start_sender()
        # Best-effort: without this, a process that exits before the next
        # flush_interval tick loses whatever's still buffered.
        atexit.register(_atexit_flush, weakref.ref(self))
        _EMITTERS.add(self)

    def _start_sender(self) -> None:
        self._thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._thread.start()
        # multiprocessing children end with os._exit, which skips atexit; its finalizers still run.
        multiprocessing.util.Finalize(self, _atexit_flush, args=(weakref.ref(self),), exitpriority=10)

    def _after_fork(self) -> None:
        """In a forked child the sender thread is gone and the lock may be held by a thread that no longer exists.
        Events buffered before the fork are the parent's to send, so the child starts empty."""
        self._lock = threading.Lock()
        self._buffer.clear()
        self._late.clear()
        self._start_sender()
        # A multiprocessing child clears its finalizers after the fork, so register again once it has.
        multiprocessing.util.register_after_fork(self, AsyncEventEmitter._register_finalizer)

    def _register_finalizer(self) -> None:
        multiprocessing.util.Finalize(self, _atexit_flush, args=(weakref.ref(self),), exitpriority=10)

    def emit(self, event: dict) -> None:
        with self._lock:
            self._buffer.append(event)
        if self._send_now:
            self.flush()

    def flush(self, timeout: float = 5.0) -> None:
        """Synchronously drain whatever's buffered at call time (not a
        retry loop chasing an outage). Blocks up to `timeout`. Runs
        automatically at process exit; call directly for an explicit
        shutdown hook or in tests.

        Stops after the first attempt that makes no progress, since
        _flush() has no backoff of its own and retrying a real outage in
        a tight loop would just busy-spin for the full timeout."""
        with self._lock:
            pending, late = len(self._buffer), len(self._late)
        attempts = -(-pending // self._batch_size) + -(-late // _BULK_BATCH) + 1  # ceil division
        deadline = time.monotonic() + timeout
        for _ in range(attempts):
            if time.monotonic() >= deadline:
                return
            before = self._pending()
            self._flush()
            if self._pending() >= before:  # no progress: a batch failed, or only calls waiting out the 24-hour edge
                return

    def _pending(self) -> int:
        with self._lock:
            return len(self._buffer) + len(self._late)

    def _flush_loop(self) -> None:
        while True:
            time.sleep(self._flush_interval)
            try:
                self._flush()
            except Exception:
                # The sender must outlive any one bad batch, or nothing is sent until restart.
                _log.warning("savi-sdk: unexpected error while sending events", exc_info=True)

    def _flush(self) -> None:
        with self._lock:
            batch = [self._buffer.popleft()
                     for _ in range(min(self._batch_size, len(self._buffer)))]
        batch = self._sendable(batch) if batch else []
        live = []
        for event in batch:
            age = _age(event)
            if age is not None and age >= _LIVE_LIMIT - _EDGE:
                with self._lock:
                    self._late.append(event)
            else:
                live.append(event)
        if live:
            self._post(_INGEST, live)
        self._flush_late()

    def _flush_late(self) -> None:
        with self._lock:
            ready, waiting = [], deque(maxlen=self._late.maxlen)
            for event in self._late:
                age = _age(event)
                if len(ready) < _BULK_BATCH and age is not None and age > _LIVE_LIMIT + _EDGE:
                    ready.append(event)
                else:
                    waiting.append(event)
            self._late = waiting
        if ready:
            self._post(_BULK, ready)

    def _post(self, path: str, batch: list[dict]) -> None:
        # A non-2xx response never raises (this must not block user code),
        # but is always logged so "why is nothing showing up in SAVI"
        # leads back here. Transient failures (transport errors, or
        # _RETRYABLE_STATUS) are requeued; permanent rejections (401/403/
        # 422/...) are dropped since retrying won't fix them. Requeued
        # batches keep their event_id, so a duplicate delivery is a no-op
        # server-side (ingest and bulk import dedup on event_id).
        try:
            resp = httpx.post(
                f"{self._endpoint}{path}",
                json={"events": batch},
                headers={"Authorization": f"Bearer {self._savi_key}"},
                timeout=5.0,
            )
            if resp.status_code >= 400:
                if resp.status_code == 422 and _WINDOW_REFUSAL in str(resp.text):
                    # Every call was refused, at least one for its age: keep those that the other route will take.
                    batch = [e for e in batch if not self._rescue(path, e)]
                    if not batch:
                        return
                _log.warning(
                    "savi-sdk: ingest rejected %d event(s) - status=%d endpoint=%s body=%s",
                    len(batch), resp.status_code, self._endpoint, resp.text[:500],
                )
                if resp.status_code in _RETRYABLE_STATUS:
                    self._requeue(path, batch)
            else:
                self._log_rejected(resp, path, batch)
        except httpx.RequestError as exc:
            _log.warning(
                "savi-sdk: failed to reach %s while flushing %d event(s) - %s: %s",
                self._endpoint, len(batch), type(exc).__name__, exc,
            )
            self._requeue(path, batch)
        except Exception as exc:
            # Not a network fault, so resending would fail the same way.
            _log.warning("savi-sdk: dropped %d event(s) after an unexpected error - %s: %s",
                         len(batch), type(exc).__name__, exc)

    def _rescue(self, path: str, event) -> bool:
        """A call refused for its age, kept for bulk import when the clocks of this machine and SAVI differ.
        Live ingest refused one at least 23 hours old: bulk import takes it once past 24 hours. Bulk import
        refused one under 25 hours old: it is still too young by SAVI's clock, so try again later."""
        age = _age(event)
        if age is None:
            return False
        if (path == _INGEST and age >= timedelta(hours=23)) or (path == _BULK and age < timedelta(hours=25)):
            with self._lock:
                self._late.append(event)
            return True
        return False

    @staticmethod
    def _sendable(batch: list[dict]) -> list[dict]:
        """Drop events that cannot be sent as JSON (a datetime, a NaN) so the rest of the batch still goes.
        Same settings as httpx's encoder. The log names the event, never its content."""
        good = []
        for event in batch:
            try:
                json.dumps(event, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                event_id = event.get("event_id") if isinstance(event, dict) else None
                _log.warning("savi-sdk: event %s not sent, it is not valid JSON - %s",
                             event_id or "(no event_id)", exc)
                continue
            good.append(event)
        return good

    def _log_rejected(self, resp, path: str = _INGEST, batch: "list[dict] | None" = None) -> None:
        """A backend from 13 Nov 2026 stores the valid events of a batch and lists the invalid ones. They are not
        resent (the same event would fail the same way), except one refused for its age that the other route
        takes; each other is logged once with its reason."""
        try:
            body = resp.json()
        except Exception:
            return
        rejected = body.get("rejected") if isinstance(body, dict) else None
        if not rejected:
            return
        logged = 0
        for r in rejected:
            index = r.get("index")
            if (batch and _WINDOW_REFUSAL in str(r.get("reason")) and isinstance(index, int)
                    and 0 <= index < len(batch) and self._rescue(path, batch[index])):
                continue
            if logged < 20:
                _log.warning("savi-sdk: event %s not stored - %s", r.get("event_id") or f"#{index}", r.get("reason"))
            logged += 1
        if logged > 20:
            _log.warning("savi-sdk: %d more event(s) not stored", logged - 20)

    def _requeue(self, path: str, batch: list[dict]) -> None:
        """Put a transiently-failed batch back at the front of its queue
        (order-preserving) so it's sent again first. Still bounded by the
        queue's own maxlen, so a prolonged outage can still age events out."""
        with self._lock:
            (self._late if path == _BULK else self._buffer).extendleft(reversed(batch))
