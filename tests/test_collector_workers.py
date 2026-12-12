"""F19: calls made in worker processes and in AWS Lambda reach SAVI.

The worker tests fork real processes, so they run only where fork exists (Linux, macOS).
"""
import json
import multiprocessing
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from savi import collector
from savi.collector import AsyncEventEmitter

fork_only = pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs fork")


class _Ingest:
    """A local stand-in for SAVI's ingest route that records every event_id it is sent."""

    def __init__(self):
        self.ids: list[str] = []
        lock = threading.Lock()
        received = self.ids

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    received.extend(e["event_id"] for e in body["events"])
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ingest():
    server = _Ingest()
    yield server
    server.close()


_EMITTER: AsyncEventEmitter | None = None


def _emit_ids(prefix: str, n: int) -> None:
    for i in range(n):
        _EMITTER.emit({"event_id": f"{prefix}{i}"})


def _pool_call(i: int) -> int:
    _EMITTER.emit({"event_id": f"pool{i}"})
    return i


def _emit_then_wait_for_sender() -> None:
    import os
    _EMITTER.emit({"event_id": "child-thread"})
    time.sleep(1.5)
    os._exit(0)  # skips the exit-time send, so only the sender thread can have delivered it


def _own_emitter_in_worker(url: str) -> None:
    worker = AsyncEventEmitter(endpoint=url, savi_key="sk_test", flush_interval_secs=999, send_now=False)
    worker.emit({"event_id": "built-in-worker"})


def _emitter(url: str, interval: float = 999, **kw) -> AsyncEventEmitter:
    global _EMITTER
    _EMITTER = AsyncEventEmitter(endpoint=url, savi_key="sk_test", flush_interval_secs=interval, **kw)
    return _EMITTER


@fork_only
def test_a_worker_process_sends_its_calls_and_not_the_parents(ingest):
    emitter = _emitter(ingest.url, send_now=False)
    _emit_ids("parent", 3)  # still buffered when the child is forked
    child = multiprocessing.get_context("fork").Process(target=_emit_ids, args=("child", 5))
    child.start()
    child.join(30)
    assert child.exitcode == 0
    emitter.flush()
    assert sorted(ingest.ids) == sorted([f"parent{i}" for i in range(3)] + [f"child{i}" for i in range(5)])


@fork_only
def test_every_call_from_a_pool_of_workers_arrives(ingest):
    _emitter(ingest.url, send_now=False)
    pool = multiprocessing.get_context("fork").Pool(4)
    try:
        assert sorted(pool.map(_pool_call, range(40))) == list(range(40))
    finally:
        pool.close()
        pool.join()
    assert sorted(ingest.ids) == sorted(f"pool{i}" for i in range(40))


@pytest.mark.parametrize("method", [m for m in ("fork", "spawn") if m in multiprocessing.get_all_start_methods()])
def test_a_client_built_inside_a_worker_sends_before_the_worker_ends(ingest, method):
    child = multiprocessing.get_context(method).Process(target=_own_emitter_in_worker, args=(ingest.url,))
    child.start()
    child.join(60)
    assert child.exitcode == 0
    assert ingest.ids == ["built-in-worker"]


@fork_only
def test_the_sender_runs_inside_a_worker(ingest):
    _emitter(ingest.url, interval=0.1, send_now=False)
    child = multiprocessing.get_context("fork").Process(target=_emit_then_wait_for_sender)
    child.start()
    child.join(30)
    assert child.exitcode == 0
    assert ingest.ids == ["child-thread"]


@fork_only
def test_a_worker_does_not_hang_when_the_parent_held_the_lock(ingest):
    emitter = _emitter(ingest.url, send_now=False)
    child = multiprocessing.get_context("fork").Process(target=_emit_ids, args=("locked", 1))
    with emitter._lock:
        child.start()
    child.join(15)
    if child.is_alive():
        child.kill()
        pytest.fail("the worker hung on a lock held at fork time")
    assert ingest.ids == ["locked0"]


def test_send_now_sends_before_emit_returns(ingest):
    _emitter(ingest.url, send_now=True)
    _emit_ids("now", 2)
    assert ingest.ids == ["now0", "now1"]


def test_send_now_never_raises_and_gives_up_in_bounded_time():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    emitter = _emitter(f"http://127.0.0.1:{closed}", send_now=True)
    started = time.monotonic()
    emitter.emit({"event_id": "nobody-listening"})
    assert time.monotonic() - started < 6
    assert len(emitter._buffer) == 1  # kept for the next try


@pytest.mark.parametrize("env,expected", [
    ({}, False),
    ({"AWS_LAMBDA_FUNCTION_NAME": "my-fn"}, True),
    ({"AWS_LAMBDA_FUNCTION_NAME": "my-fn", "SAVI_SEND_NOW": "0"}, False),
    ({"SAVI_SEND_NOW": "1"}, True),
    ({"SAVI_SEND_NOW": "true"}, True),
])
def test_send_now_setting(monkeypatch, env, expected):
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.delenv("SAVI_SEND_NOW", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert collector._send_now_default() is expected
    assert AsyncEventEmitter(endpoint="http://x", savi_key="k", flush_interval_secs=999)._send_now is expected
