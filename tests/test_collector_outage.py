"""F23: calls held through an outage longer than 24 hours are stored through bulk import.

The stand-in applies SAVI's own rules: live ingest takes calls up to 24 hours old, bulk import only older ones;
a batch with no acceptable call is a 422, otherwise the refused ones are listed in `rejected`.
"""
import json
import logging
import socket
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from savi import collector
from savi.collector import AsyncEventEmitter

H = timedelta(hours=1)
M = timedelta(minutes=1)


class _Savi:
    def __init__(self):
        self.stored = {"/v1/events/ingest": [], "/v1/events/bulk-import": []}
        self.server_offset = timedelta(0)  # SAVI's clock minus this machine's clock
        self.down = False
        self.batch_sizes: list[int] = []
        savi = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                events = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["events"]
                savi.batch_sizes.append(len(events))
                if savi.down:
                    return self._send(503, {"detail": "down"})
                if len(events) > 500:  # SAVI's batch limit on both routes
                    return self._send(422, {"detail": "List should have at most 500 items"})
                now = datetime.now(timezone.utc) + savi.server_offset
                live = self.path == "/v1/events/ingest"
                good, rejected = [], []
                for i, e in enumerate(events):
                    age = now - datetime.fromisoformat(e["timestamp_utc"])
                    ok = (-5 * M <= age <= 24 * H) if live else (24 * H < age <= 400 * 24 * H)
                    if ok:
                        good.append(e["event_id"])
                    else:
                        rejected.append({"index": i, "event_id": e["event_id"],
                                         "reason": f"timestamp_utc {e['timestamp_utc']} is outside the allowed window"})
                if not good:
                    return self._send(422, {"detail": [{"msg": r["reason"]} for r in rejected]})
                savi.stored[self.path].extend(good)
                self._send(200, {"status": "success", "rejected": rejected})

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def ingest(self):
        return self.stored["/v1/events/ingest"]

    @property
    def bulk(self):
        return self.stored["/v1/events/bulk-import"]


@pytest.fixture
def savi():
    s = _Savi()
    yield s
    s.server.shutdown()
    s.server.server_close()


@pytest.fixture
def clock(monkeypatch):
    """This machine's clock as the collector sees it; tests move it forward instead of waiting."""
    state = {"ahead": timedelta(0)}
    monkeypatch.setattr(collector, "_now", lambda: datetime.now(timezone.utc) + state["ahead"])
    return state


def _event(event_id, age):
    return {"event_id": event_id, "timestamp_utc": (datetime.now(timezone.utc) - age).isoformat()}


def _emitter(url):
    return AsyncEventEmitter(endpoint=url, savi_key="sk_test", flush_interval_secs=999, send_now=False)


def test_a_30_hour_old_call_is_stored_through_bulk_import(savi):
    e = _emitter(savi.url)
    e.emit(_event("old", 30 * H))
    e.emit(_event("new", M))
    e.flush()
    assert savi.bulk == ["old"]
    assert savi.ingest == ["new"]
    assert e._pending() == 0


def test_calls_held_through_a_long_outage_are_all_stored(savi, clock):
    e = _emitter(savi.url)
    savi.down = True
    for i in range(3):
        e.emit(_event(f"during-{i}", (i + 1) * H))
    e.flush()
    assert e._pending() == 3 and savi.ingest == savi.bulk == []

    # 30 hours later SAVI is back. The calls are now 31 to 33 hours old, so live ingest would refuse them.
    clock["ahead"] = 30 * H
    savi.server_offset = 30 * H
    savi.down = False
    e.emit(_event("after", -30 * H + M))  # made one minute before SAVI came back, by the moved clock
    e.flush()
    assert sorted(savi.bulk) == ["during-0", "during-1", "during-2"]
    assert savi.ingest == ["after"]
    assert e._pending() == 0


def test_a_call_near_24_hours_waits_until_it_is_safely_older(savi, clock):
    e = _emitter(savi.url)
    e.emit(_event("edge", 24 * H - 2 * M))
    e.flush()
    assert savi.batch_sizes == [] and e._pending() == 1  # nothing sent while it is within 5 minutes of 24 hours

    clock["ahead"] = 8 * M
    savi.server_offset = 8 * M
    e.flush()
    assert savi.bulk == ["edge"] and e._pending() == 0


def test_savi_clock_ahead_moves_a_refused_call_to_bulk_import(savi, clock, caplog):
    savi.server_offset = 10 * M  # SAVI sees the call as 24h02m old and live ingest refuses it
    e = _emitter(savi.url)
    e.emit(_event("skewed", 23 * H + 52 * M))
    e.emit(_event("fresh", M))
    with caplog.at_level(logging.WARNING):
        e.flush()
    assert savi.ingest == ["fresh"]
    assert "not stored" not in caplog.text
    assert e._pending() == 1

    clock["ahead"] = 15 * M
    savi.server_offset = 25 * M
    e.flush()
    assert savi.bulk == ["skewed"] and e._pending() == 0


def test_a_whole_batch_refused_for_age_is_kept_too(savi, clock):
    savi.server_offset = 10 * M
    e = _emitter(savi.url)
    e.emit(_event("skewed", 23 * H + 52 * M))
    e.flush()  # every call refused: a 422
    assert e._pending() == 1
    clock["ahead"] = 15 * M
    savi.server_offset = 25 * M
    e.flush()
    assert savi.bulk == ["skewed"]


def test_savi_clock_behind_keeps_a_call_bulk_import_finds_too_young(savi, clock):
    savi.server_offset = -10 * M  # this machine says 24h06m, SAVI says 23h56m
    e = _emitter(savi.url)
    e.emit(_event("young", 24 * H + 6 * M))
    e.flush()
    assert savi.bulk == [] and e._pending() == 1
    clock["ahead"] = 15 * M
    savi.server_offset = 5 * M
    e.flush()
    assert savi.bulk == ["young"] and e._pending() == 0


def test_a_call_refused_for_another_reason_is_still_dropped_and_logged(savi, caplog):
    e = _emitter(savi.url)
    e.emit(_event("future", -2 * H))  # dated in the future: neither route takes it
    with caplog.at_level(logging.WARNING):
        e.flush()
    assert e._pending() == 0
    assert "status=422" in caplog.text


def test_bulk_import_down_keeps_old_calls(savi):
    e = _emitter(savi.url)
    savi.down = True
    e.emit(_event("old", 30 * H))
    e.flush()
    assert len(e._late) == 1
    savi.down = False
    e.flush()
    assert savi.bulk == ["old"]


def test_a_long_backlog_goes_in_batches_of_500(savi):
    e = _emitter(savi.url)
    e._late.extend(_event(f"b{i}", 30 * H) for i in range(1200))  # what a long outage leaves waiting
    e.flush(timeout=30)
    assert len(savi.bulk) == 1200 and e._pending() == 0
    assert max(savi.batch_sizes) <= 500
