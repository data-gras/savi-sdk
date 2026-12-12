"""Claude's messages.stream(): one event when the stream ends, fails or is closed, however the caller reads it.

Anthropic's MessageStream reads the raw server events from its _raw_stream. SAVI swaps that for its own stream
counter (savi/streaming.py), so iterating, text_stream, until_done() and get_final_message() are all counted. If a
future anthropic release renames _raw_stream, the call still works and is not counted.
"""
import logging

from savi import streaming

_log = logging.getLogger(__name__)


def _swap(message_stream, wrap) -> None:
    raw = getattr(message_stream, "_raw_stream", None)
    if raw is None:
        _log.warning("savi: this anthropic version's messages.stream() cannot be counted; the call still works")
        return
    try:
        message_stream._raw_stream = wrap(raw)
    except Exception:
        _log.debug("savi.anthropic_stream: could not wrap the stream", exc_info=True)


class StreamManager:
    """Stands in for Anthropic's MessageStreamManager or AsyncMessageStreamManager.

    before / abefore run when the stream is opened: the policy check, which may stop the call. Anthropic's manager is
    made only after it passes (open_manager), so a blocked async call leaves no request un-awaited.
    """

    def __init__(self, open_manager, wrap, before=None, abefore=None):
        self._open_manager = open_manager
        self._made = None
        self._wrap = wrap
        self._before = before
        self._abefore = abefore

    @property
    def _manager(self):
        if self._made is None:
            self._made = self._open_manager()
        return self._made

    def __enter__(self):
        if self._before is not None:
            self._before()
        stream = self._manager.__enter__()
        _swap(stream, self._wrap)
        return stream

    def __exit__(self, *exc_info):
        return self._manager.__exit__(*exc_info)

    async def __aenter__(self):
        if self._abefore is not None:
            await self._abefore()
        stream = await self._manager.__aenter__()
        _swap(stream, self._wrap)
        return stream

    async def __aexit__(self, *exc_info):
        return await self._manager.__aexit__(*exc_info)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._manager, name)


def wrapper_for(*, model, emit, tenant, team, fp, pii_flagged, pii_types, workload_type, is_async):
    def wrap(raw):
        return streaming.track_stream(raw, provider="anthropic", model=model, emit=emit, tenant=tenant, team=team,
                                      fp=fp, pii_flagged=pii_flagged, pii_types=pii_types,
                                      workload_type=workload_type, is_async=is_async,
                                      observe=streaming.observe_anthropic)
    return wrap
