"""Everything the pipeline produces leaves through an EventSink."""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from ..types import CrossingEvent, OccupancySnapshot, VisitSession

LOGGER = logging.getLogger(__name__)


@runtime_checkable
class EventSink(Protocol):
    def on_event(self, event: CrossingEvent) -> None: ...
    def on_session(self, session: VisitSession) -> None: ...
    def on_occupancy(self, snapshot: OccupancySnapshot) -> None: ...
    def close(self) -> None: ...


class BaseSink:
    """No-op defaults so a sink only implements what it cares about."""

    def on_event(self, event: CrossingEvent) -> None: ...
    def on_session(self, session: VisitSession) -> None: ...
    def on_occupancy(self, snapshot: OccupancySnapshot) -> None: ...
    def close(self) -> None: ...


class SinkGroup(BaseSink):
    """Fan out to several sinks; one failing sink never stops the others."""

    def __init__(self, sinks: list) -> None:
        self.sinks = list(sinks)

    def _fan(self, method: str, *args) -> None:
        for sink in self.sinks:
            try:
                getattr(sink, method)(*args)
            except Exception as error:
                LOGGER.error("%s.%s failed: %s", type(sink).__name__, method, error)

    def on_event(self, event) -> None:
        self._fan("on_event", event)

    def on_session(self, session) -> None:
        self._fan("on_session", session)

    def on_occupancy(self, snapshot) -> None:
        self._fan("on_occupancy", snapshot)

    def close(self) -> None:
        self._fan("close")
