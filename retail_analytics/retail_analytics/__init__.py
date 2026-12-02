"""Retail entrance analytics: detection, tracking, roles, occupancy, recording."""

from .config import AppConfig, load_config
from .types import CrossingEvent, OccupancySnapshot, VisitSession

__version__ = "1.0.0"
__all__ = ["AppConfig", "load_config", "CrossingEvent", "OccupancySnapshot", "VisitSession"]
