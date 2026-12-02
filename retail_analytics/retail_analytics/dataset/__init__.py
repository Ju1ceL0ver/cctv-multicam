from .harvest_crops import harvest_crops, harvest_directory
from .rtsp_collector import CollectorConfig, collect

__all__ = ["CollectorConfig", "collect", "harvest_crops", "harvest_directory",
           "create_labeler_app"]


def __getattr__(name):
    if name == "create_labeler_app":
        from .labeler import create_app
        return create_app
    raise AttributeError(name)
