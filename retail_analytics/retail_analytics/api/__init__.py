from .store import JsonlStore

__all__ = ["JsonlStore", "create_app", "serve"]


def __getattr__(name):
    # Import Flask lazily: the pipeline must run on a box with no web stack.
    if name in ("create_app", "serve"):
        from . import server
        return getattr(server, name)
    raise AttributeError(name)
