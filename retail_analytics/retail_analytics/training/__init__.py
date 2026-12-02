from .data import Sample, collect_samples, group_split, sample_group

__all__ = ["Sample", "collect_samples", "group_split", "sample_group", "TrainConfig", "train"]


def __getattr__(name):
    if name in ("TrainConfig", "train"):
        from . import train as module
        return getattr(module, name)
    raise AttributeError(name)
