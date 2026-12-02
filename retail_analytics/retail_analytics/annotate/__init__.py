from .boxes import Box, read_yolo_labels, suppress_duplicates, write_yolo_labels
from .export import export_dataset, group_split, reviewed_pairs
from .train_detector import DetectorTrainConfig, build_train_kwargs

__all__ = ["Box", "read_yolo_labels", "suppress_duplicates", "write_yolo_labels",
           "export_dataset", "group_split", "reviewed_pairs", "DetectorTrainConfig",
           "build_train_kwargs", "create_app"]


def __getattr__(name):
    if name == "create_app":
        from .web import create_app
        return create_app
    raise AttributeError(name)
