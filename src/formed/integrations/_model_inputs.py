from typing import TypeVar

_BatchT = TypeVar("_BatchT")


def identity(batch: _BatchT) -> _BatchT:
    """Use the complete batch when it already matches the model's input type."""
    return batch
