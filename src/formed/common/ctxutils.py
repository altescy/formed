import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import TypeVar

from formed.types import SupportsClosing

T = TypeVar("T")


@contextmanager
def cleanup_stack() -> Iterator[ExitStack]:
    """Run cleanup callbacks in reverse order, preserving any exception from the body."""
    stack = ExitStack()
    try:
        yield stack
    except BaseException as error:
        try:
            stack.close()
        except BaseException as cleanup_error:
            error.add_note(f"Cleanup also failed: {cleanup_error!r}")
            logging.getLogger(__name__).exception("Cleanup failed while handling %s", type(error).__name__)
        raise
    else:
        stack.close()


@contextmanager
def closing(thing: T) -> Iterator[T]:
    try:
        yield thing
    finally:
        if isinstance(thing, SupportsClosing):
            thing.close()
