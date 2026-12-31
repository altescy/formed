"""Workflow caches for step results and session state.

This module provides caching backends for storing and retrieving workflow step
results. Multiple cache implementations are available for different use cases.

Available Caches:
    - EmptyWorkflowCache: No-op cache that never stores results
    - MemoryWorkflowCache: In-memory cache for development/testing
    - FilesystemWorkflowCache: Persistent file-based cache (default)

Examples:
    >>> from formed.workflow.cache import FilesystemWorkflowCache
    >>>
    >>> # Create filesystem cache
    >>> cache = FilesystemWorkflowCache(".formed/cache")
    >>>
    >>> # Check if step result is cached
    >>> if step_info in cache:
    ...     result = cache[step_info]
    ... else:
    ...     result = execute_step()
    ...     cache[step_info] = result

"""

import shutil
import tempfile
from collections.abc import Iterator
from os import PathLike
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar, cast

from colt import Registrable
from filelock import BaseFileLock, FileLock

from formed.common.dataset import Dataset

from .format import Format
from .utils import restore_stream

_T = TypeVar("_T")
_U = TypeVar("_U")


class ICacheKey(Protocol[_T]):
    """Identify a computation and describe how to store its value.

    The fingerprint must be a stable, nonempty alphanumeric string. Include
    the computation type, relevant inputs and serialization version.
    """

    @property
    def fingerprint(self) -> str: ...

    @property
    def format(self) -> Format[_T]: ...


class WorkflowCache(Registrable):
    """Store typed results by fingerprint within the scope of this cache."""

    def __getitem__(self, key: ICacheKey[_T], /) -> _T:
        """Read a value or raise KeyError on a cache miss."""
        raise NotImplementedError

    def __setitem__(self, key: ICacheKey[_T], value: _T, /) -> None:
        raise NotImplementedError

    def __delitem__(self, key: ICacheKey[Any], /) -> None:
        raise NotImplementedError

    def __contains__(self, key: ICacheKey[Any], /) -> bool:
        raise NotImplementedError


@WorkflowCache.register("empty")
class EmptyWorkflowCache(WorkflowCache):
    """No-op cache that never stores results.

    EmptyWorkflowCache disables caching entirely. All __contains__ checks return False
    and all __getitem__ calls raise KeyError, forcing steps to always re-execute.

    This is useful for debugging or when caching is undesirable.

    Examples:
        >>> cache = EmptyWorkflowCache()
        >>> cache[key] = result  # Does nothing
        >>> key in cache  # Always returns False

    """

    def __getitem__(self, key: ICacheKey[_T], /) -> _T:
        raise KeyError(key)

    def __setitem__(self, key: ICacheKey[_T], value: _T, /) -> None:
        pass

    def __delitem__(self, key: ICacheKey[Any], /) -> None:
        pass

    def __contains__(self, key: ICacheKey[Any], /) -> bool:
        return False


@WorkflowCache.register("memory")
class MemoryWorkflowCache(WorkflowCache):
    """In-memory cache for workflow step results.

    MemoryWorkflowCache stores results in a Python dictionary, providing fast access
    but no persistence across process restarts. Useful for development, testing,
    or when results don't need to survive process boundaries.

    Examples:
        >>> cache = MemoryWorkflowCache()
        >>> cache[key] = result
        >>> if key in cache:
        ...     result = cache[key]
        >>> print(len(cache))  # Number of cached steps

    Note:
        - Cache is lost when process ends
        - Not suitable for production workflows
        - No size limit - can grow unbounded

    """

    class _IteratorWrapper(Generic[_U]):
        def __init__(self, iterator: Iterator[_U]) -> None:
            self._dataset = Dataset.from_iterable(iterator)

        def __iter__(self) -> Iterator[_U]:
            return iter(self._dataset)

    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}

    def __getitem__(self, key: ICacheKey[_T], /) -> _T:
        value = self._cache[key.fingerprint]
        if isinstance(value, self._IteratorWrapper):
            return cast(_T, iter(value))
        return cast(_T, restore_stream(value))

    def __setitem__(self, key: ICacheKey[_T], value: _T, /) -> None:
        if isinstance(value, Iterator):
            value = cast(_T, self._IteratorWrapper(value))
        self._cache[key.fingerprint] = value

    def __delitem__(self, key: ICacheKey[Any], /) -> None:
        del self._cache[key.fingerprint]

    def __contains__(self, key: ICacheKey[Any], /) -> bool:
        return key.fingerprint in self._cache

    def __len__(self) -> int:
        return len(self._cache)


@WorkflowCache.register("filesystem")
class FilesystemWorkflowCache(WorkflowCache):
    """Persistent file-based cache for workflow step results.

    FilesystemWorkflowCache stores step results in a directory structure organized
    by fingerprint. Each step's result is serialized using its configured Format
    and written to a subdirectory. File locking ensures thread-safe concurrent access.

    Attributes:
        _directory: Root directory for cache storage.

    Examples:
        >>> cache = FilesystemWorkflowCache(".formed/cache")
        >>> cache[key] = result  # Writes to .formed/cache/v2/<fingerprint>/
        >>> if key in cache:
        ...     result = cache[key]  # Reads from disk
        >>> del cache[key]  # Removes cached result

    Note:
        - Results persist across process restarts
        - Thread-safe via file locking
        - Cache directory structure: {cache_dir}/v2/{fingerprint}/
        - Each step uses its Format for serialization
        - Suitable for production workflows

    """

    def __init__(self, directory: str | PathLike) -> None:
        # Earlier caches wrote directly into the target. A partial iterator
        # there cannot be distinguished from a completed, shorter one.
        self._directory = Path(directory) / "v2"
        self._directory.mkdir(parents=True, exist_ok=True)

    def get_step_cache_dir(self, step_info: ICacheKey[Any]) -> Path:
        return self.get_cache_dir(step_info)

    def get_cache_dir(self, key: ICacheKey[Any], /) -> Path:
        if not key.fingerprint.isalnum():
            raise ValueError("Invalid cache fingerprint")
        return self._directory / key.fingerprint

    def _get_cache_lock(self, key: ICacheKey[Any], /) -> BaseFileLock:
        return FileLock(str(self.get_cache_dir(key).with_suffix(".lock")))

    def __getitem__(self, key: ICacheKey[_T], /) -> _T:
        with self._get_cache_lock(key):
            directory = self.get_cache_dir(key)
            if not directory.is_dir():
                raise KeyError(key)
            return cast(_T, restore_stream(key.format.read(directory)))

    def __setitem__(self, key: ICacheKey[_T], value: _T, /) -> None:
        target = self.get_cache_dir(key)
        # Run the format outside the lock. A lazy producer can itself read
        # the cache or dispatch callbacks while its output is being written.
        with tempfile.TemporaryDirectory(dir=self._directory) as tmp:
            staged = Path(tmp) / "new"
            staged.mkdir()
            key.format.write(value, staged)
            with self._get_cache_lock(key):
                # Alternate slots so a crash before publication always leaves
                # the current revision reachable at its original path.
                first, second = target.with_suffix(".0"), target.with_suffix(".1")
                current = target.readlink() if target.is_symlink() else None
                new, old = (second, first) if current == Path(first.name) else (first, second)
                if new.exists():
                    shutil.rmtree(new)
                staged.rename(new)
                link = Path(tmp) / "current"
                link.symlink_to(new.name, target_is_directory=True)
                link.replace(target)
                if old.exists():
                    old.rename(Path(tmp) / "previous")

    def __delitem__(self, key: ICacheKey[Any], /) -> None:
        with self._get_cache_lock(key):
            target = self.get_cache_dir(key)
            if not target.is_dir():
                raise KeyError(key)
            target.unlink()
            for suffix in (".0", ".1"):
                directory = target.with_suffix(suffix)
                if directory.exists():
                    shutil.rmtree(directory)

    def __contains__(self, key: ICacheKey[Any], /) -> bool:
        with self._get_cache_lock(key):
            return self.get_cache_dir(key).is_dir()
