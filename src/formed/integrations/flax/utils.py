from collections.abc import Callable, Mapping, Sequence
from typing import Literal, TypeAlias, TypeVar, cast, overload

import jax

from .types import ArrayCompatible

_MappingT = TypeVar("_MappingT", bound=Mapping[str, jax.Array])


def ensure_jax_array(x: ArrayCompatible) -> jax.Array:
    if isinstance(x, jax.Array):
        return x
    return jax.numpy.asarray(x)


PoolingMethod: TypeAlias = Literal[
    "mean",
    "max",
    "min",
    "sum",
    "hier",
    "first",
    "last",
]


def masked_pool(
    embeddings: jax.Array,
    mask: jax.Array | None = None,
    pooling: PoolingMethod | Sequence[PoolingMethod] = "mean",
    normalize: bool = False,
    window_size: int | None = None,
) -> jax.Array:
    """
    Pool embeddings with a mask.

    Args:
        embeddings: Embeddings to pool of shape (batch_size, sequence_length, embedding_size).
        mask: Mask of shape (batch_size, sequence_length).
        pooling:
        normalize: Whether to normalize the embeddings before pooling. Defaults to `False`.
        window_size: Window size for hierarchical pooling. Defaults to `None`.
    """

    if not isinstance(pooling, str):
        return jax.numpy.concatenate(
            [
                masked_pool(
                    embeddings,
                    mask=mask,
                    pooling=method,
                    normalize=normalize,
                    window_size=window_size,
                )
                for method in pooling
            ],
            axis=-1,
        )

    batch_size, sequence_length, _ = embeddings.shape

    if normalize:
        embeddings = embeddings / (jax.numpy.linalg.norm(embeddings, axis=-1, keepdims=True) + 1e-13)

    if mask is None:
        mask = jax.numpy.ones((batch_size, sequence_length), dtype=bool)

    if pooling == "mean":
        return embeddings.sum(axis=1) / (mask.sum(axis=1, keepdims=True) + 1e-13)

    if pooling == "max":
        embeddings = jax.numpy.where(mask[..., None], embeddings, -jax.numpy.inf)
        return embeddings.max(axis=1)

    if pooling == "min":
        embeddings = jax.numpy.where(mask[..., None], embeddings, jax.numpy.inf)
        return embeddings.min(axis=1)

    if pooling == "sum":
        embeddings = jax.numpy.where(mask[..., None], embeddings, 0)
        return embeddings.sum(axis=1)

    if pooling == "first":
        return embeddings[:, 0, :]

    if pooling == "last":
        batch_indices = jax.numpy.arange(batch_size)
        last_positions = mask.cumsum(axis=1).argmax(axis=1)
        return embeddings[batch_indices, last_positions, :]

    if pooling == "hier":
        if window_size is None or window_size <= 0:
            raise ValueError("window_size must be positive for hierarchical pooling")

        if embeddings.dtype in (jax.numpy.float16, jax.numpy.bfloat16):
            embeddings = embeddings.astype(jax.numpy.float32)
        lengths = mask.sum(axis=1, keepdims=True)
        short = jax.numpy.where(mask[..., None], embeddings, 0).sum(axis=1) / lengths
        if window_size > sequence_length:
            return short

        # A stable partition keeps holes out of windows without dynamic boolean indexing.
        order = jax.numpy.argsort(jax.numpy.logical_not(mask), axis=1, stable=True)
        vectors = jax.numpy.take_along_axis(embeddings, order[..., None], axis=1)
        sums = jax.lax.reduce_window(vectors, 0.0, jax.lax.add, (1, window_size, 1), (1, 1, 1), "VALID")
        valid = jax.numpy.arange(window_size, sequence_length + 1) <= lengths
        means = cast(jax.Array, sums) / window_size
        best = jax.numpy.where(valid[..., None], means, -jax.numpy.inf).max(axis=1)
        return jax.numpy.where(lengths < window_size, short, best)

    raise ValueError(
        f"pooling must be one of 'mean', 'max', 'min', 'sum', 'hier', 'first', or 'last', but got {pooling}"
    )


@overload
def sequence_distribute(
    inputs: jax.Array,
) -> tuple[jax.Array, tuple[int, int]]: ...


@overload
def sequence_distribute(
    inputs: _MappingT,
    ignore: Sequence[str] = ...,
) -> tuple[_MappingT, tuple[int, int]]: ...


def sequence_distribute(
    inputs: jax.Array | _MappingT,
    ignore: Sequence[str] = (),
) -> tuple[jax.Array | _MappingT, tuple[int, int]]:
    if isinstance(inputs, jax.Array):
        if inputs.ndim < 2:
            return inputs, (-1, -1)
        batch_size, max_length = inputs.shape[:2]
        return inputs.reshape((batch_size * max_length, *inputs.shape[2:])), (batch_size, max_length)
    distributed = [(key, sequence_distribute(value)) for key, value in inputs.items() if key not in ignore]
    arrays = {key: value[0] for key, value in distributed}
    shape = next(s for _, (_, s) in distributed if s != (-1, -1))
    return cast(_MappingT, arrays), shape


@overload
def sequence_undistribute(
    inputs: jax.Array,
    shape: tuple[int, int],
    ignore: Sequence[str] = ...,
) -> jax.Array: ...


@overload
def sequence_undistribute(
    inputs: _MappingT,
    shape: tuple[int, int],
    ignore: Sequence[str] = ...,
) -> _MappingT: ...


def sequence_undistribute(
    inputs: jax.Array | _MappingT,
    shape: tuple[int, int],
    ignore: Sequence[str] = (),
) -> jax.Array | _MappingT:
    if isinstance(inputs, jax.Array):
        return inputs.reshape((shape[0], shape[1], *inputs.shape[1:]))
    return cast(
        _MappingT,
        {key: sequence_undistribute(value, shape) for key, value in inputs.items() if key not in ignore},
    )


def determine_ndim(
    first: int,
    *args: int | Callable[[int], int] | None,
) -> int:
    output_dim = first
    for arg in args:
        if arg is None:
            continue
        if callable(arg):
            output_dim = arg(output_dim)
        else:
            output_dim = arg
    return output_dim
