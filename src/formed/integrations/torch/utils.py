"""Utility functions for PyTorch integration."""

import dataclasses
import random
from collections.abc import Callable, Sequence
from copy import copy
from typing import Literal, Optional, TypeVar, Union, cast

import numpy
import torch
import torch.nn.functional as F

from formed.common.typeutils import is_namedtuple

from .context import get_device
from .types import ModelInputT, TensorCompatible

_TensorT = TypeVar("_TensorT", bound=torch.Tensor)


def set_random_seed(seed: int) -> None:
    """Set random seed for reproducibility across torch, numpy, and random.

    Args:
        seed: Random seed value.
    """
    torch.manual_seed(seed)
    numpy.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_torch_tensor(
    x: TensorCompatible,
    dtype: Optional[torch.dtype] = None,
    device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """Convert array-like objects to PyTorch tensors.

    This function converts various array-like objects (numpy arrays, lists, etc.)
    to PyTorch tensors. If the input is already a tensor, it returns it with the
    appropriate dtype and device.

    The device can be specified explicitly via the `device` parameter, or it will
    be taken from the context set by `use_device()`. If neither is provided and
    the input is not already a tensor, the tensor will be created on CPU.

    Args:
        x: Input data (tensor, numpy array, list, etc.)
        dtype: Optional dtype for the output tensor.
        device: Optional device for the output tensor. If None, uses the device
            from context (set by `use_device()`). If the input is already a tensor,
            its device is preserved unless explicitly specified.

    Returns:
        PyTorch tensor on the specified device with the specified dtype.

    Examples:
        >>> import numpy as np
        >>> from formed.integrations.torch import ensure_torch_tensor, use_device
        >>> arr = np.array([1, 2, 3])
        >>>
        >>> # Without context
        >>> tensor = ensure_torch_tensor(arr)
        >>> tensor.device
        device(type='cpu')
        >>>
        >>> # With context
        >>> with use_device("cuda:0"):
        ...     tensor = ensure_torch_tensor(arr)
        ...     print(tensor.device)
        cuda:0
    """
    # Determine target device
    if device is None:
        device = get_device()

    if isinstance(x, torch.Tensor):
        # If already a tensor, convert dtype/device as needed
        needs_dtype_conversion = dtype is not None and x.dtype != dtype
        needs_device_conversion = device is not None and x.device != torch.device(device)

        if needs_dtype_conversion or needs_device_conversion:
            kwargs = {}
            if dtype is not None:
                kwargs["dtype"] = dtype
            if device is not None:
                kwargs["device"] = device
            return x.to(**kwargs)
        return x

    # Convert numpy arrays, handling float64 -> float32 conversion
    import numpy as np

    if isinstance(x, np.ndarray):
        if dtype is None and x.dtype == np.float64:
            # Default: convert float64 to float32 for PyTorch
            dtype = torch.float32
        tensor = torch.from_numpy(x)
        if dtype is not None:
            tensor = tensor.to(dtype)
        if device is not None:
            tensor = tensor.to(device)
        return tensor

    # Convert other array-like objects
    tensor = torch.as_tensor(x)
    if dtype is not None:
        tensor = tensor.to(dtype)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def move_to_device(inputs: ModelInputT, device: Optional[Union[torch.device, str]]) -> ModelInputT:
    """Move tensor inputs to the appropriate device.

    This function only moves existing torch.Tensor objects to the target device.
    Other types (numpy arrays, primitives, etc.) are left unchanged.
    Users should explicitly convert numpy arrays to tensors in their model's
    forward method using `ensure_torch_tensor()`.
    """
    from typing import Any

    # Projections can share subtrees with the original batch used for metrics.
    # Copy containers before changing any tensor references.
    to_cuda = device is not None and torch.device(device).type == "cuda"
    memo: dict[int, Any] = {}

    def _move(obj: Any) -> Any:
        if obj is None or isinstance(obj, (int, float, str, bool, type, numpy.ndarray)):
            return obj
        key = id(obj)
        if key in memo:
            return memo[key]
        if isinstance(obj, torch.Tensor):
            if to_cuda and obj.device.type == "cpu" and obj.is_pinned():
                moved = obj.to(device, non_blocking=True)
            else:
                moved = obj.to(device)
        elif isinstance(obj, dict):
            moved = copy(obj)
            memo[key] = moved
            # Subclasses such as Counter implement additive update semantics.
            for name, value in obj.items():
                moved[name] = _move(value)
        elif isinstance(obj, list):
            moved = copy(obj)
            memo[key] = moved
            moved[:] = [_move(v) for v in obj]
        elif isinstance(obj, tuple):
            items = tuple(_move(v) for v in obj)
            if all(before is after for before, after in zip(obj, items)):
                moved = obj
            elif is_namedtuple(obj):
                moved = type(obj)(*items)
            else:
                moved = type(obj)(items)
        elif dataclasses.is_dataclass(obj) or hasattr(obj, "__dict__"):
            moved = copy(obj)
            memo[key] = moved
            if moved is obj:
                return obj
            # Dataclasses may have both slotted fields and attributes added
            # by __post_init__. Visit both through the same tensor memo.
            names = set(vars(obj)) if hasattr(obj, "__dict__") else set()
            if dataclasses.is_dataclass(obj):
                names.update(field.name for field in dataclasses.fields(obj))
            for name in names:
                if not name.startswith("__") and hasattr(obj, name):
                    object.__setattr__(moved, name, _move(getattr(obj, name)))
        else:
            return obj
        memo[key] = moved
        return moved

    return cast(ModelInputT, _move(inputs))


def determine_ndim(
    first: int,
    *args: Optional[Union[int, Callable[[int], int]]],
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


PoolingMethod = Literal["mean", "max", "min", "sum", "first", "last", "hier"]


def masked_pool(
    inputs: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    pooling: Union[PoolingMethod, Sequence[PoolingMethod]] = "mean",
    normalize: bool = False,
    window_size: Optional[int] = None,
) -> torch.Tensor:
    """Apply masked pooling over the sequence dimension.

    Args:
        inputs: Input tensor of shape `(batch_size, seq_len, feature_dim)`.
        mask: Mask tensor of shape `(batch_size, seq_len)`. `True`/`1` indicates valid positions.
        pooling: Pooling method or sequence of methods.
        normalize: Whether to L2-normalize before pooling.
        window_size: Window size for hierarchical pooling (required if `pooling="hier"`).

    Returns:
        Pooled tensor of shape `(batch_size, feature_dim * num_pooling_methods)`.

    """
    if normalize:
        inputs = F.normalize(inputs, p=2, dim=-1)

    if mask is None:
        mask = torch.ones(inputs.shape[:-1], dtype=torch.bool, device=inputs.device)

    # Convert mask to boolean if needed
    if mask.dtype != torch.bool:
        mask = mask.bool()

    pooling_methods = [pooling] if isinstance(pooling, str) else list(pooling)
    results = []

    for method in pooling_methods:
        if method == "mean":
            # Masked mean
            masked_inputs = inputs * mask.unsqueeze(-1)
            pooled = masked_inputs.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        elif method == "max":
            # Masked max
            masked_inputs = inputs.masked_fill(~mask.unsqueeze(-1), float("-inf"))
            pooled, _ = masked_inputs.max(dim=1)
        elif method == "min":
            # Masked min
            masked_inputs = inputs.masked_fill(~mask.unsqueeze(-1), float("inf"))
            pooled, _ = masked_inputs.min(dim=1)
        elif method == "sum":
            # Masked sum
            masked_inputs = inputs * mask.unsqueeze(-1)
            pooled = masked_inputs.sum(dim=1)
        elif method == "first":
            # First token
            pooled = inputs[:, 0, :]
        elif method == "last":
            # Last valid token
            # Find the index of the last valid token for each sequence
            lengths = mask.sum(dim=1).clamp(min=1) - 1  # -1 because indices are 0-based
            batch_indices = torch.arange(inputs.size(0), device=inputs.device)
            pooled = inputs[batch_indices, lengths.long()]
        elif method == "hier":
            if window_size is None or window_size <= 0:
                raise ValueError("window_size must be positive for hierarchical pooling")

            values = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
            lengths = mask.sum(dim=1, keepdim=True)
            short = values.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1) / lengths
            if window_size > inputs.size(1):
                pooled = short
            else:
                # Compact non-contiguous masks without changing the order of valid tokens.
                order = (~mask).int().argsort(dim=1, stable=True)
                vectors = values.gather(1, order.unsqueeze(-1).expand_as(values))
                means = vectors.unfold(1, window_size, 1).mean(dim=-1)
                ends = torch.arange(window_size, inputs.size(1) + 1, device=inputs.device)
                valid = ends <= lengths
                best = means.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim=1)
                pooled = torch.where(lengths < window_size, short, best)
        else:
            raise ValueError(f"Unknown pooling method: {method}")

        results.append(pooled)

    return torch.cat(results, dim=-1) if len(results) > 1 else results[0]


def info_value_of_dtype(dtype: torch.dtype) -> Union[torch.finfo, torch.iinfo]:
    """Returns the `finfo` or `iinfo` object of a given PyTorch data type. Does not allow torch.bool."""
    if dtype == torch.bool:
        raise TypeError("Does not support torch.bool")
    elif dtype.is_floating_point:
        return torch.finfo(dtype)
    else:
        return torch.iinfo(dtype)


def min_value_of_dtype(dtype: torch.dtype) -> Union[float, int]:
    """Returns the minimum value of a given PyTorch data type. Does not allow torch.bool."""
    return info_value_of_dtype(dtype).min


def max_value_of_dtype(dtype: torch.dtype) -> Union[float, int]:
    """Returns the maximum value of a given PyTorch data type. Does not allow torch.bool."""
    return info_value_of_dtype(dtype).max


def tiny_value_of_dtype(dtype: torch.dtype) -> float | int:
    """
    Returns a moderately tiny value for a given PyTorch data type that is used to avoid numerical
    issues such as division by zero.
    This is different from `info_value_of_dtype(dtype).tiny` because it causes some NaN bugs.
    Only supports floating point dtypes.
    """
    if not dtype.is_floating_point:
        raise TypeError("Only supports floating point dtypes.")
    if dtype in (torch.float, torch.double):
        return 1e-13
    elif dtype == torch.half:
        return 1e-4
    else:
        raise TypeError("Does not support dtype " + str(dtype))


def masked_mean(
    vector: _TensorT,
    mask: torch.Tensor,
    dim: int,
    keepdim: bool = False,
) -> _TensorT:
    replaced_vector = vector.masked_fill(~mask, 0.0)
    value_sum = torch.sum(replaced_vector, dim=dim, keepdim=keepdim)
    value_count = torch.sum(mask, dim=dim, keepdim=keepdim)
    return cast(_TensorT, value_sum / value_count.float().clamp(min=tiny_value_of_dtype(torch.float)))


def masked_softmax(
    vector: _TensorT,
    mask: torch.Tensor,
    dim: int = -1,
    memory_efficient: bool = False,
) -> _TensorT:
    while mask.dim() < vector.dim():
        mask = mask.unsqueeze(1)
    if not memory_efficient:
        # To limit numerical errors from large vector elements outside the mask, we zero these out.
        result = torch.nn.functional.softmax(vector * mask, dim=dim)
        result = result * mask
        result = result / (result.sum(dim=dim, keepdim=True) + tiny_value_of_dtype(result.dtype))
    else:
        masked_vector = vector.masked_fill(~mask, min_value_of_dtype(vector.dtype))
        result = torch.nn.functional.softmax(masked_vector, dim=dim)
    return cast(_TensorT, result)
