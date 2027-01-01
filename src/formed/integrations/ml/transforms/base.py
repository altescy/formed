"""Base classes and utilities for data transformations.

This module provides the core infrastructure for building type-safe, composable
data transformations in machine learning pipelines. It supports both single-instance
and batched processing with strong type guarantees.

Key Components:
    - BaseTransform: Common interface for field transforms and nested data modules
    - MetadataTransform: Fields retained only in instances and full batches
    - DataModule: Composable data transformation container
    - Extra: Descriptor for optional fields (e.g., labels in test data)
    - Param: Descriptor for non-transformed parameters
    - register_dataclass: Function to register dataclasses with JAX pytree

Design Patterns:
    - Descriptor protocol for field access control
    - Generic type parameters for type safety
    - Mode-based behavior (AsInstance, AsBatch, AsModelInput, AsConverter)
    - Automatic JAX pytree registration for compatibility with jax.jit/jax.vmap

Examples:
    >>> from formed.integrations.ml import DataModule, TensorTransform, LabelIndexer, Extra
    >>>
    >>> class MyDataModule(DataModule[DataModuleModeT, dict, ...]):
    ...     features: TensorTransform
    ...     label: Extra[LabelIndexer] = Extra.default()
    >>>
    >>> dm = MyDataModule(features=TensorTransform(), label=LabelIndexer())
    >>> with dm.train():
    ...     instance = dm.instance({"features": [1.0, 2.0], "label": "positive"})
    >>> batch = dm.batch([instance1, instance2, instance3])

Note:
    If JAX is installed, all DataModule instances are automatically registered
    as JAX pytrees for compatibility with JAX transformations.

"""

import abc
import dataclasses
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from copy import copy
from functools import cache, partial
from logging import getLogger
from os import PathLike
from pathlib import Path
from types import UnionType
from typing import Any, ClassVar, Final, Generic, Literal, Never, Optional, Protocol, Self, Union, cast, overload

import cloudpickle
from colt import Registrable
from typing_extensions import TypeVar, dataclass_transform

from formed.common.attributeutils import xgetattr
from formed.common.jax import JAX_STATIC_FIELD

from ..types import (
    AsBatch,
    AsConverter,
    AsInstance,
    AsModelInput,
    BatchT,
    BatchT_co,
    DataModuleMode,
    InstanceT,
    InstanceT_co,
)

if typing.TYPE_CHECKING:
    from .basic import MetadataTransform

logger = getLogger(__name__)


# Infer the nested module's model input independently of the enclosing module's _ModelInputT.
_FieldInputT = TypeVar("_FieldInputT", bound="DataModule[AsModelInput]")
_S = TypeVar("_S", default=Any)
_T = TypeVar("_T", default=Any)
_T_co = TypeVar("_T_co", covariant=True)
_TypeT = TypeVar("_TypeT", bound=type)
_BaseTransformT = TypeVar("_BaseTransformT", bound="BaseTransform")
_BaseTransformT_co = TypeVar("_BaseTransformT_co", bound="BaseTransform", covariant=True)


_DATACLASS_REGISTRY: Final = set[type]()


@cache
def _field_types(cls: type) -> dict[str, Any]:
    fields = {field.name: field.type for field in dataclasses.fields(cls)}
    if any(isinstance(annotation, str) for annotation in fields.values()):
        # Local transform classes may no longer be in scope when hints are resolved.
        with suppress(NameError):
            fields.update(typing.get_type_hints(cls))
    return fields


def _has_marker(annotation: Any, marker: type) -> bool:
    if isinstance(annotation, str):
        # Even when Extra[LocalTransform] cannot be resolved, the outer marker is known.
        return annotation.strip("'\"").partition("[")[0].split(".")[-1] == marker.__name__
    if typing.get_origin(annotation) in (Union, UnionType):
        return marker in typing.get_args(annotation)
    return annotation is marker


def _find_dataclass_field(annotation: Any) -> type | None:
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        return annotation
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if isinstance(origin, type) and dataclasses.is_dataclass(origin):
        return origin
    if origin in (Union, UnionType) and args:
        for arg in args:
            result = _find_dataclass_field(arg)
            if result is not None:
                return result
    return None


class _ConverterRef:
    """Keep the fitted converter intact across JAX transformations, keyed by identity."""

    def __init__(self, converter: "DataModule") -> None:
        self.converter = converter

    def __hash__(self) -> int:
        return id(self.converter)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ConverterRef) and self.converter is other.converter


def _resize_metadata_batch(batch: "DataModule[Any]", size: int | None) -> "DataModule[Any]":
    """Propagate the enclosing batch size through a subtree without array leaves."""
    resized = copy(batch)
    resized._batch_size = size
    for field in dataclasses.fields(batch):
        value = getattr(batch, field.name)
        if isinstance(value, DataModule) and value.__mode__ == batch.__mode__:
            setattr(resized, field.name, _resize_metadata_batch(value, size))
    return resized


def register_dataclass(cls: _TypeT) -> _TypeT:
    """Register a dataclass with JAX pytree if JAX is available.

    This function automatically registers dataclasses as JAX pytrees, enabling
    them to be used with JAX transformations like jax.jit, jax.vmap, and jax.grad.
    Static fields participate in the JIT cache key. Data modules also retain
    their mode and batch size across pytree round trips.

    Args:
        cls: A dataclass type to register.

    Returns:
        The same class, now registered as a JAX pytree (if JAX is installed).

    Note:
        - If JAX is not installed, this function does nothing.
        - Fields marked with __is_static__ or JAX_STATIC_FIELD become meta_fields.
        - Fitted converters stay on the host. A rebuilt batch uses its current array shapes.
        - Registration is idempotent; registering twice has no effect.
        - If the class is a DataModule, recursively registers nested dataclasses.

    Examples:
        >>> @dataclasses.dataclass
        ... class MyData:
        ...     values: list[float]
        ...     metadata: str = dataclasses.field(metadata={JAX_STATIC_FIELD: True})
        >>> register_dataclass(MyData)
        >>> # Now MyData can be used with JAX transformations

    """
    if cls in _DATACLASS_REGISTRY:
        return cls

    _DATACLASS_REGISTRY.add(cls)

    with suppress(ImportError):
        import jax

        fields = [field for field in dataclasses.fields(cls) if field.init]
        if getattr(cls, "__is_datamodule__", False):
            for field in fields:
                field_class = _find_dataclass_field(field.type)
                if field_class is not None:
                    register_dataclass(field_class)

            # Mode and size are init=False. A transform's concrete class can also
            # differ from its annotation, so the converter determines static fields.
            keys = {field.name: jax.tree_util.GetAttrKey(field.name) for field in fields}

            def flatten_with_keys(obj: Any) -> tuple[list[tuple[Any, Any]], _ConverterRef | tuple[Any, ...]]:
                if obj.__mode__ in (None, DataModuleMode.AS_CONVERTER):
                    # Fitted transforms contain host-only state, including init=False fields.
                    return [], _ConverterRef(obj)
                static = obj._static_fields
                children = [(key, getattr(obj, name)) for name, key in keys.items() if name not in static]
                values = tuple((name, getattr(obj, name)) for name in keys if name in static)
                return children, (obj.__mode__, obj._batch_size, values)

            def unflatten(aux: _ConverterRef | tuple[Any, ...], children: Iterable[Any]) -> Any:
                if isinstance(aux, _ConverterRef):
                    return aux.converter
                mode, size, values = aux
                static = dict(values)
                names = (name for name in keys if name not in static)
                data = dict(zip(names, children, strict=True))
                if mode in (DataModuleMode.AS_BATCH, DataModuleMode.AS_MODEL_INPUT):
                    # A slice or a mapped device can change the leading dimension.
                    shapes = [x.shape for x in jax.tree_util.tree_leaves(data) if hasattr(x, "shape")]
                    if shapes:
                        sizes = {shape[0] for shape in shapes if shape}
                        size = sizes.pop() if len(sizes) == 1 else None
                        # A nested batch containing only metadata has no local
                        # shape, so its own unflatten retained the pre-slice size.
                        for name, child in data.items():
                            if (
                                isinstance(child, DataModule)
                                and child.__mode__ == mode
                                and child._batch_size != size
                                and not any(hasattr(x, "shape") for x in jax.tree_util.tree_leaves(child))
                            ):
                                data[name] = _resize_metadata_batch(child, size)
                obj = cls(**data, **static)
                obj.__mode__ = mode
                obj._batch_size = size
                obj._static_fields = tuple(static)
                return obj

            jax.tree_util.register_pytree_with_keys(cls, flatten_with_keys, unflatten)
            return cls

        static_fields = [
            field.name
            for field in fields
            if field.metadata.get(JAX_STATIC_FIELD, False)
            or getattr(_find_dataclass_field(field.type), "__is_static__", False)
        ]
        data_fields = [field.name for field in fields if field.name not in static_fields]
        try:
            jax.tree_util.register_dataclass(cls, data_fields=data_fields, meta_fields=static_fields)
        except ValueError as error:
            if str(error.args[0]).startswith("Duplicate custom dataclass"):
                pass
            else:
                raise

    return cls


class _AcceptsBaseTransform(Protocol):
    """Identify descriptors declared with the general BaseTransform interface.

    In converter mode, __set__ uses Self. A concrete transform therefore
    rejects an arbitrary BaseTransform.
    """

    def __set__(self, instance: "DataModule[AsConverter]", value: "BaseTransform") -> None: ...


_Mode = TypeVar("_Mode", bound=DataModuleMode, contravariant=True)


class _Field(Protocol[_Mode, _T_co]):
    """Read a descriptor in one mode, including each member of a union."""

    def __get__(self, instance: "DataModule[_Mode]", owner: type["DataModule[_Mode]"]) -> _T_co: ...


class Extra(Generic[_BaseTransformT_co]):
    """Descriptor marker for optional transformation fields in DataModule.

    Extra fields are optional and can be None, which is useful for fields that
    may not be present in all data (e.g., labels in test/inference data).
    When accessed, Extra fields return the transformed value in instance/batch mode,
    or the configured transform (if any) in converter mode. Each batch must have
    either all values present or all values absent for a given extra field.

    Type Parameters:
        _BaseTransformT_co: The transform type (covariant).

    Examples:
        >>> class MyDataModule(DataModule[...]):
        ...     text: Tokenizer
        ...     label: Extra[LabelIndexer] = Extra.default()  # Optional field
        >>>
        >>> # Training mode with labels
        >>> train_dm = MyDataModule(text=Tokenizer(), label=LabelIndexer())
        >>> with train_dm.train():
        ...     instance = train_dm.instance({"text": "hello", "label": "positive"})
        >>> print(instance.label)  # Returns the transformed label index
        >>>
        >>> # Inference mode without labels
        >>> test_dm = MyDataModule(text=Tokenizer(), label=None)
        >>> test_instance = test_dm.instance({"text": "hello"})
        >>> print(test_instance.label)  # Returns None

    Note:
        Extra is a marker class and cannot be instantiated directly.
        Use Extra.default() to provide a default value.

    """

    @classmethod
    def __class_getitem__(cls, item: type["BaseTransform"]) -> Any:
        return Union[Optional[item], cls]

    @classmethod
    def default(
        cls: type["Extra[_BaseTransformT]"],
        default: _BaseTransformT | None = None,
    ) -> "Extra[_BaseTransformT]":
        """Create a default Extra field with an optional default transform.

        Args:
            default: Optional default transform to use if not specified.

        Returns:
            An Extra field with the specified default.

        """
        return cast(Extra[_BaseTransformT], default)

    @classmethod
    def default_factory(
        cls: type["Extra[_BaseTransformT]"],
        factory: Callable[[], _BaseTransformT | None],
    ) -> Callable[[], "Extra[_BaseTransformT]"]:
        """Create a factory for an Extra field with an optional default transform.

        Args:
            factory: A callable that returns the default transform.

        Returns:
            A factory callable for creating Extra fields.

        """
        return cast(Callable[[], Extra[_BaseTransformT]], factory)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("Extra is a marker class and cannot be instantiated directly")

    def __set__(
        self: "Extra[_BaseTransformT]",
        instance: "DataModule",
        value: _BaseTransformT | None,
    ) -> None: ...

    # The converter exposes the optional transform. Read its model input
    # type before adding None for an absent field.
    @overload
    def __get__(
        self: "_Field[AsConverter, _Field[AsModelInput, _T] | None]",
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> _T | None: ...

    @overload
    def __get__(
        self: "Extra[BaseTransform[Any, Any, Any, BatchT]]",
        instance: "DataModule[AsBatch]",
        owner: type["DataModule[AsBatch]"],
    ) -> BatchT | None: ...

    @overload
    def __get__(
        self: "Extra[BaseTransform[Any, Any, InstanceT, Any]]",
        instance: "DataModule[AsInstance]",
        owner: type["DataModule[AsInstance]"],
    ) -> InstanceT | None: ...

    @overload
    def __get__(
        self,
        instance: "DataModule[AsConverter]",
        owner: type["DataModule[AsConverter]"],
    ) -> _BaseTransformT_co | None: ...

    def __get__(
        self,
        instance: "DataModule",
        owner: type["DataModule"],
    ) -> _BaseTransformT_co | Any: ...


# An absent union branch contributes no type to the result.
_ProjectedT = TypeVar("_ProjectedT", default=Never)
_ConfigT = TypeVar("_ConfigT", default=Never)


class Param(Generic[_T_co]):
    """Descriptor marker for non-transformed parameter fields in DataModule.

    Configuration values pass through unchanged in every mode and are static
    for JAX. A parameter that is itself a transform follows the same mode
    changes as a directly declared transform. Use Extra for optional transforms.

    Type Parameters:
        _T_co: The parameter type (covariant).

    Examples:
        >>> class MyDataModule(DataModule[...]):
        ...     text: Tokenizer
        ...     max_length: Param[int] = Param.default(128)
        ...     temperature: Param[float] = Param.default(1.0)
        >>>
        >>> dm = MyDataModule(text=Tokenizer(), max_length=256, temperature=0.8)
        >>> instance = dm.instance({"text": "hello"})
        >>> print(instance.max_length)  # Returns 256 (unchanged)
        >>> batch = dm.batch([instance1, instance2])
        >>> print(batch.max_length)  # Still returns 256

    Note:
        Param is a marker class and cannot be instantiated directly.
        Use `Param.default()` or `Param.default_factory()` to provide defaults.

    """

    @classmethod
    def __class_getitem__(cls: type["Param[_T]"], item: type[_T]) -> Any:
        return Union[item, cls]

    @classmethod
    def default(cls: type["Param[_T]"], default: _T) -> "Param[_T]":
        """Create a Param field with a default value.

        Args:
            default: The default value for this parameter.

        Returns:
            A Param field with the specified default.

        """
        return cast(Param[_T], default)

    @classmethod
    def cast(cls: type["Param[_T]"], value: _T) -> "Param[_T]":
        """Wrap a value as a Param field.

        Args:
            value: The value to wrap as a Param.
        Returns:
            A Param field wrapping the given value.

        """
        return cast(Param[_T], value)

    @classmethod
    def default_factory(
        cls: type["Param[_T]"],
        factory: Callable[[], _T],
    ) -> Callable[[], "Param[_T]"]:
        """Create a Param field with a default factory function.

        Args:
            factory: A callable that returns the default value.

        Returns:
            A factory callable for creating Param fields.

        """
        return cast(Callable[[], Param[_T]], factory)

    def __init__(self) -> None:
        raise TypeError("Param is a marker class and cannot be instantiated directly")

    def __set__(
        self: "Param[_T]",
        instance: "DataModule",
        value: "_T | Param[_T]",
    ) -> None: ...

    @overload
    def __get__(
        self: "Param[_Field[AsModelInput, _T]]",
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> _T: ...

    @overload
    def __get__(
        self: "Param[BaseTransform[Any, Any, Any, BatchT]]",
        instance: "DataModule[AsBatch]",
        owner: type["DataModule[AsBatch]"],
    ) -> BatchT: ...

    @overload
    def __get__(
        self: "Param[BaseTransform[Any, Any, InstanceT, Any]]",
        instance: "DataModule[AsInstance]",
        owner: type["DataModule[AsInstance]"],
    ) -> InstanceT: ...

    # Match optional transforms before arbitrary unions: otherwise Pyright
    # can bind the entire optional type to the configuration type variable.
    @overload
    def __get__(
        self: "Param[_Field[AsModelInput, _ProjectedT] | None]",
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> _ProjectedT | None: ...

    @overload
    def __get__(
        self: "Param[_Field[AsBatch, _ProjectedT] | None]",
        instance: "DataModule[AsBatch]",
        owner: type["DataModule[AsBatch]"],
    ) -> _ProjectedT | None: ...

    @overload
    def __get__(
        self: "Param[_Field[AsInstance, _ProjectedT] | None]",
        instance: "DataModule[AsInstance]",
        owner: type["DataModule[AsInstance]"],
    ) -> _ProjectedT | None: ...

    @overload
    def __get__(
        self: "Param[_Field[AsModelInput, _ProjectedT] | _ConfigT]",
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> _ProjectedT | _ConfigT: ...

    @overload
    def __get__(
        self: "Param[_Field[AsBatch, _ProjectedT] | _ConfigT]",
        instance: "DataModule[AsBatch]",
        owner: type["DataModule[AsBatch]"],
    ) -> _ProjectedT | _ConfigT: ...

    @overload
    def __get__(
        self: "Param[_Field[AsInstance, _ProjectedT] | _ConfigT]",
        instance: "DataModule[AsInstance]",
        owner: type["DataModule[AsInstance]"],
    ) -> _ProjectedT | _ConfigT: ...

    @overload
    def __get__(
        self,
        instance: "DataModule[AsConverter]",
        owner: type["DataModule[AsConverter]"],
    ) -> _T_co: ...

    def __get__(
        self,
        instance: "DataModule",
        owner: type["DataModule"],
    ) -> _T_co | Any: ...


@dataclass_transform(kw_only_default=True, field_specifiers=(dataclasses.field,))
class BaseTransformMeta(abc.ABCMeta):
    def __new__(mcls, name, bases, namespace):
        namespace = {k: None if isinstance(v, Extra) else v for k, v in namespace.items()}
        cls = super().__new__(mcls, name, bases, namespace)
        cls = dataclasses.dataclass(kw_only=True)(cls)
        register_dataclass(cls)
        return cls


class BaseTransform(
    Registrable,
    Generic[_S, _T, InstanceT_co, BatchT_co],
    abc.ABC,
    metaclass=BaseTransformMeta,
):
    """Common interface for field transforms, metadata and nested data modules.

    BaseTransform provides a two-stage transformation pipeline:
    1. Instance transformation: Convert raw data to per-instance representation
    2. Batch transformation: Collate multiple instances into batched tensors

    The class uses descriptors for flexible field access and supports training/inference
    modes for stateful transformations (e.g., vocabulary building).

    Type Parameters:
        _S: Source data type before accessor is applied
        _T: Target data type after accessor is applied
        InstanceT_co: Instance representation type (covariant)
        BatchT_co: Batch representation type (covariant)

    Attributes:
        accessor: Optional accessor to extract the relevant field from input data.
                  Can be a string (attribute/key name) or a callable.

    Class Attributes:
        __is_static__: If True, indicates the batched value is static for JAX.
        __process_parent__: If True, the accessor receives the entire parent object.

    Abstract Methods:
        instance: Transform a single data point to its instance representation.
        batch: Collate a sequence of instances into a batched representation.

    Examples:
        >>> class LowercaseTransform(BaseTransform[dict, str, str, list[str]]):
        ...     def instance(self, text: str) -> str:
        ...         return text.lower()
        ...
        ...     def batch(self, instances: Sequence[str]) -> list[str]:
        ...         return list(instances)
        >>>
        >>> transform = LowercaseTransform(accessor="text")
        >>> instance = transform({"text": "HELLO"})  # Returns "hello"
        >>> batch = transform.batch(["hello", "world"])  # Returns ["hello", "world"]

    Note:
        - Subclasses are automatically converted to dataclasses via metaclass.
        - Use the `train()` context manager for stateful transformations.
        - Supports saving/loading with cloudpickle for persistence.

    """

    accessor: str | Callable[[_S], _T] | None = None

    _parent: type["DataModule"] | None = dataclasses.field(default=None, init=False, repr=False, compare=False)
    _field_name: str | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False, metadata={JAX_STATIC_FIELD: True}
    )
    _training: bool = dataclasses.field(
        default=False, init=False, repr=False, compare=False, metadata={JAX_STATIC_FIELD: True}
    )
    _extra: bool = dataclasses.field(
        default=False, init=False, repr=False, compare=False, metadata={JAX_STATIC_FIELD: True}
    )

    __is_static__: ClassVar[bool] = False
    __process_parent__: ClassVar[bool] = False

    @abc.abstractmethod
    def instance(self, obj: _T, /) -> InstanceT_co:
        """Transform a single data point to its instance representation.

        Args:
            obj: The input data after accessor extraction.

        Returns:
            The transformed instance representation.

        Note:
            This method is called for each individual data point.

        """
        raise NotImplementedError("Subclasses must implement this method")

    @abc.abstractmethod
    def batch(self, batch: Sequence[InstanceT_co], /) -> BatchT_co:
        """Collate multiple instances into a batched representation.

        Args:
            batch: A sequence of instance representations from `instance()`.

        Returns:
            The batched representation, typically as tensors or arrays.

        Note:
            This method should handle padding, stacking, or other batching logic.

        """
        raise NotImplementedError("Subclasses must implement this method")

    def __call__(self, data: _S, /) -> InstanceT_co | None:
        value = self._get_input_value(data)
        if self._extra and value is None:
            return None
        assert value is not None
        return self.instance(value)

    @overload
    def __set__(
        self,
        instance: "DataModule[AsInstance]",
        value: InstanceT_co | Self,
    ) -> None: ...

    @overload
    def __set__(
        self,
        instance: "DataModule[AsConverter]",
        value: Self,
    ) -> None: ...

    def __set__(
        self,
        instance: "DataModule",
        value: InstanceT_co | Self,
    ) -> None: ...

    def __set_name__(self, owner: type["DataModule"], name: str) -> None:
        self._parent = owner
        self._field_name = name
        self._extra = name in owner.__get_extra_fields__()

    # Check specialized model input types first, then broad BaseTransform
    # annotations. Other concrete transforms keep their batch type.
    @overload
    def __get__(
        self: "MetadataTransform",
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> None: ...

    @overload
    def __get__(
        self: "DataModule[Any, Any, Any, Any, _FieldInputT]",
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> _FieldInputT: ...

    @overload
    def __get__(
        self: "_AcceptsBaseTransform",
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> "BatchT_co | None | DataModule[AsModelInput]": ...

    @overload
    def __get__(
        self,
        instance: "DataModule[AsModelInput]",
        owner: type["DataModule[AsModelInput]"],
    ) -> BatchT_co: ...

    @overload
    def __get__(
        self,
        instance: "DataModule[AsBatch]",
        owner: type["DataModule[AsBatch]"],
    ) -> BatchT_co: ...

    @overload
    def __get__(
        self: "BaseTransform[BatchT_co]",
        instance: Extra,
        owner: type[Extra],
    ) -> BatchT_co | None: ...

    @overload
    def __get__(
        self,
        instance: "DataModule[AsInstance]",
        owner: type["DataModule[AsInstance]"],
    ) -> InstanceT_co: ...

    @overload
    def __get__(
        self,
        instance: Extra,
        owner: type[Extra],
    ) -> InstanceT_co | None: ...

    @overload
    def __get__(
        self,
        instance: "DataModule[AsConverter]",
        owner: type["DataModule[AsConverter]"],
    ) -> Self: ...

    @overload
    def __get__(
        self,
        instance: Any,
        owner: type[Any],
    ) -> Any: ...

    def __get__(
        self,
        instance: Union["DataModule", Extra],
        owner: type["DataModule"] | type[Extra],
    ) -> InstanceT_co | Self | Any | BatchT_co | None: ...

    @contextmanager
    def train(self) -> Iterator[None]:
        """Context manager to enable training mode for stateful transformations.

        In training mode, transforms can build state (e.g., vocabularies, statistics)
        from the training data. Hooks `_on_start_training()` and `_on_end_training()`
        are called at the beginning and end of the training context.

        Yields:
            None

        Examples:
            >>> indexer = TokenSequenceIndexer()
            >>> with indexer.train():
            ...     # Build vocabulary from training data
            ...     tokens1 = indexer.instance(["hello", "world"])
            ...     tokens2 = indexer.instance(["hello", "there"])
            >>> # Vocabulary is now frozen, use for inference
            >>> test_tokens = indexer.instance(["hello", "unknown"])

        Note:
            Training mode is reentrant but nested calls won't trigger hooks again.

        """
        original = self._training
        self._training = True
        try:
            if not original:
                self._on_start_training()
            yield
            if not original:
                self._on_end_training()
        finally:
            self._training = original

    def save(self, directory: str | PathLike) -> None:
        """Save the transform to a directory using cloudpickle.

        Args:
            directory: Directory path to save the transform.

        Note:
            The transform is saved as 'transform.pkl' in the specified directory.
            cloudpickle is used to handle complex objects like lambdas and closures.

        """
        filepath = Path(directory) / "transform.pkl"
        with filepath.open("wb") as f:
            cloudpickle.dump(self, f)

    @classmethod
    def load(cls, directory: str | PathLike) -> Self:
        """Load a transform from a directory.

        Args:
            directory: Directory path containing the saved transform.

        Returns:
            The loaded transform instance.

        Raises:
            TypeError: If the loaded object is not an instance of this class.

        Note:
            Expects a 'transform.pkl' file in the specified directory.

        """
        filepath = Path(directory) / "transform.pkl"
        with filepath.open("rb") as f:
            obj = cloudpickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is not an instance of {cls.__name__}")
        return obj

    def _get_input_value(self, data: _S) -> _T | None:
        if self._parent and self._parent.__process_parent__:
            return cast(_T, data)
        else:
            if self.accessor is None:
                if self._field_name is None:
                    raise RuntimeError("Accessor function is not set")
                accessor = partial(xgetattr, name=self._field_name)
            elif isinstance(self.accessor, str):
                accessor = partial(xgetattr, name=self.accessor)
            else:
                accessor = self.accessor
            try:
                return accessor(data)
            except (AttributeError, KeyError):
                if not self._extra:
                    raise
                return None

    def _on_start_training(self) -> None:
        pass

    def _on_end_training(self) -> None:
        pass


#
# DataModule
#

_InstanceT = TypeVar("_InstanceT", bound="DataModule[AsInstance]", default=Any)
_BatchT = TypeVar("_BatchT", bound="DataModule[AsBatch]", default=Any)
_ModelInputT = TypeVar("_ModelInputT", bound="DataModule[AsModelInput]", default=Any)
_DataModuleModeT_co = TypeVar("_DataModuleModeT_co", bound=DataModuleMode, covariant=True)


class DataModule(
    BaseTransform[_T, _T, _InstanceT, _BatchT],
    Generic[_DataModuleModeT_co, _T, _InstanceT, _BatchT, _ModelInputT],
):
    """Composable container for multiple data transformations with mode-based behavior.

    DataModule orchestrates field transforms and switches between four modes:
    - AsConverter: Configuration mode, holds transform logic
    - AsInstance: Single data point after per-instance transformation
    - AsBatch: Multiple instances collated into batched tensors
    - AsModelInput: Batched values with metadata removed

    This enables a single class definition to represent raw data, transformed instances,
    and batched tensors with full type safety.

    Type Parameters:
        _DataModuleModeT_co: Current mode (AsConverter, AsInstance, AsBatch, or AsModelInput)
        _T: Input data type
        _InstanceT: Instance mode type (self when mode=AsInstance)
        _BatchT: Batch mode type (self when mode=AsBatch)
        _ModelInputT: Model input mode type (self when mode=AsModelInput)

    Field Types:
        - Regular fields: BaseTransform subclasses and nested data modules
        - Metadata fields: MetadataTransform subclasses omitted from model inputs
        - Extra fields: Optional transforms (e.g., labels for test data)
        - Param fields: Non-transformed parameters that pass through unchanged

    Examples:
        >>> @dataclasses.dataclass
        ... class TextExamples:
        ...     text: str
        ...     label: Optional[str] = None
        >>>
        >>> class TextDataModule(DataModule[DataModuleModeT, TextExample, ...]):
        ...     text: Tokenizer
        ...     label: Extra[LabelIndexer] = Extra.default()
        >>>
        >>> # Create converter (configuration)
        >>> dm = TextDataModule(
        ...     text=Tokenizer(surfaces=TokenSequenceIndexer()),
        ...     label=LabelIndexer()
        ... )
        >>>
        >>> # Training: build vocabularies
        >>> with dm.train():
        ...     train_instances = [
        ...         dm.instance(TextExample("hello world", "positive"))
        ...         for example in train_data
        ...     ]
        >>>
        >>> # Create batches
        >>> batch = dm.batch(train_instances[:32])
        >>> print(batch.text.surfaces.ids.shape)  # (32, max_length)
        >>> print(batch.label.shape)  # (32,)
        >>>
        >>> # Inference without labels
        >>> test_dm = TextDataModule(text=dm.text, label=None)
        >>> test_instance = test_dm.instance(TextExample("test sentence"))
        >>> print(test_instance.label)  # None

    Note:
        - Automatically registered as JAX pytree if JAX is available
        - Mode transitions are enforced by type system
        - Fields are descriptors with mode-dependent behavior

    """

    __is_datamodule__: ClassVar[Literal[True]] = True

    _static_fields: tuple[str, ...] = dataclasses.field(default=(), init=False, repr=False, compare=False)
    _batch_size: int | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False, metadata={JAX_STATIC_FIELD: True}
    )
    __mode__: _DataModuleModeT_co | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False, metadata={JAX_STATIC_FIELD: True}
    )

    @classmethod
    @cache
    def __get_param_fields__(cls) -> Mapping[str, dataclasses.Field]:
        types = _field_types(cls)
        return {f.name: f for f in dataclasses.fields(cls) if _has_marker(types[f.name], Param)}

    @classmethod
    @cache
    def __get_extra_fields__(cls) -> Mapping[str, dataclasses.Field]:
        types = _field_types(cls)
        return {f.name: f for f in dataclasses.fields(cls) if _has_marker(types[f.name], Extra)}

    def __post_init__(self) -> None:
        if self.__mode__ not in (None, DataModuleMode.AS_CONVERTER):
            return
        params = self.__get_param_fields__()
        static_fields: list[str] = []
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, BaseTransform):
                value.__set_name__(self.__class__, field.name)
            if field.init and (
                field.metadata.get(JAX_STATIC_FIELD)
                or getattr(type(value), "__is_static__", False)
                or (field.name in params and not isinstance(value, BaseTransform))
            ):
                static_fields.append(field.name)
        self._static_fields = tuple(static_fields)

    @property
    def __field_transforms__(self) -> Mapping[str, BaseTransform]:
        assert self.__mode__ in (None, DataModuleMode.AS_CONVERTER), (
            "Field transforms are only available in converter mode"
        )
        transforms = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, BaseTransform):
                transforms[field.name] = value
            elif value is None and field.name in self.__get_param_fields__():
                args = typing.get_args(_field_types(type(self))[field.name])
                if type(None) not in args and any(
                    isinstance(origin := typing.get_origin(arg) or arg, type) and issubclass(origin, BaseTransform)
                    for arg in args
                ):
                    raise TypeError(
                        f"Missing transform for parameter {field.name!r}. Use Extra for optional transforms."
                    )
        return transforms

    @contextmanager
    def train(self) -> Iterator[None]:
        """Context manager to enable training mode for all field transforms.

        This propagates training mode to all field transforms, allowing them
        to build state (e.g., vocabularies) from training data.

        Yields:
            None

        Examples:
            >>> dm = TextDataModule(text=Tokenizer(), label=LabelIndexer())
            >>> with dm.train():
            ...     instances = [dm.instance(example) for example in train_data]
            >>> # Vocabularies are now built and frozen

        Note:
            Can only be called in AsConverter mode.

        """
        assert self.__mode__ in (None, DataModuleMode.AS_CONVERTER), (
            "DataModule must be in converter mode to enter training mode"
        )
        with ExitStack() as stack:
            for transform in self.__field_transforms__.values():
                stack.enter_context(transform.train())
            yield

    def instance(self: "DataModule[AsConverter]", obj: _T, /) -> _InstanceT:
        """Transform raw data into an instance representation.

        Applies all field transforms to create a DataModule in AsInstance mode.
        Each transform field processes the corresponding data attribute/key.

        Args:
            obj: The raw input data object.

        Returns:
            A DataModule in AsInstance mode with transformed fields.

        Examples:
            >>> dm = TextDataModule(text=Tokenizer(), label=LabelIndexer())
            >>> instance = dm.instance({"text": "hello world", "label": "positive"})
            >>> print(instance.text.surfaces)  # Tokenized text
            >>> print(instance.label)  # Label index

        Note:
            - Can only be called in `AsConverter` mode
            - Returns a new `DataModule` with `mode=AsInstance`
            - Extra fields can be `None` if data is missing

        """
        assert self.__mode__ in (None, DataModuleMode.AS_CONVERTER), (
            "DataModule must be in converter mode to create an instance"
        )

        fields = {}
        for name, transform in self.__field_transforms__.items():
            fields[name] = transform(obj)

        instance = cast(_InstanceT, dataclasses.replace(self, **fields))
        setattr(instance, "_static_fields", self._static_fields)
        setattr(instance, "__mode__", DataModuleMode.AS_INSTANCE)

        return instance

    def batch(self: "DataModule[AsConverter]", instances: Sequence[_T | _InstanceT]) -> _BatchT:
        """Collate multiple instances into a batched representation.

        Takes a sequence of raw data or instances and creates a `DataModule` in
        `AsBatch` mode. Each transform field's `batch()` method is called to collate
        the corresponding field values.

        Args:
            instances: Sequence of raw data or `DataModule` instances.

        Returns:
            A `DataModule` in `AsBatch` mode with batched tensor fields.

        Examples:
            >>> dm = TextDataModule(text=Tokenizer(), label=LabelIndexer())
            >>> instances = [dm.instance(ex) for ex in examples]
            >>> batch = dm.batch(instances)
            >>> print(batch.text.surfaces.ids.shape)  # (batch_size, seq_length)
            >>> print(batch.label.shape)  # (batch_size,)
            >>> print(len(batch))  # batch_size

        Note:
            - Can only be called in `AsConverter` mode
            - Automatically converts raw data to instances if needed
            - Returns a new `DataModule` with `mode=AsBatch`
            - Extra fields must be present for every instance or absent for the entire batch.

        Raises:
            ValueError: An extra field is present for only part of the batch.

        """
        assert self.__mode__ in (None, DataModuleMode.AS_CONVERTER), (
            "DataModule must be in converter mode to create a batch"
        )

        instances = [item if isinstance(item, DataModule) else self.instance(item) for item in instances]
        fields = {}
        for name, transform in self.__field_transforms__.items():
            can_be_optional = name in self.__class__.__get_extra_fields__()
            values = [getattr(instance, name) for instance in instances]
            if can_be_optional:
                missing = sum(value is None for value in values)
                if missing == len(values):
                    fields[name] = None
                    continue
                if missing:
                    raise ValueError(
                        f"Extra field {name!r} is missing for {missing} of {len(values)} instances. "
                        "Provide it for every instance or omit it for the entire batch."
                    )
            fields[name] = transform.batch(values)

        batch = cast(_BatchT, dataclasses.replace(self, **fields))
        setattr(batch, "_static_fields", self._static_fields)
        setattr(batch, "__mode__", DataModuleMode.AS_BATCH)

        batch._batch_size = len(instances)
        return batch

    def __call__(self, data: _T | _InstanceT, /) -> _InstanceT | None:
        if isinstance(data, self.__class__) and data.__mode__ == DataModuleMode.AS_INSTANCE:
            return cast(Optional[_InstanceT], data)
        return super().__call__(cast(_T, data))

    def _get_input_value(self, data: _T) -> _T | None:
        if self._parent is None:
            if callable(self.accessor):
                return self.accessor(data)
            elif isinstance(self.accessor, str):
                return xgetattr(data, self.accessor)
            return data
        return super()._get_input_value(data)

    def model_inputs(self: "DataModule[AsConverter]", batch: _BatchT, /) -> _ModelInputT:
        """Build model inputs from a complete batch without modifying its fields.

        Nested data modules switch modes recursively. Metadata becomes None
        and ordinary batched values (including arrays) are shared with the batch.
        """
        if self.__mode__ not in (None, DataModuleMode.AS_CONVERTER):
            raise TypeError("model_inputs must be called on a converter")
        if type(self) is not type(batch) or batch.__mode__ != DataModuleMode.AS_BATCH:
            raise TypeError(f"Expected a batch of {type(self).__name__}")

        from .basic import MetadataTransform

        transforms = self.__field_transforms__
        for name in self.__get_extra_fields__().keys() - transforms.keys():
            if getattr(batch, name) is not None:
                raise ValueError(f"No transform configured for populated extra field {name!r}")

        updates: dict[str, Any] = {}
        for name, transform in transforms.items():
            value = getattr(batch, name)
            if isinstance(transform, MetadataTransform):
                updates[name] = None
            elif isinstance(transform, DataModule) and value is not None:
                updates[name] = transform.model_inputs(value)

        inputs = dataclasses.replace(batch, **updates)
        setattr(inputs, "__mode__", DataModuleMode.AS_MODEL_INPUT)
        inputs._batch_size = batch._batch_size
        inputs._static_fields = batch._static_fields
        return cast(_ModelInputT, inputs)

    def __len__(self: "DataModule[AsBatch | AsModelInput]") -> int:
        assert self.__mode__ in (DataModuleMode.AS_BATCH, DataModuleMode.AS_MODEL_INPUT), (
            "Length is only available for batches and model inputs"
        )
        if self._batch_size is None:
            raise ValueError("Cannot determine batch size from missing or inconsistent leading dimensions")
        return self._batch_size

    def __getstate__(self) -> Mapping[str, Any]:
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        setattr(self, "__mode__", state.get("__mode__", None))
        for field in dataclasses.fields(self):
            if field.name in state:
                setattr(self, field.name, state[field.name])
