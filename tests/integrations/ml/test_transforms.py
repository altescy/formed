import dataclasses
import pickle
import string
from collections.abc import Sequence
from typing import Annotated, Any, ClassVar, Generic, Optional, Union, assert_type, cast

import numpy
import pytest
from typing_extensions import TypeVar

from formed.common.iterutils import batched
from formed.integrations.ml import (
    BaseTransform,
    CharacterTextAnalyzer,
    DataModule,
    Extra,
    LabelIndexer,
    MetadataTransform,
    Param,
    PunktTextAnalyzer,
    ScalarTransform,
    TextIndexer,
    Tokenizer,
    TokenSequenceIndexer,
)
from formed.integrations.ml.types import (  # noqa: F401
    AnalyzedText,
    AsBatch,
    AsConverter,
    AsInstance,
    AsModelInput,
    Batch,
    DataModuleMode,
    DataModuleModeT,
    SupportsReconstruct,
)

InputT = TypeVar("InputT", default=Any)
OutputT = TypeVar("OutputT")
TextBatchT = TypeVar("TextBatchT", bound=Batch, default=Any)
DataModuleT = TypeVar("DataModuleT", bound="DataModule", default=Any)
TextInput = Union[str, Sequence[str], AnalyzedText]
TextTransformT = TypeVar(
    "TextTransformT",
    bound=BaseTransform[TextInput],
    default=Any,
    covariant=True,
)


def test_transform_registries() -> None:
    from formed.workflow.colt import COLT_BUILDER

    class Fields(DataModule):
        id: BaseTransform
        value: BaseTransform
        text: DataModule

    dm = COLT_BUILDER(
        {"id": {"type": "metadata"}, "value": {"type": "scalar"}, "text": {"type": "tokenizer"}},
        Fields,
    )
    assert isinstance(dm.id, MetadataTransform)
    assert isinstance(dm.value, ScalarTransform)
    assert isinstance(dm.text, Tokenizer)
    for name, cls in (("metadata", MetadataTransform), ("scalar", ScalarTransform), ("tokenizer", Tokenizer)):
        transform = COLT_BUILDER({"type": name}, BaseTransform)
        assert isinstance(transform, cls)
        assert isinstance(transform, BaseTransform)


def test_transform_defaults_are_bound_to_each_converter() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        id: MetadataTransform[dict, str] = MetadataTransform()
        label: LabelIndexer = LabelIndexer()
        note: Extra[MetadataTransform[dict, str]] = Extra.default(MetadataTransform())

    dm = Sample()
    other = Sample(id=MetadataTransform(accessor="key"))
    assert_type(dm.id, MetadataTransform[dict, str])
    assert dm.label is not other.label
    with dm.train():
        instance = dm.instance({"id": "a", "label": "train"})
    assert_type(instance.id, str)
    assert instance.id == "a" and instance.note is None
    assert not other.label.labels
    with other.train():
        assert other.instance({"key": "b", "label": "test"}).id == "b"
    batch = dm.batch([instance])
    assert_type(batch.id, Sequence[str])
    assert batch.id == ["a"]
    inputs = dm.model_inputs(batch)
    assert_type(inputs.id, None)
    assert inputs.id is None and inputs.label is batch.label


def test_nested_data_modules_compose_as_transforms() -> None:
    class Item(DataModule[DataModuleModeT, dict, "Item[AsInstance]", "Item[AsBatch]", "Item[AsModelInput]"]):
        id: MetadataTransform[dict, str]
        value: ScalarTransform

    class Group(DataModule[DataModuleModeT, dict, "Group[AsInstance]", "Group[AsBatch]", "Group[AsModelInput]"]):
        item: Item

    class Dataset(
        DataModule[DataModuleModeT, dict, "Dataset[AsInstance]", "Dataset[AsBatch]", "Dataset[AsModelInput]"]
    ):
        group: Extra[Group] = Extra.default()

    def collate(
        transform: BaseTransform[dict, dict, Dataset[AsInstance], Dataset[AsBatch]], row: dict
    ) -> Dataset[AsBatch]:
        with transform.train():
            item = transform.instance(row)
        assert item.group is not None
        assert_type(item.group.item.id, str)
        return transform.batch([item])

    dm = Dataset(group=Group(item=Item(id=MetadataTransform(), value=ScalarTransform())))
    assert issubclass(DataModule, BaseTransform)
    assert isinstance(dm, BaseTransform)
    batch = collate(dm, {"group": {"item": {"id": "a", "value": 3}}})
    assert_type(batch.group, Group[AsBatch] | None)
    assert batch.group is not None
    assert_type(batch.group.item, Item[AsBatch])
    assert_type(batch.group.item.id, Sequence[str])
    inputs = dm.model_inputs(batch)
    assert_type(inputs.group, Group[AsModelInput] | None)
    assert inputs.group is not None
    assert_type(inputs.group.item, Item[AsModelInput])
    assert_type(inputs.group.item.id, None)
    assert_type(inputs.group.item.value, numpy.ndarray)
    assert inputs.group.item.id is None
    assert inputs.group.item.value is batch.group.item.value
    assert batch.group.item.id == ["a"]
    assert dm.model_inputs(dm.batch([{}])).group is None


def test_model_inputs_preserve_nested_type_arguments() -> None:
    IdT = TypeVar("IdT", default=str)

    class Item(
        DataModule[
            DataModuleModeT,
            dict,
            "Item[AsInstance, IdT]",
            "Item[AsBatch, IdT]",
            "Item[AsModelInput, IdT]",
        ],
        Generic[DataModuleModeT, IdT],
    ):
        id: MetadataTransform[dict, IdT]
        value: ScalarTransform

    class Source(MetadataTransform[dict, str]):
        pass

    class Pair(DataModule[DataModuleModeT, dict, "Pair[AsInstance]", "Pair[AsBatch]", "Pair[AsModelInput]"]):
        left: Item[AsConverter, int]
        right: Item[AsConverter, str]
        other: Extra[Item[AsConverter, int]] = Extra.default()
        source: Source

    dm = Pair(
        left=Item(id=MetadataTransform(), value=ScalarTransform()),
        right=Item(id=MetadataTransform(), value=ScalarTransform()),
        other=Item(id=MetadataTransform(), value=ScalarTransform()),
        source=Source(),
    )
    left = {"id": 1, "value": 2}
    right = {"id": "x", "value": 3}
    batch = dm.batch([{"left": left, "right": right, "other": left, "source": "train"}])
    assert_type(batch.left.id, Sequence[int])
    assert_type(batch.right.id, Sequence[str])
    assert_type(batch.source, Sequence[str])
    inputs = dm.model_inputs(batch)
    assert_type(inputs, Pair[AsModelInput])
    assert_type(inputs.left, Item[AsModelInput, int])
    assert_type(inputs.right, Item[AsModelInput, str])
    assert_type(inputs.other, Item[AsModelInput, int] | None)
    assert_type(inputs.right.id, None)
    assert_type(inputs.source, None)
    assert inputs.other is not None
    assert inputs.left.id is inputs.right.id is inputs.other.id is inputs.source is None
    assert inputs.right.value is batch.right.value
    assert batch.left.id == [1] and batch.right.id == ["x"] and batch.source == ["train"]


def test_model_inputs_delegate_to_nested_converter() -> None:
    class Item(DataModule[DataModuleModeT, dict, "Item[AsInstance]", "Item[AsBatch]", "Item[AsModelInput]"]):
        value: ScalarTransform
        id: MetadataTransform[dict, str]

        def model_inputs(self: "Item[AsConverter]", batch: "Item[AsBatch]", /) -> "Item[AsModelInput]":
            seen.append(batch.id)
            return assert_type(super(Item, self).model_inputs(batch), Item[AsModelInput])

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        item: Extra[Item] = Extra.default()

    seen: list[Sequence[str]] = []
    dm = Sample(item=Item(value=ScalarTransform(), id=MetadataTransform()))
    batch = dm.batch([{"item": {"value": 1, "id": "a"}}])
    inputs = dm.model_inputs(batch)
    assert_type(inputs.item, Item[AsModelInput] | None)
    assert inputs.item is not None
    assert_type(inputs.item.id, None)
    assert inputs.item.id is None
    assert dm.model_inputs(dm.batch([{}])).item is None
    assert seen == [["a"]]


def test_model_inputs_project_each_transform_in_a_union() -> None:
    class Item(DataModule[DataModuleModeT, dict, "Item[AsInstance]", "Item[AsBatch]", "Item[AsModelInput]"]):
        id: MetadataTransform[dict, str]

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        source: ScalarTransform | MetadataTransform[dict, str]
        field: Extra[Item | ScalarTransform] = Extra.default()

    dm = Sample(source=MetadataTransform(), field=Item(id=MetadataTransform()))
    batch = dm.batch([{"source": "train", "field": {"id": "a"}}])
    inputs = dm.model_inputs(batch)
    assert_type(inputs.source, numpy.ndarray | None)
    assert_type(inputs.field, Item[AsModelInput] | numpy.ndarray | None)
    assert inputs.source is None
    assert isinstance(inputs.field, Item)
    assert_type(inputs.field.id, None)
    assert inputs.field.id is None
    assert batch.source == ["train"]
    assert isinstance(batch.field, Item) and batch.field.id == ["a"]

    numeric = Sample(source=ScalarTransform(), field=ScalarTransform())
    batch = numeric.batch([{"source": 1, "field": 2}])
    inputs = numeric.model_inputs(batch)
    assert inputs.source is batch.source and inputs.field is batch.field


def test_transform_class_attributes_are_not_datamodule_fields() -> None:
    shared = ScalarTransform()
    helper = MetadataTransform()

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]"]):
        config: ClassVar[ScalarTransform] = shared
        deferred: "ClassVar[ScalarTransform]" = shared
        unannotated = helper
        value: ScalarTransform = ScalarTransform()

    dm = Sample()
    assert_type(dm.value, ScalarTransform)
    assert_type(dm.config, ScalarTransform)
    assert dm.config is dm.deferred is shared
    assert dm.unannotated is helper
    assert shared._field_name is helper._field_name is None
    assert set(dm.__field_transforms__) == {"value"}
    assert dm.value is not Sample().value
    batch = dm.batch([{"value": 3}])
    assert_type(batch.value, numpy.ndarray)
    numpy.testing.assert_array_equal(batch.value, [3])


def test_params_are_available_only_on_the_converter() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        scale: Param[int] = Param.default(2)
        name: Param[str | None] = Param.default(None)
        value: ScalarTransform

    dm = Sample(scale=3, name="train", value=ScalarTransform())
    instance = dm.instance({"value": 1})
    batch = dm.batch([instance])
    inputs = dm.model_inputs(batch)
    assert_type(dm.scale, int)
    assert_type(dm.name, str | None)
    assert_type(instance.scale, None)
    assert_type(batch.scale, None)
    assert_type(inputs.scale, None)
    assert_type(inputs.name, None)
    assert instance.scale is batch.scale is inputs.scale is None
    assert instance.name is batch.name is inputs.name is None
    assert dm.scale == 3 and dm.name == "train"
    assert inputs.value is batch.value
    assert Sample(value=ScalarTransform()).scale == 2


def test_legacy_param_state_restores_only_converter_configuration() -> None:
    from formed.integrations.ml.transforms.base import _Unavailable

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]"]):
        scale: Param[int] = Param.default(2)
        name: Param[str]
        value: ScalarTransform

    original = Sample(value=ScalarTransform(), scale=3, name="train")
    dm = Sample.__new__(Sample)
    dm.__setstate__({"__mode__": None, "value": original.value, "scale": 3, "name": "train"})
    assert_type(dm.scale, int)
    assert dm.scale == 3 and dm.name == "train"

    # Older instances used the placeholder for defaults and retained required
    # parameters, whereas batches stored the placeholder for both.
    missing = pickle.loads(pickle.dumps(_Unavailable()))
    instance = dm.instance({"value": 1})
    instance.__setstate__({"__mode__": DataModuleMode.AS_INSTANCE, "scale": missing, "name": "train"})
    assert_type(instance.scale, None)
    assert_type(instance.name, None)
    assert instance.scale is instance.name is None
    batch = dm.batch([instance])
    batch.__setstate__({"__mode__": DataModuleMode.AS_BATCH, "_batch_size": 1, "scale": missing, "name": missing})
    assert_type(batch.scale, None)
    assert_type(batch.name, None)
    assert batch.scale is batch.name is None
    assert len(batch) == 1
    numpy.testing.assert_array_equal(batch.value, [1])


def test_param_transform_is_never_bound_or_trained() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        helper: Param[ScalarTransform]
        value: ScalarTransform

    helper = ScalarTransform()
    dm = Sample(helper=helper, value=ScalarTransform())
    assert_type(dm.helper, ScalarTransform)
    assert dm.helper is helper
    assert set(dm.__field_transforms__) == {"value"}
    with dm.train():
        assert dm.value._training and not helper._training
        instance = dm.instance({"value": 1})
    batch = dm.batch([instance])
    inputs = dm.model_inputs(batch)
    assert_type(instance.helper, None)
    assert_type(batch.helper, None)
    assert_type(inputs.helper, None)
    assert instance.helper is batch.helper is inputs.helper is None
    assert helper._field_name is None


def test_deferred_annotations_and_inherited_markers() -> None:
    class Parent(DataModule):
        value: ScalarTransform

    Parent(value=ScalarTransform())

    class LocalId(MetadataTransform[dict, str]):
        pass

    class Sample(Parent):
        tag: "Extra[LocalId]" = Extra.default()
        scale: "Annotated[Param[int], 'scale']" = Param.default(2)

    dm = Sample(value=ScalarTransform(), tag=LocalId())
    assert dm.batch([{"value": 1}]).tag is None
    batch = dm.batch([{"value": 1, "tag": "a"}])
    assert batch.tag == ["a"] and dm.model_inputs(batch).tag is None
    assert dm.scale == 2 and batch.scale is None


def test_annotated_markers_preserve_mode_types() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        name: Annotated[Param[str], "configuration"]
        tag: Annotated[Extra[MetadataTransform[dict, str]], "optional id"] = Extra.default()

    dm = Sample(name="train", tag=MetadataTransform())
    instance = dm.instance({})
    batch = dm.batch([instance])
    inputs = dm.model_inputs(batch)
    assert_type(dm.name, str)
    assert_type(instance.name, None)
    assert_type(batch.name, None)
    assert_type(inputs.name, None)
    assert_type(batch.tag, Sequence[str] | None)
    assert dm.name == "train"
    assert instance.name is batch.name is inputs.name is None
    assert batch.tag is None
    assert dm.batch([{"tag": "a"}]).tag == ["a"]


def test_datamodule_mode_is_read_only() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        id: MetadataTransform[dict, str]

    dm = Sample(id=MetadataTransform())
    with pytest.raises(TypeError, match="__mode__"):
        Sample(id=dm.id, __mode__=DataModuleMode.AS_MODEL_INPUT)  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError, match="__mode__"):
        dataclasses.replace(dm, __mode__=DataModuleMode.AS_BATCH)
    with pytest.raises(AttributeError):
        dm.__mode__ = DataModuleMode.AS_MODEL_INPUT  # pyright: ignore[reportAttributeAccessIssue]
    assert dm.__mode__ == DataModuleMode.AS_CONVERTER
    assert dm.batch([{"id": "a"}]).id == ["a"]


def test_data_mode_is_set_before_post_init_and_survives_replace() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        scale: Param[int] = Param.default(2)
        value: ScalarTransform

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.__mode__ == DataModuleMode.AS_CONVERTER:
                assert self.scale == 2
                assert isinstance(self.value, ScalarTransform)
            else:
                assert self.scale is None

    dm = Sample(value=ScalarTransform())
    assert_type(dm.__mode__, AsConverter)
    assert dm.__mode__ == DataModuleMode.AS_CONVERTER
    instance = dataclasses.replace(dm.instance({"value": 3}))
    batch = dataclasses.replace(dm.batch([instance]))
    inputs = dataclasses.replace(dm.model_inputs(batch))
    assert_type(instance, Sample[AsInstance])
    assert_type(batch, Sample[AsBatch])
    assert_type(inputs, Sample[AsModelInput])
    assert_type(instance.__mode__, AsInstance)
    assert_type(batch.__mode__, AsBatch)
    assert_type(inputs.__mode__, AsModelInput)
    assert instance.__mode__ == DataModuleMode.AS_INSTANCE
    assert batch.__mode__ == DataModuleMode.AS_BATCH
    assert inputs.__mode__ == DataModuleMode.AS_MODEL_INPUT
    assert len(batch) == len(inputs) == 1


def test_legacy_batch_restores_declared_static_fields_for_jit() -> None:
    jax = pytest.importorskip("jax")

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        id: MetadataTransform[dict, str]
        note: Annotated[Extra[MetadataTransform[dict, str]], "source"] = Extra.default()
        value: ScalarTransform

    batch = cast(Sample[AsBatch], object.__new__(Sample))
    batch.__setstate__(
        {
            "__mode__": DataModuleMode.AS_BATCH,
            "_batch_size": 2,
            "id": ["a", "b"],
            "note": ["one", "two"],
            "value": numpy.array([1.0, 2.0]),
        }
    )
    assert_type(batch.id, Sequence[str])
    assert_type(batch.note, Sequence[str] | None)
    assert_type(batch.value, numpy.ndarray)
    restored = jax.jit(lambda x: x)(batch)
    assert len(restored) == 2
    assert restored.id == ["a", "b"]
    assert restored.note == ["one", "two"]
    numpy.testing.assert_array_equal(restored.value, [1.0, 2.0])


def test_legacy_converter_restores_static_fields_for_jit() -> None:
    jax = pytest.importorskip("jax")

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        id: BaseTransform[dict, str, str, Sequence[str]]
        label: LabelIndexer

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.__mode__ == DataModuleMode.AS_CONVERTER:
                raise AssertionError("Loading a fitted converter must not rerun user initialization")

    dm = Sample.__new__(Sample)
    # Converters saved before AsModelInput did not store the static field names.
    dm.__setstate__(
        {
            "__mode__": None,
            "_batch_size": None,
            "id": MetadataTransform(accessor="key"),
            "label": LabelIndexer(label2id=[("yes", 0), ("no", 1)], freeze=True),
        }
    )
    assert dm.__mode__ == DataModuleMode.AS_CONVERTER
    batch = dm.batch([{"key": "a", "label": "no"}])
    assert_type(batch.id, Sequence[str])
    restored = jax.jit(lambda x: x)(batch)
    assert restored.id == ["a"]
    numpy.testing.assert_array_equal(restored.label, [1])
    assert dm.model_inputs(batch).id is None


@pytest.mark.parametrize("accessor", ["payload", lambda row: row["payload"]])
def test_nested_accessor_stays_on_converter(accessor) -> None:
    jax = pytest.importorskip("jax")

    class Item(DataModule):
        value: ScalarTransform
        id: MetadataTransform

    class Sample(DataModule):
        item: Item

    dm = Sample(item=Item(accessor=accessor, value=ScalarTransform(), id=MetadataTransform()))
    traces = []

    @jax.jit
    def step(inputs):
        traces.append(True)
        return inputs.item.value * 2

    for value in (1, 2):
        instance = dm.instance({"payload": {"value": value, "id": str(value)}})
        batch = dataclasses.replace(dm.batch([instance]))
        inputs = dataclasses.replace(dm.model_inputs(batch))
        assert dm.item.accessor is accessor
        assert instance.item.accessor is batch.item.accessor is inputs.item.accessor is None
        assert jax.jit(lambda x: x)(batch).item.id == [str(value)]
        assert inputs.item.id is None
        numpy.testing.assert_array_equal(step(inputs), [2 * value])
    assert traces == [True]


def test_jax_excludes_converter_parameters() -> None:
    jax = pytest.importorskip("jax")

    class Sample(DataModule):
        name: "Param[str]" = Param.default("train")
        scale: Param[int] = dataclasses.field(init=False, default=Param.default(2))
        value: ScalarTransform

    dm = Sample(value=ScalarTransform())
    inputs = dm.model_inputs(dm.batch([{"value": 1}]))
    assert jax.tree_util.tree_leaves(inputs) == [inputs.value]
    traces = []

    @jax.jit
    def step(x):
        traces.append(x.name)
        return x

    assert dm.scale == 2 and inputs.scale is None
    result = step(inputs)
    assert result.name is result.scale is None
    other = Sample(name="test", value=ScalarTransform())
    assert step(other.model_inputs(other.batch([{"value": 2}]))).name is None
    assert traces == [None]


def test_model_inputs_respect_concrete_transform_with_an_abstract_annotation() -> None:
    class Words(BaseTransform[dict, str, str, Sequence[str]]):
        def instance(self, obj: str, /) -> str:
            return obj.lower()

        def batch(self, batch: Sequence[str], /) -> Sequence[str]:
            return tuple(batch)

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        text: BaseTransform[dict, str, str, Sequence[str]]
        words: Words

    rows = [{"text": "A"}, {"text": "B"}]
    words = Sample(text=Words(), words=Words(accessor="text"))
    batch = words.batch(rows)
    assert_type(batch.text, Sequence[str])
    inputs = words.model_inputs(batch)
    assert_type(inputs.text, Sequence[str] | DataModule[AsModelInput] | None)
    assert_type(inputs.words, Sequence[str])
    assert_type(inputs.words[0], str)
    assert inputs.words is batch.words
    assert inputs.text is batch.text
    assert inputs.text == ("a", "b")

    metadata = Sample(text=MetadataTransform(), words=Words(accessor="text"))
    batch = metadata.batch(rows)
    inputs = metadata.model_inputs(batch)
    assert inputs.text is None
    assert inputs.words == ("a", "b")
    assert batch.text == ["A", "B"]


def test_custom_metadata_transform() -> None:
    class Tags(MetadataTransform[dict, str]):
        def instance(self, value: str, /) -> str:
            return f"tag-{value}"

        def batch(self, batch: Sequence[str], /) -> tuple[str, ...]:
            return tuple(batch)

    class Ids(Tags):
        pass

    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]", "Sample[AsModelInput]"]):
        id: Ids
        tag: Extra[Tags] = Extra.default()

    dm = Sample(id=Ids(accessor=lambda row: str(row["id"])), tag=Tags())
    instance = dm.instance({"id": 42, "tag": "a"})
    assert_type(instance.id, str)
    assert_type(instance.tag, str | None)
    assert instance.id == "tag-42"
    batch = dm.batch([instance])
    assert_type(batch.id, Sequence[str])
    assert_type(batch.tag, Sequence[str] | None)
    inputs = dm.model_inputs(batch)
    assert_type(inputs.id, None)
    assert_type(inputs.tag, None)
    assert inputs.id is inputs.tag is None
    assert batch.id == ("tag-42",) and batch.tag == ("tag-a",)
    assert dm.model_inputs(dm.batch([{"id": 0}])).tag is None


def test_extra_requires_consistent_presence_within_a_batch() -> None:
    class Sample(DataModule):
        id: Extra[MetadataTransform] = Extra.default()
        label: Extra[ScalarTransform] = Extra.default()

    dm = Sample(id=MetadataTransform(), label=ScalarTransform())
    missing = dm.batch([{}, {}])
    assert missing.id is None and missing.label is None
    present = dm.batch([{"id": "x", "label": 0}, {"id": "y", "label": 1}])
    assert present.id == ["x", "y"]
    numpy.testing.assert_array_equal(present.label, [0, 1])
    for field in ("id", "label"):
        with pytest.raises(ValueError, match=f"Extra field '{field}' is missing for 1 of 2"):
            dm.batch([{}, {field: 1}])


def test_model_inputs_preserve_values_and_drop_only_metadata() -> None:
    class StaticScale(BaseTransform[dict, int, int, tuple[int, ...]]):
        __is_static__ = True

        def instance(self, obj: int, /) -> int:
            return obj

        def batch(self, batch: Sequence[int], /) -> tuple[int, ...]:
            return tuple(batch)

    class Sample(DataModule):
        id: MetadataTransform
        value: ScalarTransform

    class Dataset(DataModule):
        sample: Sample
        scale: StaticScale
        note: Extra[MetadataTransform] = Extra.default()
        optional: Extra[Sample] = Extra.default()

    dm = Dataset(
        sample=Sample(id=MetadataTransform(), value=ScalarTransform()),
        scale=StaticScale(),
        note=MetadataTransform(),
        optional=Sample(id=MetadataTransform(), value=ScalarTransform()),
    )
    sample = {"id": "a", "value": 1}
    batch = dm.batch([{"sample": sample, "scale": 2, "note": "hello", "optional": sample}])
    inputs = dm.model_inputs(batch)
    assert inputs.__mode__ == inputs.sample.__mode__ == inputs.optional.__mode__ == DataModuleMode.AS_MODEL_INPUT
    assert inputs.sample.id is inputs.note is inputs.optional.id is None
    assert inputs.sample.value is batch.sample.value
    assert inputs.scale == (2,)
    assert len(inputs) == len(inputs.sample) == 1
    assert batch.__mode__ == batch.sample.__mode__ == DataModuleMode.AS_BATCH
    assert batch.sample.id == batch.optional.id == ["a"] and batch.note == ["hello"]
    missing = dm.model_inputs(dm.batch([{"sample": sample, "scale": 3}]))
    assert missing.optional is missing.note is None
    with pytest.raises(TypeError, match="Expected a batch"):
        dm.model_inputs(inputs)
    with pytest.raises(TypeError, match="Expected a batch"):
        dm.model_inputs(batch.sample)
    with pytest.raises(TypeError, match="converter"):
        batch.model_inputs(batch)
    with pytest.raises(ValueError, match="populated extra field"):
        dataclasses.replace(dm, note=None).model_inputs(batch)


def test_jax_preserves_batch_size_independently_of_array_shapes() -> None:
    jax = pytest.importorskip("jax")

    class TimeFirst(BaseTransform[dict, list[int], list[int], numpy.ndarray]):
        def instance(self, obj: list[int], /) -> list[int]:
            return obj

        def batch(self, batch: Sequence[list[int]], /) -> numpy.ndarray:
            return numpy.asarray(batch).T

    class Dataset(DataModule):
        tokens: TimeFirst
        label: Extra[ScalarTransform] = Extra.default()

    rows = [{"tokens": [1, 2, 3], "label": 0}, {"tokens": [4, 5, 6], "label": 1}]
    for label in (None, ScalarTransform()):
        dm = Dataset(tokens=TimeFirst(), label=label)
        batch = dm.batch(rows)
        assert batch.tokens.shape == (3, 2)
        for data in (batch, dm.model_inputs(batch)):
            rebuilt = jax.tree_util.tree_map(lambda x: x, data)
            assert len(rebuilt) == len(data) == 2
            assert jax.tree_util.tree_structure(data) == jax.tree_util.tree_structure(rebuilt)
            added = jax.tree_util.tree_map(lambda x, y: x + y, data, rebuilt)
            numpy.testing.assert_array_equal(added.tokens, 2 * batch.tokens)


def test_jax_preserves_datamodule_modes_and_metadata() -> None:
    jax = pytest.importorskip("jax")

    class Sample(DataModule):
        id: MetadataTransform[Any, str]
        value: ScalarTransform

    class Dataset(DataModule):
        sample: Sample
        note: Extra[MetadataTransform] = Extra.default()

    dm = Dataset(sample=Sample(id=MetadataTransform(), value=ScalarTransform()), note=MetadataTransform())
    rebuilt = jax.tree_util.tree_map(lambda x: x, dm)
    item = rebuilt.instance({"sample": {"id": "a", "value": 2}, "note": "first"})
    instance = jax.tree_util.tree_map(lambda x: x, item)
    assert instance.__mode__ == item.__mode__ == DataModuleMode.AS_INSTANCE
    assert instance.sample.id == "a" and instance.note == "first"
    batch = rebuilt.batch([instance, instance])
    for result in [jax.tree_util.tree_map(lambda x: x, batch), jax.jit(lambda x: x)(batch)]:
        assert result.__mode__ == DataModuleMode.AS_BATCH
        assert len(result) == len(result.sample) == 2
        assert result.sample.id == ["a", "a"]
        assert result.note == ["first", "first"]
        numpy.testing.assert_array_equal(result.sample.value, [2, 2])
    assert jax.jit(lambda x: len(x))(batch) == 2
    inputs = dm.model_inputs(batch)
    sliced = jax.jit(lambda x: jax.tree_util.tree_map(lambda y: y[:1], x))(inputs)
    assert sliced.__mode__ == sliced.sample.__mode__ == DataModuleMode.AS_MODEL_INPUT
    assert len(sliced) == len(sliced.sample) == 2
    numpy.testing.assert_array_equal(sliced.sample.value, [2])
    assert sliced.sample.id is sliced.note is None

    missing = rebuilt.batch([{"sample": {"id": "b", "value": 3}}])
    result = jax.jit(lambda x: x)(missing)
    assert result.sample.id == ["b"]
    assert result.note is None


def test_jax_nested_metadata_preserves_original_batch_size() -> None:
    jax = pytest.importorskip("jax")

    class Info(DataModule):
        id: MetadataTransform

    class Group(DataModule):
        info: Info

    class Dataset(DataModule):
        value: ScalarTransform
        group: Group

    dm = Dataset(value=ScalarTransform(), group=Group(info=Info(id=MetadataTransform())))
    batch = dm.batch([{"value": i, "group": {"info": {"id": str(i)}}} for i in range(6)])
    inputs = dm.model_inputs(batch)
    for n in (2, 0):
        sliced = jax.tree_util.tree_map(lambda x: x[:n], inputs)
        assert sliced.value.shape == (n,)
        assert len(sliced) == len(sliced.group) == len(sliced.group.info) == 6
    assert len(inputs.group.info) == len(batch.group.info) == 6
    assert inputs.group.info.id is None
    assert batch.group.info.id == [str(i) for i in range(6)]


def test_jax_keeps_explicit_static_values() -> None:
    jax = pytest.importorskip("jax")

    class Scale(MetadataTransform[Any, int]):
        __is_static__ = True

        def batch(self, batch: Sequence[int], /) -> tuple[int, ...]:
            return tuple(batch)

    class Sample(DataModule):
        scale: MetadataTransform[Any, int]
        value: ScalarTransform

    dm = Sample(scale=Scale(), value=ScalarTransform())
    traces = []

    @jax.jit
    def scaled(batch):
        traces.append(batch.scale[0])
        return batch.value * batch.scale[0]

    for scale, value in [(2, 1), (2, 3), (4, 3)]:
        numpy.testing.assert_array_equal(scaled(dm.batch([{"scale": scale, "value": value}])), [scale * value])
    assert traces == [2, 4]
    assert dm.model_inputs(dm.batch([{"scale": 2, "value": 1}])).scale is None


def test_character_text_analyzer_round_trip() -> None:
    analyzer = CharacterTextAnalyzer()

    assert analyzer.tokenize("camelCase") == list("camelCase")
    assert analyzer("camelCase").surfaces == list("camelCase")
    assert analyzer.detokenize(list("camelCase")) == "camelCase"


@pytest.mark.parametrize("mode", ["prefix", "suffix", "separate"])
@pytest.mark.parametrize(
    "text",
    [
        "Hello, world!",
        "  leading and trailing  ",
        "Hello,\n\tworld!",
        "   ",
        "",
    ],
)
def test_punkt_text_analyzer_preserved_delimiters_round_trip(mode: str, text: str) -> None:
    analyzer = PunktTextAnalyzer(delimiter_attachment=mode)  # type: ignore[arg-type]

    assert analyzer.detokenize(analyzer.tokenize(text)) == text


def test_punkt_text_analyzer_separates_punctuation_and_whitespace() -> None:
    analyzer = PunktTextAnalyzer()

    assert analyzer.tokenize("Hello, world!") == ["Hello", ",", " ", "world", "!"]
    assert analyzer.tokenize("Hello,   world!") == ["Hello", ",", "   ", "world", "!"]


def test_punkt_text_analyzer_can_discard_and_canonically_restore_delimiters() -> None:
    analyzer = PunktTextAnalyzer(delimiter_attachment="discard", detokenization_separator="_")

    tokens = analyzer.tokenize("Hello, world!")

    assert tokens == ["Hello", "world"]
    assert analyzer.detokenize(tokens) == "Hello_world"


def test_text_indexer_reconstructs_text_with_analyzer() -> None:
    indexer = TextIndexer(analyzer=CharacterTextAnalyzer(), bos_token="<BOS>", eos_token="<EOS>")
    with indexer.train():
        instances = [indexer.instance("camelCase"), indexer.instance("snake_case")]

    batch = indexer.batch(instances)

    assert indexer.reconstruct(batch) == ["camelCase", "snake_case"]


def test_tokenizer_reconstructs_surfaces_with_analyzer() -> None:
    tokenizer = Tokenizer(
        analyzer=CharacterTextAnalyzer(),
        surfaces=TokenSequenceIndexer(),
    )
    with tokenizer.train():
        instances = [tokenizer.instance("abc"), tokenizer.instance("xyz")]
    batch = tokenizer.batch(instances)

    assert_type(instances[0].analyzer, None)
    assert_type(batch.analyzer, None)
    inputs = tokenizer.model_inputs(batch)
    assert_type(inputs.analyzer, None)
    assert instances[0].analyzer is batch.analyzer is inputs.analyzer is None
    assert tokenizer.reconstruct(batch) == ["abc", "xyz"]


class TestTextClassificationDataModule:
    @dataclasses.dataclass
    class ClassificationExample:
        id: str
        text: Union[str, Sequence[str]]
        label: Optional[Union[int, str]] = None

    class TextClassificationDataModule(
        DataModule[
            DataModuleModeT,
            InputT,
            "TextClassificationDataModule[AsInstance, InputT, TextTransformT]",
            "TextClassificationDataModule[AsBatch, InputT, TextTransformT]",
            "TextClassificationDataModule[AsModelInput, InputT, TextTransformT]",
        ],
        Generic[DataModuleModeT, InputT, TextTransformT],
    ):
        id: MetadataTransform[Any, str]
        text: TextTransformT
        label: Extra[LabelIndexer] = Extra.default()

    @pytest.fixture
    @staticmethod
    def dummy_text_classification_dataset() -> list[ClassificationExample]:
        characters = string.ascii_lowercase + " "
        dataset = []
        for i in range(50):
            num_words = 5 + (i % 5)
            words = [
                "".join(characters[(i + j) % len(characters)] for _ in range(3 + ((i + j) % 5)))
                for j in range(num_words)
            ]
            text = " ".join(words)
            label = "positive" if i % 2 == 0 else "negative"
            dataset.append(
                TestTextClassificationDataModule.ClassificationExample(
                    id=f"example_{i}",
                    text=text,
                    label=label,
                )
            )
        return dataset

    def test_text_classification_datamodule(
        self,
        dummy_text_classification_dataset: list[ClassificationExample],
    ) -> None:
        train_dataset = dummy_text_classification_dataset[:40]
        test_dataset = dummy_text_classification_dataset[40:]

        datamodule = self.TextClassificationDataModule(
            id=MetadataTransform(),
            text=Tokenizer(surfaces=TokenSequenceIndexer()),
            label=LabelIndexer(),
        )
        assert isinstance(datamodule.label, SupportsReconstruct)

        with datamodule.train():
            train_instances = [datamodule.instance(example) for example in train_dataset]
        assert len(train_instances) == len(train_dataset)

        test_instances = [datamodule.instance(example) for example in test_dataset]
        assert len(test_instances) == len(test_dataset)

        train_batches = [datamodule.batch(batch) for batch in batched(train_instances, batch_size=8)]
        assert len(train_batches) == 5

        first_batch = train_batches[0]
        assert_type(first_batch.text, Tokenizer[AsBatch])
        inputs = datamodule.model_inputs(first_batch)
        assert_type(inputs.text, Tokenizer[AsModelInput])
        assert_type(inputs.text.surfaces.ids, numpy.ndarray)
        assert inputs.text.surfaces.ids is first_batch.text.surfaces.ids
        assert inputs.id is None
        assert first_batch.id == [f"example_{i}" for i in range(8)]
        assert isinstance(first_batch.text.surfaces.ids, numpy.ndarray)
        assert first_batch.text.surfaces.ids.shape == (8, 17)
        assert isinstance(first_batch.text.surfaces.mask, numpy.ndarray)
        assert first_batch.text.surfaces.mask.shape == (8, 17)
        assert first_batch.text.surfaces.mask.sum(axis=1).tolist() == [9, 11, 13, 15, 17, 9, 11, 13]
