import dataclasses
import pickle
import string
from collections.abc import Sequence
from typing import Annotated, Any, ClassVar, Generic, Optional, Union, assert_type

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
    AsInstance,
    Batch,
    DataModuleMode,
    DataModuleModeT,
    SupportsReconstruct,
)

InputT = TypeVar("InputT", default=Any)
OutputT = TypeVar("OutputT")
TextBatchT = TypeVar("TextBatchT", bound=Batch, default=Any)
DataModuleT = TypeVar("DataModuleT", bound="DataModule", default=Any)
TextTransformT = TypeVar(
    "TextTransformT",
    bound=BaseTransform[Union[str, Sequence[str], AnalyzedText]],
    default=Any,
    covariant=True,
)


def test_transform_defaults_are_bound_to_each_converter() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]"]):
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
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]"]):
        scale: Param[int] = Param.default(2)
        name: Param[str | None] = Param.default(None)
        value: ScalarTransform

    dm = Sample(scale=3, name="train", value=ScalarTransform())
    instance = dm.instance({"value": 1})
    batch = dm.batch([instance])
    assert_type(dm.scale, int)
    assert_type(dm.name, str | None)
    assert_type(instance.scale, None)
    assert_type(batch.scale, None)
    assert instance.scale is batch.scale is None
    assert instance.name is batch.name is None
    assert dm.scale == 3 and dm.name == "train"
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
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]"]):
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
    assert_type(instance.helper, None)
    assert_type(batch.helper, None)
    assert instance.helper is batch.helper is None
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
    assert dm.scale == 2 and batch.scale is None


def test_annotated_markers_preserve_mode_types() -> None:
    class Sample(DataModule[DataModuleModeT, dict, "Sample[AsInstance]", "Sample[AsBatch]"]):
        name: Annotated[Param[str], "configuration"]
        tag: Annotated[Extra[MetadataTransform[dict, str]], "optional id"] = Extra.default()

    dm = Sample(name="train", tag=MetadataTransform())
    instance = dm.instance({})
    batch = dm.batch([instance])
    assert_type(dm.name, str)
    assert_type(instance.name, None)
    assert_type(batch.name, None)
    assert_type(batch.tag, Sequence[str] | None)
    assert dm.name == "train"
    assert instance.name is batch.name is None
    assert batch.tag is None
    assert dm.batch([{"tag": "a"}]).tag == ["a"]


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
        assert first_batch.id == [f"example_{i}" for i in range(8)]
        assert isinstance(first_batch.text.surfaces.ids, numpy.ndarray)
        assert first_batch.text.surfaces.ids.shape == (8, 17)
        assert isinstance(first_batch.text.surfaces.mask, numpy.ndarray)
        assert first_batch.text.surfaces.mask.shape == (8, 17)
        assert first_batch.text.surfaces.mask.sum(axis=1).tolist() == [9, 11, 13, 15, 17, 9, 11, 13]
