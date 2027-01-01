import dataclasses
import string
from collections.abc import Sequence
from typing import Any, Generic, Optional, Union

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


def test_jax_separates_batch_metadata_from_static_fields() -> None:
    jax = pytest.importorskip("jax")

    class Timestamp(ScalarTransform):
        __is_metadata__ = True

    class Scale(MetadataTransform[Any, int]):
        __is_static__ = True

        def batch(self, batch: Sequence[int], /) -> tuple[int, ...]:
            return tuple(batch)

    class Sample(DataModule):
        id: MetadataTransform[Any, str]
        value: ScalarTransform

    class Dataset(DataModule):
        sample: Sample
        timestamp: Timestamp
        scale: Scale

    dm = Dataset(sample=Sample(id=MetadataTransform(), value=ScalarTransform()), timestamp=Timestamp(), scale=Scale())
    first = dm.batch([{"sample": {"id": "a", "value": 1}, "timestamp": 10, "scale": 2}])
    second = dm.batch([{"sample": {"id": "b", "value": 3}, "timestamp": 20, "scale": 2}])
    third = dm.batch([{"sample": {"id": "b", "value": 3}, "timestamp": 20, "scale": 4}])

    paths = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(first)]
    assert paths == [".sample.value"]
    traces = []

    @jax.jit
    def scaled(batch):
        assert batch.sample.id is None and batch.timestamp is None
        traces.append(batch.scale[0])
        return batch.sample.value * batch.scale[0]

    numpy.testing.assert_array_equal(scaled(first), [2])
    numpy.testing.assert_array_equal(scaled(second), [6])
    numpy.testing.assert_array_equal(scaled(third), [12])
    assert traces == [2, 4]
    assert first.sample.id == ["a"]
    numpy.testing.assert_array_equal(first.timestamp, [10])


def test_jax_preserves_nested_metadata_converter_but_omits_its_values() -> None:
    jax = pytest.importorskip("jax")

    class Metadata(DataModule):
        __is_metadata__ = True
        timestamp: ScalarTransform

    class Sample(DataModule):
        info: Metadata
        value: ScalarTransform

    dm = Sample(info=Metadata(timestamp=ScalarTransform()), value=ScalarTransform())
    rebuilt = jax.tree_util.tree_map(lambda x: x, dm)
    row = {"info": {"timestamp": 10}, "value": 2}
    instance = rebuilt.instance(row)
    batch = rebuilt.batch([instance])
    numpy.testing.assert_array_equal(batch.info.timestamp, [10])
    assert jax.tree_util.tree_map(lambda x: x, instance).info is None
    assert jax.tree_util.tree_map(lambda x: x, batch).info is None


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
        analyzer=Param.cast(CharacterTextAnalyzer()),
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
