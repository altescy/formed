from typing import Any, Generic, NamedTuple

import numpy

import formed.integrations.ml as ml
import formed.integrations.ml.types as mlt

from .types import InputT


class TextClassifierInput(NamedTuple):
    text: ml.Tokenizer[mlt.AsBatch]
    label: numpy.ndarray | None


@ml.DataModule.register("textclf::text_classification")
class TextClassificationDataModule(
    ml.DataModule[
        mlt.DataModuleModeT,
        InputT,
        "TextClassificationDataModule[mlt.AsInstance, InputT]",
        "TextClassificationDataModule[mlt.AsBatch, InputT]",
    ],
    Generic[mlt.DataModuleModeT, InputT],
):
    text: ml.Tokenizer
    id: ml.Extra[ml.MetadataTransform[Any, str]] = ml.Extra.default()
    label: ml.Extra[ml.LabelIndexer] = ml.Extra.default()

    @staticmethod
    def model_inputs(batch: "TextClassificationDataModule[mlt.AsBatch]") -> TextClassifierInput:
        return TextClassifierInput(batch.text, batch.label)
