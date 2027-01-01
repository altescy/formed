from typing import Any, Generic

import formed.integrations.ml as ml
import formed.integrations.ml.types as mlt

from .types import InputT


@ml.DataModule.register("textclf::text_classification")
class TextClassificationDataModule(
    ml.DataModule[
        mlt.DataModuleModeT,
        InputT,
        "TextClassificationDataModule[mlt.AsInstance, InputT]",
        "TextClassificationDataModule[mlt.AsBatch, InputT]",
        "TextClassificationDataModule[mlt.AsModelInput, InputT]",
    ],
    Generic[mlt.DataModuleModeT, InputT],
):
    text: ml.Tokenizer
    id: ml.Extra[ml.MetadataTransform[Any, str]] = ml.Extra.default()
    label: ml.Extra[ml.LabelIndexer] = ml.Extra.default()
