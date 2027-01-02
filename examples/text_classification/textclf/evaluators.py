from collections.abc import Sequence
from copy import deepcopy

import jax
import numpy
import torch
from typing_extensions import Self

import formed.integrations.ml as ml
import formed.integrations.ml.types as mlt

from .datamodules import TextClassificationDataModule
from .flax import FlaxClassifierOutput
from .torch import TorchClassifierOutput


def _to_host(values: list[torch.Tensor | jax.Array]) -> Sequence[torch.Tensor | jax.Array | numpy.ndarray]:
    if len(values) <= 1:
        return values
    if isinstance(values[0], torch.Tensor):
        if values[0].device.type == "cpu":
            return values
        # Copy the chunk once, then restore the batch boundaries on the host.
        tensors = []
        for value in values:
            assert isinstance(value, torch.Tensor)
            tensors.append(value.reshape(-1))
        return torch.cat(tensors).cpu().split([v.numel() for v in tensors])
    return jax.device_get(values)


class ClassificationEvaluator:
    def __init__(
        self,
        metrics: Sequence[ml.MulticlassClassificationMetric],
        label_metrics: Sequence[ml.BinaryClassificationMetric] = (),
        datamodule: TextClassificationDataModule[mlt.AsConverter] | None = None,
        buffer_size: int = 1,
    ) -> None:
        assert not label_metrics or (datamodule is not None and datamodule.label), (
            "Label metrics require a datamodule to provide label information."
        )
        if buffer_size < 1:
            raise ValueError("buffer_size must be positive")
        self._buffer_size = buffer_size
        self._losses: list[torch.Tensor | jax.Array] = []
        self._predictions: list[torch.Tensor | jax.Array] = []
        self._targets: list[numpy.ndarray] = []
        self._loss = ml.Average("loss")
        self._metrics = metrics
        self._datamodule = datamodule
        self._label_metrics: dict[mlt.Label, Sequence[ml.BinaryClassificationMetric]] = {}
        if datamodule is not None and datamodule.label:
            for label in datamodule.label.labels:
                self._label_metrics[label] = deepcopy(label_metrics)

    def update(
        self,
        inputs: TextClassificationDataModule[mlt.AsBatch],
        output: FlaxClassifierOutput | TorchClassifierOutput,
    ) -> None:
        if output.loss is not None:
            loss = output.loss
            self._losses.append(loss.detach() if isinstance(loss, torch.Tensor) else loss)
        if inputs.label is not None:
            label = output.label
            self._predictions.append(label.detach() if isinstance(label, torch.Tensor) else label)
            self._targets.append(inputs.label)
        if max(len(self._losses), len(self._predictions)) >= self._buffer_size:
            self._flush()

    def _flush(self) -> None:
        self._loss.update([loss.item() for loss in _to_host(self._losses)])
        self._losses.clear()
        for prediction, target in zip(_to_host(self._predictions), self._targets, strict=True):
            predictions = prediction.tolist()
            targets = target.tolist()
            for metric in self._metrics:
                metric.update(metric.Input(predictions=predictions, targets=targets))
            if self._label_metrics and self._datamodule is not None and self._datamodule.label:
                labels_pred = self._datamodule.label.reconstruct(numpy.array(predictions))
                labels_true = self._datamodule.label.reconstruct(numpy.array(targets))
                for label, metrics in self._label_metrics.items():
                    binarized_pred = [lbl == label for lbl in labels_pred]
                    binarized_true = [lbl == label for lbl in labels_true]
                    for metric in metrics:
                        metric.update(
                            metric.Input(
                                predictions=binarized_pred,
                                targets=binarized_true,
                            )
                        )

        self._predictions.clear()
        self._targets.clear()

    def compute(self) -> dict[str, float]:
        self._flush()
        metrics = self._loss.compute()
        for metric in self._metrics:
            metrics.update(metric.compute())
        for label, metrics_list in self._label_metrics.items():
            for metric in metrics_list:
                label_metric = metric.compute()
                for key, value in label_metric.items():
                    metrics[f"{label}/{key}"] = value
        return metrics

    def reset(self) -> None:
        self._predictions.clear()
        self._targets.clear()
        self._losses.clear()
        self._loss.reset()
        for metric in self._metrics:
            metric.reset()

    def clone(self) -> Self:
        return deepcopy(self)
