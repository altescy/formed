"""Contract tests for the boundary between full batches and model inputs."""

# pyright: reportUnnecessaryTypeIgnoreComment=error

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Self, assert_type

import torch

from formed.common.training import default_model_inputs
from formed.integrations import flax as fl
from formed.integrations import ml
from formed.integrations import torch as ft
from formed.integrations.torch.utils import move_to_device
from formed.integrations.torch.workflow import evaluate_torch_model, predict


class Inputs(NamedTuple):
    values: torch.Tensor


class Batch(NamedTuple):
    ids: list[str]
    values: torch.Tensor


class AutoBatch(Batch):
    def model_inputs(self) -> Inputs:
        return Inputs(self.values)


def collate(items: Sequence[int]) -> Batch:
    return Batch([str(i) for i in items], torch.tensor(items, dtype=torch.float32))


def project(batch: Batch) -> Inputs:
    return Inputs(batch.values)


class Model(ft.BaseTorchModel[Inputs, dict[str, torch.Tensor]]):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs: Inputs, params: None = None) -> dict[str, torch.Tensor]:
        assert isinstance(inputs, Inputs)
        return {"loss": (inputs.values + self.bias).square().mean()}


class Evaluator:
    def __init__(self) -> None:
        self.ids: list[str] = []

    def update(self, inputs: Batch, output: dict[str, torch.Tensor]) -> None:
        self.ids.extend(inputs.ids)

    def compute(self) -> dict[str, float]:
        return {}

    def reset(self) -> None:
        pass

    def clone(self) -> Self:
        return self


def test_model_inputs_uses_bound_callable() -> None:
    @dataclass
    class WithConverter:
        model_inputs: Callable[[], int]

    class WithProperty:
        @property
        def model_inputs(self) -> Callable[[], int]:
            return lambda: 2

    from_field = default_model_inputs(WithConverter(lambda: 1))
    from_property = default_model_inputs(WithProperty())
    assert_type(from_field, int)
    assert_type(from_property, int)
    assert (from_field, from_property) == (1, 2)


def test_model_inputs_data_field_is_not_a_converter() -> None:
    @dataclass
    class Record:
        model_inputs: str = "metadata"

    record = Record()
    assert default_model_inputs(record) is record


def test_torch_projection_preserves_batches_for_metrics_and_predictions() -> None:
    def collate_auto(items: Sequence[int]) -> AutoBatch:
        return AutoBatch(*collate(items))

    loader = ml.DataLoader(ml.BasicBatchSampler(batch_size=2), collate_auto)
    evaluator = Evaluator()
    model = Model()
    trainer = ft.TorchTrainer(
        train_dataloader=loader,
        val_dataloader=loader,
        engine=ft.DefaultTorchTrainingEngine(optimizer=lambda params: torch.optim.SGD(params, lr=0.01)),
        callbacks=[ft.EvaluationCallback(evaluator)],
        distributor=ft.SingleDeviceDistributor("cpu"),
        max_epochs=1,
    )
    trainer.train(model, [1, 2], [3, 4])
    assert evaluator.ids == ["1", "2", "3", "4"]
    evaluator.ids.clear()
    evaluate_torch_model(model, evaluator, [5, 6], loader, device="cpu")
    assert evaluator.ids == ["5", "6"]
    predictions = predict([7, 8], loader, model, lambda batch, output: batch.ids, device="cpu")
    assert list(predictions) == ["7", "8"]

    # An explicit conversion replaces the default, receiving the original batch.
    def override(batch: AutoBatch) -> Inputs:
        assert batch.ids == ["9", "10"]
        return Inputs(batch.values * 0)

    losses = predict(
        [9, 10], loader, model, lambda batch, output: [output["loss"].item()], batch_to_inputs=override, device="cpu"
    )
    assert list(losses) == [model.bias.square().item()]


def test_device_transfer_preserves_container_types_and_uninitialized_fields() -> None:
    @dataclass
    class Features:
        values: torch.Tensor
        cache: torch.Tensor = field(init=False)

    features = Features(torch.ones(2))
    counts = Counter({"a": 1})
    shape = torch.Size([2, 3])
    moved, moved_counts, moved_shape = move_to_device((features, counts, shape), "meta")
    assert moved.values.device.type == "meta"
    assert features.values.device.type == "cpu"
    assert not hasattr(moved, "cache")
    assert isinstance(moved_counts, Counter) and moved_counts == counts
    assert isinstance(moved_shape, torch.Size) and moved_shape == shape


def test_device_transfer_does_not_mutate_shared_batch() -> None:
    batch = collate([1, 2])
    inputs = project(batch)
    moved = move_to_device(inputs, "meta")
    assert isinstance(moved, Inputs)
    assert moved.values.device.type == "meta"
    assert batch.values.device.type == "cpu"

    @dataclass(frozen=True, slots=True)
    class Features:
        values: torch.Tensor

    features = Features(batch.values)
    moved_features = move_to_device([features, features], "meta")
    assert moved_features[0] is moved_features[1]
    assert moved_features[0].values.device.type == "meta"
    assert features.values.device.type == "cpu"


if TYPE_CHECKING:
    from formed.integrations.ml.types import AsBatch, AsInstance, DataModuleModeT

    class Samples(ml.DataModule[DataModuleModeT, dict[str, str], "Samples[AsInstance]", "Samples[AsBatch]"]):
        id: ml.MetadataTransform[Any, str]
        note: ml.Extra[ml.MetadataTransform[Any, str]] = ml.Extra.default()

        def model_inputs(self: "Samples[AsBatch]") -> Inputs:
            return Inputs(torch.arange(len(self)))

    def check_metadata(dm: Samples) -> None:
        assert_type(dm.note, ml.MetadataTransform[Any, str] | None)
        instance = dm.instance({"id": "a"})
        assert_type(instance, Samples[AsInstance])
        assert_type(instance.id, str)
        assert_type(instance.note, str | None)
        batch = dm.batch([instance])
        assert_type(batch, Samples[AsBatch])
        assert_type(batch.id, Sequence[str])
        assert_type(batch.note, Sequence[str] | None)
        assert_type(batch.model_inputs(), Inputs)
        assert_type(default_model_inputs(batch), Inputs)
        instance.model_inputs()  # pyright: ignore[reportAttributeAccessIssue]

    def check_default(
        loader: ml.DataLoader[dict[str, str], Samples[AsBatch]],
        auto_loader: ml.DataLoader[int, AutoBatch],
        flax_model: fl.BaseFlaxModel[Inputs, int],
        full_batch_model: fl.BaseFlaxModel[Samples[AsBatch], int],
        torch_model: Model,
    ) -> None:
        trainer = fl.FlaxTrainer(train_dataloader=loader)
        assert_type(trainer, fl.FlaxTrainer[dict[str, str], Samples[AsBatch], Inputs, Any, None])
        trainer.train(flax_model, [])
        trainer.train(full_batch_model, [])  # pyright: ignore[reportArgumentType]
        full_batch = fl.FlaxTrainer(train_dataloader=loader, batch_to_inputs=lambda batch: batch)
        full_batch.train(full_batch_model, [])
        torch_trainer = ft.TorchTrainer(train_dataloader=auto_loader)
        assert_type(torch_trainer, ft.TorchTrainer[int, AutoBatch, Inputs, Any, None])
        torch_trainer.train(torch_model, [1])
        evaluate_torch_model(torch_model, Evaluator(), [1], auto_loader)

    # CI checks these with Pyright. An expected error disappearing also fails the test.
    def check_types(
        loader: ml.DataLoader[int, Batch],
        flax_model: fl.BaseFlaxModel[Inputs, int],
        torch_model: Model,
        batch: Batch,
    ) -> None:
        assert_type(batch.ids, list[str])
        assert_type(project(batch), Inputs)
        project(batch).ids  # pyright: ignore[reportAttributeAccessIssue]
        assert_type(flax_model(project(batch)), int)
        assert_type(torch_model(project(batch)), dict[str, torch.Tensor])
        flax_model(batch)  # pyright: ignore[reportArgumentType]
        torch_model(batch)  # pyright: ignore[reportArgumentType]

        torch_trainer = ft.TorchTrainer(train_dataloader=loader, batch_to_inputs=project)
        flax_trainer = fl.FlaxTrainer(train_dataloader=loader, batch_to_inputs=project)
        assert_type(torch_trainer, ft.TorchTrainer[int, Batch, Inputs, Any, None])
        assert_type(flax_trainer, fl.FlaxTrainer[int, Batch, Inputs, Any, None])
        torch_trainer.train(torch_model, [1])
        flax_trainer.train(flax_model, [1])
        ft.TorchTrainer[int, Batch, Inputs](train_dataloader=loader)  # pyright: ignore[reportArgumentType]
        fl.FlaxTrainer[int, Batch, Inputs](train_dataloader=loader)  # pyright: ignore[reportArgumentType]
        ft.TorchTrainer(train_dataloader=loader).train(torch_model, [1])  # pyright: ignore[reportArgumentType]
        fl.FlaxTrainer(train_dataloader=loader).train(flax_model, [1])  # pyright: ignore[reportArgumentType]
        ft.EvaluationCallback[Inputs, dict[str, torch.Tensor]](Evaluator())  # pyright: ignore[reportArgumentType]
        evaluate_torch_model(torch_model, Evaluator(), [1], loader)  # pyright: ignore[reportArgumentType]
