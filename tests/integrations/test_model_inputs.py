"""Contract tests for the boundary between full batches and model inputs."""

# pyright: reportUnnecessaryTypeIgnoreComment=error, reportUnreachable=error

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Self, assert_type

import numpy
import torch

from formed.integrations import flax as fl
from formed.integrations import ml
from formed.integrations import torch as ft
from formed.integrations.flax.workflow import evaluate_flax_model
from formed.integrations.torch.utils import move_to_device
from formed.integrations.torch.workflow import evaluate_torch_model, predict


class Inputs(NamedTuple):
    values: torch.Tensor


class Batch(NamedTuple):
    ids: list[str]
    values: torch.Tensor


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


def test_default_passes_through_batches_even_with_a_model_inputs_method() -> None:
    class FullBatch(Batch):
        def model_inputs(self) -> Inputs:
            raise AssertionError("Conversion must be explicit")

    class FullModel(ft.BaseTorchModel[FullBatch, torch.Tensor]):
        def forward(self, inputs: FullBatch, params: None = None) -> torch.Tensor:
            assert inputs.ids == ["1", "2"]
            return inputs.values

    def collate_full(items: Sequence[int]) -> FullBatch:
        return FullBatch(*collate(items))

    loader = ml.DataLoader(ml.BasicBatchSampler(batch_size=2), collate_full)
    assert list(predict([1, 2], loader, FullModel(), lambda batch, output: output.tolist(), device="cpu")) == [1, 2]


def test_torch_projection_preserves_batches_for_metrics_and_predictions() -> None:
    loader = ml.DataLoader(ml.BasicBatchSampler(batch_size=2), collate)
    evaluator = Evaluator()
    model = Model()
    trainer = ft.TorchTrainer(
        train_dataloader=loader,
        val_dataloader=loader,
        batch_to_inputs=project,
        engine=ft.DefaultTorchTrainingEngine(optimizer=lambda params: torch.optim.SGD(params, lr=0.01)),
        callbacks=[ft.EvaluationCallback(evaluator)],
        distributor=ft.SingleDeviceDistributor("cpu"),
        max_epochs=1,
    )
    trainer.train(model, [1, 2], [3, 4])
    assert evaluator.ids == ["1", "2", "3", "4"]
    evaluator.ids.clear()
    evaluate_torch_model(model, evaluator, [5, 6], loader, batch_to_inputs=project, device="cpu")
    assert evaluator.ids == ["5", "6"]
    predictions = predict([7, 8], loader, model, lambda batch, output: batch.ids, batch_to_inputs=project, device="cpu")
    assert list(predictions) == ["7", "8"]

    # An explicit conversion replaces the default, receiving the original batch.
    def override(batch: Batch) -> Inputs:
        assert batch.ids == ["9", "10"]
        return Inputs(batch.values * 0)

    losses = predict(
        [9, 10], loader, model, lambda batch, output: [output["loss"].item()], batch_to_inputs=override, device="cpu"
    )
    assert list(losses) == [model.bias.square().item()]


def test_torch_transfers_full_batch_and_projected_inputs_together() -> None:
    # A second device without requiring GPU hardware.
    device = torch.device("meta")
    seen: list[str] = []

    class Echo(Model):
        def forward(self, inputs: Inputs, params: None = None) -> dict[str, torch.Tensor]:
            return {**super().forward(inputs, params), "values": inputs.values}

    class CheckDevice(Evaluator):
        def update(self, inputs: Batch, output: dict[str, torch.Tensor]) -> None:
            assert inputs.values.device == output["loss"].device == device
            assert inputs.values is output["values"]
            seen.extend(inputs.ids)

    def postprocess(batch: Batch, output: dict[str, torch.Tensor]) -> list[str]:
        assert batch.values.device == device
        assert batch.values is output["values"]
        return batch.ids

    model = Echo()
    evaluator = CheckDevice()
    loader = ml.DataLoader(ml.BasicBatchSampler(batch_size=2), collate)
    trainer = ft.TorchTrainer(
        train_dataloader=loader,
        val_dataloader=loader,
        batch_to_inputs=project,
        engine=ft.DefaultTorchTrainingEngine(optimizer=lambda params: torch.optim.SGD(params, lr=0.01)),
        callbacks=[ft.EvaluationCallback(evaluator)],
        distributor=ft.SingleDeviceDistributor(device),
        max_epochs=1,
    )
    trainer.train(model, [1, 2], [3, 4])
    evaluate_torch_model(model, evaluator, [5, 6], loader, batch_to_inputs=project, device=device)
    assert seen == ["1", "2", "3", "4", "5", "6"]
    predictions = predict([7, 8], loader, model, postprocess, batch_to_inputs=project, device=device)
    assert list(predictions) == ["7", "8"]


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


def test_device_transfer_preserves_tensor_aliases_added_after_init() -> None:
    @dataclass
    class Features:
        values: torch.Tensor

        def __post_init__(self) -> None:
            self.cached = self.values

    original = Features(torch.ones(2))
    moved = move_to_device(original, "meta")
    assert moved.cached is moved.values
    assert moved.cached.device.type == "meta"
    assert original.cached is original.values
    assert original.values.device.type == "cpu"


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
    from typing import TypeVar

    from formed.integrations.flax.types import IEvaluator
    from formed.integrations.ml.types import AsBatch, AsInstance, AsModelInput, DataModuleMode, DataModuleModeT

    # The public transform signature still has four parameters.
    ml.BaseTransform[dict, str, str, list[str], None]  # pyright: ignore[reportInvalidTypeArguments]

    class Fields(ml.DataModule[DataModuleModeT, dict, "Fields[AsInstance]", "Fields[AsBatch]", "Fields[AsModelInput]"]):
        value: ml.ScalarTransform
        tag: ml.MetadataTransform[dict, str]

    def check_field_kinds(dm: Fields, batch: Fields[AsBatch]) -> None:
        assert_type(batch.value, numpy.ndarray)
        assert_type(batch.tag, Sequence[str])
        inputs = dm.model_inputs(batch)
        assert_type(inputs.value, numpy.ndarray)
        assert_type(inputs.tag, None)
        Fields(value=dm.value, tag=dm.tag)
        Fields(value=dm.tag, tag=dm.tag)  # pyright: ignore[reportArgumentType]
        Fields(value=dm.value, tag=dm.value)  # pyright: ignore[reportArgumentType]

    def check_mode_boundaries(dm: Fields, instance: Fields[AsInstance]) -> None:
        Fields[AsModelInput](value=dm.value, tag=dm.tag)  # pyright: ignore[reportArgumentType]
        Fields[AsBatch](value=dm.value, tag=dm.tag)  # pyright: ignore[reportArgumentType]
        Fields[AsInstance](value=dm.value, tag=dm.tag)  # pyright: ignore[reportArgumentType]
        _wrong: Fields[AsModelInput] = Fields(value=dm.value, tag=dm.tag)  # pyright: ignore[reportAssignmentType]
        Fields(value=dm.value, tag=dm.tag, _batch_size=1)  # pyright: ignore[reportCallIssue]
        Fields(value=dm.value, tag=dm.tag, _static_fields=())  # pyright: ignore[reportCallIssue]
        Fields(value=dm.value, tag=dm.tag, __mode__=DataModuleMode.AS_MODEL_INPUT)  # pyright: ignore[reportCallIssue]
        dm.__mode__ = DataModuleMode.AS_CONVERTER  # pyright: ignore[reportAttributeAccessIssue]
        instance.value = 1.0
        instance.value = dm.value  # pyright: ignore[reportAttributeAccessIssue]
        instance.tag = dm.tag  # pyright: ignore[reportAttributeAccessIssue]

    T = TypeVar("T")

    class Collect(ml.BaseTransform[dict, T, T, Sequence[T]]):
        def instance(self, obj: T, /) -> T:
            return obj

        def batch(self, batch: Sequence[T], /) -> Sequence[T]:
            return tuple(batch)

    class Custom(ml.DataModule[DataModuleModeT, dict, "Custom[AsInstance]", "Custom[AsBatch]", "Custom[AsModelInput]"]):
        words: Collect[str]
        optional: ml.Extra[Collect[int]] = ml.Extra.default()
        param: ml.Param[Collect[str]]
        limit: ml.Param[int] = ml.Param.default(10)

    def check_param_modes(dm: Custom[DataModuleModeT], data: Custom[AsBatch] | Custom[AsModelInput]) -> None:
        assert_type(dm.limit, int | None)
        assert_type(data.limit, None)

    def check_custom_transform(dm: Custom, batch: Custom[AsBatch]) -> None:
        Custom(words=dm.words, param=dm.param, limit=3)
        Custom(words=dm.words, param=None)  # pyright: ignore[reportArgumentType]
        Custom(words=dm.words, param=dm.param, limit="3")  # pyright: ignore[reportArgumentType]
        assert_type(dm.param, Collect[str])
        assert_type(dm.limit, int)
        assert_type(dm.instance({}).limit, None)
        assert_type(dm.words, Collect[str])
        assert_type(dm.optional, Collect[int] | None)
        assert_type(batch.words, Sequence[str])
        assert_type(batch.optional, Sequence[int] | None)
        assert_type(batch.param, None)
        assert_type(batch.limit, None)
        inputs = dm.model_inputs(batch)
        assert_type(inputs.words, Sequence[str])
        assert_type(inputs.optional, Sequence[int] | None)
        assert_type(inputs.param, None)
        assert_type(inputs.limit, None)
        inputs.param.batch([])  # pyright: ignore[reportAttributeAccessIssue]
        batch.limit = 3  # pyright: ignore[reportAttributeAccessIssue]
        inputs.optional[0]  # pyright: ignore[reportOptionalSubscript]
        dm.words = ml.MetadataTransform()  # pyright: ignore[reportAttributeAccessIssue]

    class CustomMetadata(ml.MetadataTransform[dict, str]):
        pass

    class Mixed(ml.DataModule[DataModuleModeT, dict, "Mixed[AsInstance]", "Mixed[AsBatch]", "Mixed[AsModelInput]"]):
        tag: ml.MetadataTransform[dict, str] | ml.ScalarTransform
        custom: CustomMetadata | ml.ScalarTransform
        item: ml.Extra[Fields | ml.ScalarTransform] = ml.Extra.default()

    def check_union(inputs: Mixed[AsModelInput]) -> None:
        inputs.tag[0]  # pyright: ignore[reportOptionalSubscript]
        if inputs.tag is None:
            assert_type(inputs.tag, None)
            assert_type(inputs, Mixed[AsModelInput])
            assert_type(inputs.item, Fields[AsModelInput] | numpy.ndarray | None)
        else:
            assert_type(inputs.tag, numpy.ndarray)
        if inputs.custom is None:
            assert_type(inputs.custom, None)
            assert_type(inputs, Mixed[AsModelInput])
        if isinstance(inputs.item, Fields):
            inputs.item.tag[0]  # pyright: ignore[reportOptionalSubscript]

    class Container(
        ml.DataModule[DataModuleModeT, dict, "Container[AsInstance]", "Container[AsBatch]", "Container[AsModelInput]"]
    ):
        tag: ml.BaseTransform[dict, str, str, Sequence[str]]
        field: ml.BaseTransform[dict, dict, Fields[AsInstance], Fields[AsBatch]]
        optional: ml.Extra[ml.BaseTransform[dict, dict, Fields[AsInstance], Fields[AsBatch]]] = ml.Extra.default()

    def check_general_modes(x: Container[AsBatch] | Container[AsModelInput]) -> None:
        assert_type(x.tag, Sequence[str] | ml.DataModule[AsModelInput] | None)
        assert_type(x.optional, Fields[AsBatch] | None | ml.DataModule[AsModelInput])

    def check_general_transform(dm: Fields, batch: Container[AsBatch]) -> None:
        container = Container(tag=ml.MetadataTransform(), field=dm, optional=dm)
        assert_type(batch.tag, Sequence[str])
        assert_type(batch.field, Fields[AsBatch])
        assert_type(batch.optional, Fields[AsBatch] | None)
        inputs = container.model_inputs(batch)
        assert_type(inputs.tag, Sequence[str] | ml.DataModule[AsModelInput] | None)
        inputs.tag[0]  # pyright: ignore[reportOptionalSubscript, reportIndexIssue]
        if isinstance(inputs.tag, Sequence):
            assert_type(inputs.tag[0], str)
        assert_type(inputs.field, Fields[AsBatch] | None | ml.DataModule[AsModelInput])
        assert_type(inputs.optional, Fields[AsBatch] | None | ml.DataModule[AsModelInput])
        inputs.field.tag  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]

    class Samples(
        ml.DataModule[DataModuleModeT, dict, "Samples[AsInstance]", "Samples[AsBatch]", "Samples[AsModelInput]"]
    ):
        id: ml.MetadataTransform[Any, str]
        text: ml.Tokenizer
        note: ml.Extra[ml.MetadataTransform[Any, str]] = ml.Extra.default()
        label: ml.Extra[ml.LabelIndexer] = ml.Extra.default()

    def check_metadata(dm: Samples) -> None:
        assert_type(dm.note, ml.MetadataTransform[Any, str] | None)
        instance = dm.instance({"id": "a", "text": "Hello"})
        assert_type(instance, Samples[AsInstance])
        assert_type(instance.id, str)
        assert_type(instance.note, str | None)
        batch = dm.batch([instance])
        assert_type(batch, Samples[AsBatch])
        assert_type(batch.id, Sequence[str])
        assert_type(batch.note, Sequence[str] | None)
        assert_type(batch.text, ml.Tokenizer[AsBatch])
        inputs = dm.model_inputs(batch)
        assert_type(inputs, Samples[AsModelInput])
        check_batch_or_inputs(batch)
        check_batch_or_inputs(inputs)
        check_batch_or_inputs(instance)  # pyright: ignore[reportArgumentType]
        check_batch_or_inputs(dm)  # pyright: ignore[reportArgumentType]
        assert_type(inputs.id, None)
        assert_type(inputs.note, None)
        assert_type(inputs.text, ml.Tokenizer[AsModelInput])
        assert_type(inputs.text.surfaces.ids, numpy.ndarray)
        assert_type(inputs.label, numpy.ndarray | None)
        assert_type(len(inputs), int)
        inputs.id[0]  # pyright: ignore[reportOptionalSubscript]
        dm.model_inputs(instance)  # pyright: ignore[reportArgumentType]
        dm.model_inputs(inputs)  # pyright: ignore[reportArgumentType]
        batch.model_inputs(batch)  # pyright: ignore[reportAttributeAccessIssue]
        batch.label = ml.LabelIndexer()  # pyright: ignore[reportAttributeAccessIssue]
        inputs.label = ml.LabelIndexer()  # pyright: ignore[reportAttributeAccessIssue]
        inputs.note = ml.MetadataTransform()  # pyright: ignore[reportAttributeAccessIssue]

    def check_batch_or_inputs(data: Samples[AsBatch] | Samples[AsModelInput]) -> None:
        assert_type(data.id, Sequence[str] | None)
        assert_type(data.note, Sequence[str] | None)
        assert_type(data.text, ml.Tokenizer[AsBatch] | ml.Tokenizer[AsModelInput])
        assert_type(data.label, numpy.ndarray | None)
        data.id[0]  # pyright: ignore[reportOptionalSubscript]

    def check_modes(
        dm: Samples,
        loader: ml.DataLoader[int, Samples[AsBatch]],
        flax_model: fl.BaseFlaxModel[Samples[AsModelInput], int],
        torch_model: ft.BaseTorchModel[Samples[AsModelInput], int],
        raw_flax: fl.BaseFlaxModel[Samples[AsBatch], int],
        raw_torch: ft.BaseTorchModel[Samples[AsBatch], int],
        evaluator: IEvaluator[Samples[AsBatch], int],
    ) -> None:
        flax = fl.FlaxTrainer(train_dataloader=loader, batch_to_inputs=dm.model_inputs)
        torch_trainer = ft.TorchTrainer(train_dataloader=loader, batch_to_inputs=dm.model_inputs)
        assert_type(flax, fl.FlaxTrainer[int, Samples[AsBatch], Samples[AsModelInput], Any, None])
        assert_type(torch_trainer, ft.TorchTrainer[int, Samples[AsBatch], Samples[AsModelInput], Any, None])
        flax.train(flax_model, [1])
        torch_trainer.train(torch_model, [1])
        flax.train(raw_flax, [1])  # pyright: ignore[reportArgumentType]
        torch_trainer.train(raw_torch, [1])  # pyright: ignore[reportArgumentType]
        fl.FlaxTrainer(train_dataloader=loader).train(raw_flax, [1])
        ft.TorchTrainer(train_dataloader=loader).train(raw_torch, [1])
        fl.FlaxTrainer(train_dataloader=loader).train(flax_model, [1])  # pyright: ignore[reportArgumentType]
        ft.TorchTrainer(train_dataloader=loader).train(torch_model, [1])  # pyright: ignore[reportArgumentType]

        evaluate_flax_model(flax_model, evaluator, [1], loader, batch_to_inputs=dm.model_inputs)
        evaluate_torch_model(torch_model, evaluator, [1], loader, batch_to_inputs=dm.model_inputs)
        evaluate_flax_model(flax_model, evaluator, [1], loader)  # pyright: ignore[reportArgumentType]
        evaluate_torch_model(torch_model, evaluator, [1], loader)  # pyright: ignore[reportArgumentType]
        evaluate_flax_model(
            raw_flax,
            evaluator,
            [1],
            loader,
            batch_to_inputs=dm.model_inputs,  # pyright: ignore[reportArgumentType]
        )
        evaluate_torch_model(
            raw_torch,
            evaluator,
            [1],
            loader,
            batch_to_inputs=dm.model_inputs,  # pyright: ignore[reportArgumentType]
        )

    # CI checks these with Pyright. An expected error disappearing also fails the test.
    def check_types(
        loader: ml.DataLoader[int, Batch],
        flax_model: fl.BaseFlaxModel[Inputs, int],
        torch_model: Model,
        batch: Batch,
        evaluator: IEvaluator[Batch, int],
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
        evaluate_flax_model(flax_model, evaluator, [1], loader)  # pyright: ignore[reportArgumentType]
        predict([1], loader, torch_model, lambda b, o: b.ids)  # pyright: ignore[reportArgumentType]
        evaluate_flax_model(flax_model, evaluator, [1], loader, batch_to_inputs=project)
        evaluate_torch_model(torch_model, Evaluator(), [1], loader, batch_to_inputs=project)
        predict([1], loader, torch_model, lambda b, o: b.ids, batch_to_inputs=project)
