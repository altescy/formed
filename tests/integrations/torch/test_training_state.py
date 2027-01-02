from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from formed.integrations.ml import BasicBatchSampler, DataLoader
from formed.integrations.torch import (
    BaseDistributor,
    BaseTorchModel,
    DefaultTorchTrainingEngine,
    DistributedDataParallelDistributor,
    EarlyStoppingCallback,
    SingleDeviceDistributor,
    StopEarly,
    TorchTrainer,
    TorchTrainingCallback,
)
from formed.workflow import MemoryWorkflowOrganizer, Metrics, WorkflowCallback, WorkflowExecutionAborted, WorkflowReport


class Scalar(BaseTorchModel[torch.Tensor, dict[str, torch.Tensor], None]):
    def __init__(self, value: float = 0.0) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))

    def forward(self, inputs: torch.Tensor, params: None = None) -> dict[str, torch.Tensor]:
        return {"loss": (self.weight - inputs).square().mean()}


def setup_training(distributor: BaseDistributor, *callbacks: TorchTrainingCallback):
    engine = DefaultTorchTrainingEngine(
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        gradient_accumulation_steps=2,
    )
    trainer = TorchTrainer(
        train_dataloader=DataLoader(BasicBatchSampler(batch_size=1), torch.tensor),
        engine=engine,
        max_epochs=1,
        distributor=distributor,
        callbacks=callbacks,
    )
    return trainer, engine


def test_trainer_sets_mode_once_per_batch_and_restores_after_evaluation() -> None:
    modes: list[bool] = []

    class Model(Scalar):
        def train(self, mode: bool = True):
            modes.append(mode)
            return super().train(mode)

    loader = DataLoader(BasicBatchSampler(batch_size=1), torch.tensor)
    model = Model()
    trainer = TorchTrainer(train_dataloader=loader, val_dataloader=loader, max_epochs=1)
    state = trainer.train(model, [1.0, 2.0], [3.0, 4.0])
    assert modes == [True, True, False, True]
    assert model.weight.grad is not None
    assert state.get_gradient_norm() == pytest.approx(abs(model.weight.grad.item()))


def _check_ddp_accumulation(rank: int, url: str) -> None:
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    distributor = DistributedDataParallelDistributor(backend="gloo", rank=rank, world_size=2)
    gradients = []

    class Record(TorchTrainingCallback):
        def on_batch_end(self, trainer: object, model: Any, state, epoch, output):
            gradients.append(model.module.weight.grad.item())

    engine = DefaultTorchTrainingEngine(
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        gradient_accumulation_steps=2,
        ddp_no_sync=True,
    )
    trainer = TorchTrainer(
        train_dataloader=DataLoader(BasicBatchSampler(batch_size=1), torch.tensor),
        engine=engine,
        distributor=distributor,
        callbacks=[Record()],
        max_epochs=1,
    )
    model = Scalar()
    target = 1.0 + 2 * rank
    state = trainer.train(model, [target] * 3)
    # Only the first gradient is local. Both the full window and the tail synchronize.
    assert gradients == pytest.approx([-2 * target, -4.0, -3.2])
    assert state.pending_batches == 0
    assert model.weight.item() == pytest.approx(0.72)


@pytest.mark.skipif(not dist.is_gloo_available() or torch.cuda.is_available(), reason="CPU Gloo test")
def test_ddp_syncs_at_update_and_epoch_tail(tmp_path: Path) -> None:
    spawn(_check_ddp_accumulation, args=((tmp_path / "accum").as_uri(),), nprocs=2)


def test_resume_during_accumulation(tmp_path: Path) -> None:
    trainer, engine = setup_training(SingleDeviceDistributor("cpu"))
    first, resumed = Scalar(), Scalar()
    original = engine.create_state(trainer, first)
    restored = engine.create_state(trainer, resumed)
    engine.train_step(torch.tensor(1.0), original, trainer)
    saved = tmp_path / "state.pt"
    torch.save(original.state_dict(), saved)
    engine.train_step(torch.tensor(1.0), original, trainer)
    restored.load_state_dict(torch.load(saved, weights_only=True))
    engine.train_step(torch.tensor(1.0), restored, trainer)
    assert first.weight.item() == resumed.weight.item() == pytest.approx(0.2)
    assert original.step == restored.step == 2
    assert "gradients" not in restored.state_dict()


@pytest.mark.parametrize(("count", "expected"), [(1, 0.2), (2, 0.2), (3, 0.36)])
def test_accumulation_tail(count: int, expected: float) -> None:
    trainer, _ = setup_training(SingleDeviceDistributor("cpu"))
    model = Scalar()
    state = trainer.train(model, [1.0] * count)
    assert state.pending_batches == 0
    assert state.step == count
    assert model.weight.item() == pytest.approx(expected)


def test_restore_only_best_from_current_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    trainer, engine = setup_training(SingleDeviceDistributor("cpu"))
    callback = EarlyStoppingCallback(metric="-val/loss")
    first = Scalar(7.0)
    state = engine.create_state(trainer, first)
    callback.on_training_start(trainer, first, state)
    callback.on_eval_end(trainer, first, state, {"loss": 1.0}, "val/")
    first.weight.detach().zero_()
    callback.on_training_end(trainer, first, state)
    callback.on_training_cleanup()
    assert first.weight.item() == 7.0
    second = Scalar(2.0)
    state = engine.create_state(trainer, second)
    callback.on_training_start(trainer, second, state)
    callback.on_eval_end(trainer, second, state, {"loss": 0.0}, "train/")
    callback.on_training_end(trainer, second, state)
    callback.on_training_cleanup()
    assert second.weight.item() == 2.0


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (None, ["start1", "start2", "end1", "end2", "cleanup2", "cleanup1"]),
        ("stop", ["start1", "start2", "end1", "end2", "cleanup2", "cleanup1"]),
        ("start2", ["start1", "start2", "cleanup1"]),
        ("end1", ["start1", "start2", "end1", "cleanup2", "cleanup1"]),
        ("cleanup2", ["start1", "start2", "end1", "end2", "cleanup2", "cleanup1"]),
    ],
)
def test_callback_lifecycle(failure: str | None, expected: list[str]) -> None:
    events: list[str] = []

    class Distributor(SingleDeviceDistributor):
        def cleanup(self):
            events.append("distributor")

    class Callback(TorchTrainingCallback):
        def __init__(self, name: str):
            self.name = name

        def record(self, event: str):
            events.append(event + self.name)
            if event + self.name == failure:
                raise RuntimeError(failure)

        def on_training_start(self, trainer: object, model: object, state) -> None:
            self.record("start")

        def on_batch_end(self, trainer: Any, model: Any, state, epoch, output) -> None:
            if failure == "stop":
                raise StopEarly()

        def on_training_end(self, trainer: object, model: object, state):
            self.record("end")
            return state

        def on_training_cleanup(self) -> None:
            self.record("cleanup")

    trainer, _ = setup_training(Distributor("cpu"), Callback("1"), Callback("2"))
    if failure is None or failure == "stop":
        state = trainer.train(Scalar(), [1.0, 1.0])
        assert state.step == (1 if failure else 2)
    else:
        with pytest.raises(RuntimeError, match=failure):
            trainer.train(Scalar(), [1.0, 1.0])
    assert events == [*expected, "distributor"]


@pytest.mark.parametrize("error", [WorkflowExecutionAborted(), KeyboardInterrupt(), ValueError("training failed")])
def test_interruption_preserved_during_cleanup(error: BaseException) -> None:
    early_stop = EarlyStoppingCallback()
    paths: list[Path] = []

    class Interrupt(TorchTrainingCallback):
        def on_batch_end(self, trainer: Any, model: Any, state, epoch, output) -> None:
            early_stop.on_eval_end(trainer, model, state, {"loss": 1.0}, "train/")
            assert early_stop._checkpoint is not None
            paths.append(Path(early_stop._checkpoint.name))
            model.weight.detach().zero_()
            raise error

        def on_training_cleanup(self) -> None:
            raise OSError("cleanup failed")

    trainer, _ = setup_training(SingleDeviceDistributor("cpu"), early_stop, Interrupt())
    model = Scalar(7.0)
    with pytest.raises(type(error)) as caught:
        trainer.train(model, [1.0])
    assert caught.value is error
    assert any("cleanup failed" in note for note in error.__notes__)
    assert model.weight.item() == 0.0
    assert early_stop._checkpoint is None
    assert not paths[0].exists()


def _check_ranks(rank: int, url: str) -> None:
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        distributor = DistributedDataParallelDistributor(backend="gloo", rank=rank, world_size=2)
        loader = distributor.prepare_data_loader(list(range(8)), batch_size=2)
        ids = torch.cat(list(loader))
        assert sorted(torch.cat(distributor.all_gather(ids)).tolist()) == list(range(8))
        assert distributor.reduce(ids.sum(), op="sum").item() == sum(range(8))

        trainer, engine = setup_training(distributor)
        model = Scalar(3.0)
        state = engine.create_state(trainer, model)
        callback = EarlyStoppingCallback(patience=1, metric="-val/loss")
        callback.on_training_start(trainer, model, state)
        callback.on_eval_end(trainer, model, state, {"loss": 0.5}, "train/")
        dist.all_reduce(torch.ones(1))
        callback.on_eval_end(trainer, model, state, {"loss": 1.0}, "val/")
        model.weight.detach().zero_()
        with pytest.raises(StopEarly):
            callback.on_eval_end(trainer, model, state, {"loss": 2.0 - 2 * rank}, "val/")
        callback.on_training_end(trainer, model, state)
        callback.on_training_cleanup()
        assert model.weight.item() == 3.0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available() or torch.cuda.is_available(), reason="CPU Gloo test")
def test_early_stopping_keeps_ranks_in_sync(tmp_path: Path) -> None:
    spawn(_check_ranks, args=((tmp_path / "init").as_uri(),), nprocs=2)


def _check_reporting_ranks(rank: int, url: str) -> None:
    reports: list[Metrics] = []

    class Abort(WorkflowCallback):
        def on_report(self, report: WorkflowReport[object]) -> None:
            if isinstance(report.value, Metrics):
                reports.append(report.value)
                raise WorkflowExecutionAborted("stop training")

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    distributor = DistributedDataParallelDistributor(backend="gloo", rank=rank, world_size=2)
    trainer, _ = setup_training(distributor)
    with MemoryWorkflowOrganizer(callbacks=Abort()).session():
        with pytest.raises(WorkflowExecutionAborted) as error:
            trainer.train(Scalar(), [1.0, 2.0])
    assert not dist.is_initialized()
    if rank == 0:
        assert str(error.value) == "stop training"
        assert [(m.step, dict(m)) for m in reports] == [(1, {"learning_rate": 0.1})]
    else:
        assert reports == []


@pytest.mark.skipif(not dist.is_gloo_available() or torch.cuda.is_available(), reason="CPU Gloo test")
def test_reporting_interrupts_all_ranks(tmp_path: Path) -> None:
    spawn(_check_reporting_ranks, args=((tmp_path / "report").as_uri(),), nprocs=2)


def _check_worker_log_failure(rank: int, url: str) -> None:
    class FailOnWorker(TorchTrainingCallback):
        def on_log(self, *args: Any, **kwargs: Any) -> None:
            if rank == 1:
                raise ValueError("worker log failed")

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    distributor = DistributedDataParallelDistributor(backend="gloo", rank=rank, world_size=2)
    trainer, _ = setup_training(distributor, FailOnWorker())
    expected, message = (
        (ValueError, "worker log failed") if rank == 1 else (RuntimeError, "Reporting failed on another rank")
    )
    with pytest.raises(expected, match=message):
        trainer.train(Scalar(), [1.0, 2.0])
    assert not dist.is_initialized()


@pytest.mark.skipif(not dist.is_gloo_available() or torch.cuda.is_available(), reason="CPU Gloo test")
def test_worker_log_failure_interrupts_all_ranks(tmp_path: Path) -> None:
    spawn(_check_worker_log_failure, args=((tmp_path / "worker").as_uri(),), nprocs=2)
