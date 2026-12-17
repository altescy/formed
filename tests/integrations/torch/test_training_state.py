from datetime import timedelta
from pathlib import Path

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
)


class Scalar(BaseTorchModel[torch.Tensor, dict[str, torch.Tensor], None]):
    def __init__(self, value: float = 0.0) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))

    def forward(self, inputs: torch.Tensor, params: None = None) -> dict[str, torch.Tensor]:
        return {"loss": (self.weight - inputs).square().mean()}


def setup_training(distributor: BaseDistributor):
    engine = DefaultTorchTrainingEngine(
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        gradient_accumulation_steps=2,
    )
    trainer = TorchTrainer(
        train_dataloader=DataLoader(BasicBatchSampler(batch_size=1), torch.tensor),
        engine=engine,
        max_epochs=1,
        distributor=distributor,
    )
    return trainer, engine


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
    assert first.weight.item() == 7.0
    second = Scalar(2.0)
    state = engine.create_state(trainer, second)
    callback.on_training_start(trainer, second, state)
    callback.on_eval_end(trainer, second, state, {"loss": 0.0}, "train/")
    callback.on_training_end(trainer, second, state)
    assert second.weight.item() == 2.0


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
        assert model.weight.item() == 3.0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available() or torch.cuda.is_available(), reason="CPU Gloo test")
def test_early_stopping_keeps_ranks_in_sync(tmp_path: Path) -> None:
    spawn(_check_ranks, args=((tmp_path / "init").as_uri(),), nprocs=2)
