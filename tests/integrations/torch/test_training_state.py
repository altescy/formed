from pathlib import Path

import pytest
import torch

from formed.integrations.ml import BasicBatchSampler, DataLoader
from formed.integrations.torch import (
    BaseDistributor,
    BaseTorchModel,
    DefaultTorchTrainingEngine,
    SingleDeviceDistributor,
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
