"""Example of using EarlyStoppingCallback with DDP.

This example demonstrates how early stopping works with distributed training,
including partitioning the data and reducing loss across processes.

To run this example:
    # Single process (for testing)
    python examples/torch/early_stopping.py

    # Multiple processes with DDP
    torchrun --nproc_per_node=2 examples/torch/early_stopping.py --backend=gloo
"""

import argparse
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data.distributed import DistributedSampler
from typing_extensions import Self

from formed.integrations.torch import (
    BaseDistributor,
    BaseTorchModel,
    DefaultTorchTrainingEngine,
    DistributedDataParallelDistributor,
    EarlyStoppingCallback,
    EvaluationCallback,
    TorchTrainer,
)
from formed.integrations.torch.types import IEvaluator


class SimpleModel(BaseTorchModel):
    """Simple regression model."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, inputs, params=None):
        preds = self.layers(inputs["features"]).squeeze(-1)
        loss: Optional[torch.Tensor] = None
        if inputs.get("labels") is not None:
            loss = nn.functional.mse_loss(preds, inputs["labels"])
        return {"predictions": preds, "loss": loss}


class SimpleEvaluator(IEvaluator):
    """Simple evaluator that tracks loss."""

    def __init__(self, distributor: BaseDistributor) -> None:
        self.distributor = distributor
        self.reset()

    def update(self, inputs, output):
        if output.get("loss") is not None:
            count = len(inputs["labels"])
            self._total += count * output["loss"].item()
            self._count += count

    def compute(self):
        totals = torch.tensor([self._total, self._count], device=self.distributor.device)
        total, count = self.distributor.reduce(totals, op="sum").tolist()
        return {"loss": total / max(1, count)}

    def reset(self):
        self._total = 0.0
        self._count = 0

    def clone(self) -> Self:
        return type(self)(self.distributor)


def create_dataset(num_samples: int, input_dim: int, seed: int = 42):
    """Create synthetic regression dataset."""
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(input_dim,))
    bias = rng.normal()

    X = rng.normal(size=(num_samples, input_dim))
    y = X @ weights + bias + rng.normal(scale=0.1, size=(num_samples,))

    return [{"features": X[i].astype(np.float32), "labels": float(y[i])} for i in range(num_samples)]


def collate_fn(batch):
    """Collate function to batch samples."""
    features = torch.tensor(np.stack([item["features"] for item in batch]))
    labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float32)
    return {"features": features, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description="Early stopping example")
    parser.add_argument("--backend", type=str, default="gloo", help="Backend: nccl or gloo")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    args = parser.parse_args()

    # Initialize distributor (will be single device if not using torchrun)
    import os

    if "RANK" in os.environ:
        distributor = DistributedDataParallelDistributor(backend=args.backend, init_method="env://")
        if distributor.is_main_process:
            print(f"Running with DDP: {distributor.world_size} processes")
    else:
        from formed.integrations.torch import SingleDeviceDistributor

        distributor = SingleDeviceDistributor()
        print("Running on single device")

    # Create datasets
    train_dataset = create_dataset(num_samples=200, input_dim=10)
    val_dataset = create_dataset(num_samples=50, input_dim=10, seed=100)

    # Create model
    model = SimpleModel(input_dim=10, hidden_dim=32)

    # All ranks use the same epoch number but sample different indices.
    # The example sizes divide evenly across the two ranks shown above.
    epoch = 0

    def train_loader(data):
        nonlocal epoch
        loader = distributor.prepare_data_loader(data, args.batch_size, shuffle=True, collate_fn=collate_fn)
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(epoch)
        epoch += 1
        return loader

    def val_loader(data):
        return distributor.prepare_data_loader(data, args.batch_size, collate_fn=collate_fn)

    # Create trainer with early stopping
    trainer = TorchTrainer(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        engine=DefaultTorchTrainingEngine(
            optimizer=torch.optim.Adam(model.parameters(), lr=5e-1),
        ),
        distributor=distributor,
        max_epochs=100,  # Large number, will stop early
        eval_strategy="epoch",
        logging_strategy="epoch",
        callbacks=[
            EvaluationCallback(SimpleEvaluator(distributor)),
            EarlyStoppingCallback(patience=args.patience, metric="-val/loss"),
        ],
    )

    if distributor.is_main_process:
        print(f"\nTraining with early stopping (patience={args.patience})...")

    state = trainer.train(model, train_dataset, val_dataset)

    if distributor.is_main_process:
        print(f"\nTraining stopped at step {state.step}")
        print("Early stopping successfully triggered and best model was loaded!")


if __name__ == "__main__":
    import logging

    from rich.logging import RichHandler

    from formed.common.rich import STDERR_CONSOLE

    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            RichHandler(console=STDERR_CONSOLE, rich_tracebacks=True),
        ],
    )
    main()
