import json
from pathlib import Path
from typing import Self

import pytest

from formed import workflow as w
from formed.integrations.ml import BasicBatchSampler, DataLoader


class Evaluator:
    """A predictable metric that detects training and validation data mixing."""

    def __init__(self) -> None:
        self.total = 0.0

    def update(self, inputs, output, /) -> None:
        self.total += float(inputs.sum().item())

    def reset(self) -> None:
        self.total = 0.0

    def compute(self) -> dict[str, float]:
        return {"total": self.total}

    def clone(self) -> Self:
        return type(self)()


def train_torch(gradient_norm: bool, val_prefix: str = "dev/") -> None:
    import torch

    from formed.integrations.torch import (
        BaseTorchModel,
        DefaultTorchTrainingEngine,
        EvaluationCallback,
        GradientNormCallback,
        SingleDeviceDistributor,
        TorchTrainer,
        TorchTrainingCallback,
    )

    class Model(BaseTorchModel):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, inputs, params=None):
            return {"loss": (self.weight - inputs).square().mean()}

    loader = DataLoader(BasicBatchSampler(batch_size=1), torch.tensor)
    callbacks: list[TorchTrainingCallback] = [EvaluationCallback(Evaluator())]
    if gradient_norm:
        callbacks.append(GradientNormCallback())
    trainer = TorchTrainer(
        train_dataloader=loader,
        val_dataloader=loader,
        engine=DefaultTorchTrainingEngine(optimizer=lambda params: torch.optim.SGD(params, lr=0.1)),
        distributor=SingleDeviceDistributor("cpu"),
        callbacks=callbacks,
        train_prefix="fit/",
        val_prefix=val_prefix,
        max_epochs=2,
    )
    trainer.train(Model(), [1.0], [3.0])


def train_flax() -> None:
    import jax.numpy as jnp
    from flax import nnx

    from formed.integrations.flax import BaseFlaxModel, EvaluationCallback, FlaxTrainer, use_rngs

    class Model(BaseFlaxModel):
        def __init__(self):
            self.weight = nnx.Param(jnp.array(0.0))

        def __call__(self, inputs, params=None):
            return {"loss": jnp.square(self.weight[...] - inputs).mean()}

    loader = DataLoader(BasicBatchSampler(batch_size=1), jnp.array)
    trainer = FlaxTrainer(
        train_dataloader=loader,
        val_dataloader=loader,
        callbacks=[EvaluationCallback(Evaluator())],
        train_prefix="fit/",
        val_prefix="dev/",
        max_epochs=2,
    )
    with use_rngs(42):
        trainer.train(Model(), [1.0], [3.0])


@w.step("report_test::train", cacheable=False)
def train(backend: str, gradient_norm: bool = False) -> w.Metrics:
    if backend == "torch":
        train_torch(gradient_norm)
    else:
        train_flax()
    return w.Metrics({"final": 5.0})


class Recorder(w.WorkflowCallback):
    def __init__(self) -> None:
        self.metrics: list[w.Metrics] = []

    def on_report(self, report: w.WorkflowReport[object]) -> None:
        assert report.step is not None and report.step.info.name == "model"
        assert isinstance(report.value, w.Metrics)
        self.metrics.append(report.value)


@pytest.mark.parametrize("backend", ["torch", "flax"])
def test_trainer_reports(backend: str) -> None:
    pytest.importorskip(backend)
    graph = w.WorkflowGraph.from_json({"steps": {"model": {"type": "report_test::train", "backend": backend}}})
    recorder = Recorder()
    w.DefaultWorkflowExecutor()(graph, callback=recorder)
    training = {"fit/total": 1.0}
    if backend == "torch":
        training["learning_rate"] = 0.1
    assert [(m.step, dict(m)) for m in recorder.metrics] == [
        (1, training),
        (1, {"dev/total": 3.0}),
        (1, {"epoch": 1}),
        (2, training),
        (2, {"dev/total": 3.0}),
        (2, {"epoch": 2}),
    ]


def test_gradient_norm_is_opt_in_and_training_only(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from formed.integrations.torch import TrainState

    calls = []
    measure = TrainState.get_gradient_norm

    def track(state):
        calls.append(state.step)
        return measure(state)

    monkeypatch.setattr(TrainState, "get_gradient_norm", track)
    train_torch(True)  # Outside a workflow reporting is a no-op.
    recorder = Recorder()
    for enabled in (False, True):
        step = {"type": "report_test::train", "backend": "torch", "gradient_norm": enabled}
        graph = w.WorkflowGraph.from_json({"steps": {"model": step}})
        w.DefaultWorkflowExecutor()(graph, callback=recorder)
        assert calls == ([1, 2] if enabled else [])
    norms = [(m.step, m["gradient_norm"]) for m in recorder.metrics if "gradient_norm" in m]
    assert norms == [(1, 2.0), (2, pytest.approx(1.6))]


@pytest.mark.parametrize("backend", ["torch", "flax"])
def test_mlflow_records_pruned_training_step(backend: str, tmp_path: Path) -> None:
    pytest.importorskip(backend)
    optuna = pytest.importorskip("optuna")
    mlflow = pytest.importorskip("mlflow")
    from formed.integrations.mlflow import MlflowWorkflowOrganizer
    from formed.integrations.optuna import Objective, OptimizationInfo, Pruning, optimize_workflow

    path = tmp_path / "workflow.jsonnet"
    path.write_text(json.dumps({"steps": {"model": {"type": "report_test::train", "backend": backend}}}))
    config = OptimizationInfo(
        workflow=path,
        search_space={},
        objective=Objective("model", "final", "minimize"),
        pruning=Pruning("model", "dev/total", {"type": "threshold", "upper": 2.0}),
    )
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tmp_path.as_uri())
    try:
        organizer = MlflowWorkflowOrganizer("pruning")
        study = optimize_workflow(organizer, w.DefaultWorkflowExecutor(), config, n_trials=1)
        (trial,) = study.trials
        assert trial.state == optuna.trial.TrialState.PRUNED
        assert trial.intermediate_values == {1: 3.0}
        execution = organizer.get(trial.user_attrs["formed.execution_id"])
        assert execution and execution.state.status == w.WorkflowExecutionStatus.CANCELED

        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("pruning")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        (step_run,) = [r for r in runs if "dev/total" in r.data.metrics]
        history = client.get_metric_history(step_run.info.run_id, "dev/total")
        assert [(m.step, m.value) for m in history] == [(1, 3.0)]
        assert "epoch" not in step_run.data.metrics
    finally:
        mlflow.set_tracking_uri(previous)


def test_gradient_norm_with_identical_prefixes():
    pytest.importorskip("torch")

    @w.step("report_test::same_prefix", cacheable=False)
    def train_with_same_prefix() -> None:
        train_torch(True, val_prefix="fit/")

    recorder = Recorder()
    graph = w.WorkflowGraph.from_json({"steps": {"model": {"type": "report_test::same_prefix"}}})
    w.DefaultWorkflowExecutor()(graph, callback=recorder)
    assert [m.step for m in recorder.metrics if "gradient_norm" in m] == [1, 2]
