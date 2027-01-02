import dataclasses
from pathlib import Path
from typing import Generic, Optional, assert_type, cast

import jax
import numpy
import optax
import pytest
from flax import nnx, struct
from typing_extensions import Self

from formed.integrations.flax import (
    BaseFlaxModel,
    DataParallelDistributor,
    DefaultFlaxTrainingEngine,
    EarlyStoppingCallback,
    EvaluationCallback,
    FlaxTrainer,
    FlaxTrainingCallback,
    SingleDeviceDistributor,
    StopEarly,
    TrainState,
    determine_ndim,
    ensure_jax_array,
    require_rngs,
    use_rngs,
)
from formed.integrations.flax.modules import (
    AnalyzedTextEmbedder,
    BagOfEmbeddingsSequenceVectorizer,
    BaseSequenceVectorizer,
    TokenEmbedder,
)
from formed.integrations.flax.workflow import evaluate_flax_model
from formed.integrations.ml import (
    BasicBatchSampler,
    DataLoader,
    DataModule,
    Extra,
    LabelIndexer,
    MetadataTransform,
    ScalarTransform,
    TensorTransform,
    Tokenizer,
    TokenSequenceIndexer,
)
from formed.integrations.ml.metrics import Average, MeanSquaredError, MulticlassAccuracy
from formed.integrations.ml.types import AsBatch, AsInstance, AsModelInput, DataModuleModeT  # noqa: F401
from formed.workflow import Metrics


@dataclasses.dataclass
class RegressionExample:
    features: numpy.ndarray
    target: float


class RegressionDataModule(
    DataModule[
        DataModuleModeT,
        RegressionExample,
        "RegressionDataModule[AsInstance]",
        "RegressionDataModule[AsBatch]",
    ],
    Generic[DataModuleModeT],
):
    features: TensorTransform
    target: Extra[ScalarTransform] = Extra.default()


@struct.dataclass
class RegressorOutput:
    predictions: jax.Array
    loss: Optional[jax.Array] = None


class RegressionEvaluator:
    def __init__(self) -> None:
        self._loss = Average("loss")
        self._mse = MeanSquaredError()

    def update(self, inputs: RegressionDataModule[AsBatch], output: RegressorOutput) -> None:
        if output.loss is not None:
            self._loss.update([output.loss.item()])
        if inputs.target is not None:
            self._mse.update(
                self._mse.Input(
                    predictions=output.predictions.tolist(),
                    targets=inputs.target.tolist(),
                )
            )

    def compute(self) -> dict[str, float]:
        return {
            **self._loss.compute(),
            **self._mse.compute(),
        }

    def reset(self) -> None:
        self._loss.reset()
        self._mse.reset()

    def clone(self) -> Self:
        evaluator = self.__class__()
        evaluator._loss = self._loss.clone()
        evaluator._mse = self._mse.clone()
        return evaluator


@pytest.fixture
def regression_dataset() -> list[RegressionExample]:
    num_samples = 100
    feature_dim = 10

    rng = numpy.random.default_rng(42)
    weights = rng.normal(size=(feature_dim,))
    bias = rng.normal()

    X = rng.normal(size=(num_samples, feature_dim))
    y = X @ weights + bias + rng.normal(scale=0.1, size=(num_samples,))

    return [RegressionExample(features=X[i], target=y[i]) for i in range(num_samples)]


def test_jit_preserves_model_datamodule_metadata_transform() -> None:
    class WithMetadata(DataModule):
        id: Extra[MetadataTransform] = Extra.default()
        value: ScalarTransform

    class Model(nnx.Module):
        def __init__(self) -> None:
            self.datamodule = WithMetadata(id=MetadataTransform(accessor="key"), value=ScalarTransform())

    @nnx.jit
    def predict(model, batch):
        assert batch.id is not None
        return batch.value + len(batch)

    model = Model()
    for i in range(2):
        batch = model.datamodule.batch([{"key": str(i), "value": i}])
        assert batch.id == [str(i)]
        numpy.testing.assert_array_equal(predict(model, batch), [i + 1])
        assert isinstance(model.datamodule.id, MetadataTransform)


def test_jit_preserves_fitted_converters_on_the_model() -> None:
    class Dataset(DataModule[DataModuleModeT, dict[str, str], "Dataset[AsInstance]", "Dataset[AsBatch]"]):
        label: LabelIndexer

    class Model(nnx.Module):
        def __init__(self, labels: list[str]) -> None:
            self.dm = Dataset(label=LabelIndexer())
            with self.dm.train():
                for label in labels:
                    self.dm.instance({"label": label})

    @nnx.jit
    def step(model, x):
        return x + 1

    # Equal label vocabularies can have different fitted statistics.
    for labels in (["a", "b", "a"], ["a", "b", "b"]):
        model = Model(labels)
        counts = model.dm.label.occurrences.copy()
        distribution = model.dm.label.distribution.copy()
        for i in range(2):
            assert step(model, i) == i + 1
            assert model.dm.label.occurrences == counts
            numpy.testing.assert_array_equal(model.dm.label.distribution, distribution)


def test_gather_combines_predictions_and_averages_scalar_loss() -> None:
    distributor = DataParallelDistributor(num_devices=2)
    output = RegressorOutput(jax.numpy.arange(12).reshape(2, 3, 2), jax.numpy.array([1.0, 3.0]))
    combined = distributor.gather(output)
    assert_type(combined, RegressorOutput)
    numpy.testing.assert_array_equal(combined.predictions, numpy.arange(12).reshape(6, 2))
    assert combined.loss == 2.0


@pytest.mark.skipif(jax.local_device_count() < 2, reason="Requires two local JAX devices")
def test_parallel_trainer_preserves_example_order_and_batch_metadata() -> None:
    class Model(BaseFlaxModel[RegressionDataModule[AsBatch], RegressorOutput]):
        def __init__(self) -> None:
            self.weight = nnx.Param(jax.numpy.ones(()))

        def __call__(self, inputs: RegressionDataModule[AsBatch], params: None = None) -> RegressorOutput:
            assert len(inputs) == 4
            assert inputs.features.shape[0] == 2
            predictions = jax.numpy.asarray(inputs.features[:, 0]) * self.weight[...]
            return RegressorOutput(predictions, predictions.mean())

    class Evaluator(RegressionEvaluator):
        def update(self, inputs: RegressionDataModule[AsBatch], output: RegressorOutput) -> None:
            assert len(inputs) == 4
            numpy.testing.assert_array_equal(output.predictions, inputs.features[:, 0])
            assert output.loss == 1.5
            seen.extend(output.predictions.tolist())

        def clone(self) -> Self:
            return self

    seen: list[float] = []
    dm = RegressionDataModule(features=TensorTransform(), target=ScalarTransform())
    loader = DataLoader(sampler=BasicBatchSampler(batch_size=4), collator=dm.batch)
    trainer = FlaxTrainer(
        train_dataloader=loader,
        distributor=DataParallelDistributor(num_devices=2),
        callbacks=[EvaluationCallback(Evaluator())],
        max_epochs=1,
    )
    rows = [RegressionExample(numpy.array([i], dtype=numpy.float32), float(i)) for i in range(4)]
    with use_rngs(42):
        trainer.train(Model(), rows)
    assert seen == [0, 1, 2, 3]


@pytest.mark.skipif(jax.local_device_count() < 2, reason="Requires two local JAX devices")
def test_parallel_nested_metadata_preserves_collated_size() -> None:
    class Info(DataModule):
        id: MetadataTransform

    class Dataset(DataModule):
        value: ScalarTransform
        info: Info

    dm = Dataset(value=ScalarTransform(), info=Info(id=MetadataTransform()))
    inputs = dm.model_inputs(dm.batch([{"value": i, "info": {"id": str(i)}} for i in range(6)]))
    distributor = DataParallelDistributor(num_devices=2)
    sizes = distributor.map(lambda x: (len(x), len(x.info), x.value.shape[0]))(distributor.shard(inputs))
    numpy.testing.assert_array_equal(sizes, [[6, 6], [6, 6], [3, 3]])
    assert len(inputs.info) == 6


@pytest.mark.parametrize("jit", [False, True])
def test_model_inputs_exclude_ids_before_jit(jit: bool) -> None:
    class Batch(DataModule[DataModuleModeT, dict, "Batch[AsInstance]", "Batch[AsBatch]", "Batch[AsModelInput]"]):
        id: MetadataTransform[dict, str]
        value: ScalarTransform

    class Model(BaseFlaxModel[Batch[AsModelInput], RegressorOutput]):
        def __init__(self, dm: Batch) -> None:
            self.dm = dm
            self.weight = nnx.Param(jax.numpy.array(1.0, dtype=jax.numpy.float32))

        def __call__(self, inputs: Batch[AsModelInput], params: None = None) -> RegressorOutput:
            calls.append(1)
            assert inputs.id is None
            predictions = self.weight[...] * inputs.value
            return RegressorOutput(predictions, jax.numpy.square(predictions).mean())

    class Engine(DefaultFlaxTrainingEngine):
        def train_step(self, inputs, state, trainer):
            traces.append("train")
            return super().train_step(inputs, state, trainer)

        def eval_step(self, inputs, state, trainer):
            traces.append("eval")
            return super().eval_step(inputs, state, trainer)

    class Evaluator:
        def update(self, inputs: Batch[AsBatch], output: RegressorOutput) -> None:
            seen_ids.extend(inputs.id)

        def compute(self) -> dict[str, float]:
            return {}

        def reset(self) -> None:
            pass

        def clone(self) -> Self:
            return self

    calls: list[int] = []
    traces: list[str] = []
    seen_ids: list[str] = []
    rows = [{"id": str(i), "value": float(i)} for i in range(8)]
    dm = Batch(id=MetadataTransform(), value=ScalarTransform())
    loader = DataLoader(sampler=BasicBatchSampler(batch_size=2), collator=dm.batch)
    trainer = FlaxTrainer(
        train_dataloader=loader,
        val_dataloader=loader,
        engine=Engine(),
        batch_to_inputs=dm.model_inputs,
        callbacks=[EvaluationCallback(Evaluator())],
        max_epochs=1,
    )
    with use_rngs(42):
        model = Model(dm)
        trainer.train(model, rows[:4], rows[4:])
        assert traces == ["train", "eval"]
        assert seen_ids == [str(i) for i in range(8)]
        seen_ids.clear()
        assert model.dm.batch(rows).id == [str(i) for i in range(8)]
        calls.clear()
        evaluate_flax_model(model, Evaluator(), rows, loader, random_seed=42, batch_to_inputs=dm.model_inputs, jit=jit)
        assert len(calls) == (1 if jit else 4)
        assert seen_ids == [str(i) for i in range(8)]


@pytest.mark.parametrize("parallel", [False, True])
def test_optimized_steps_preserve_training_state(parallel: bool) -> None:
    if parallel and jax.local_device_count() < 2:
        pytest.skip("Requires two local JAX devices")

    class Model(BaseFlaxModel[jax.Array, RegressorOutput]):
        def __init__(self, rngs: nnx.Rngs):
            self.norm = nnx.BatchNorm(2, rngs=rngs)
            self.dropout = nnx.Dropout(0.2, rngs=rngs)
            self.dense = nnx.Linear(2, 1, rngs=rngs)

        def __call__(self, inputs, params=None):
            y = self.dense(self.dropout(self.norm(inputs)))
            return RegressorOutput(y, jax.numpy.square(y).mean())

    class Parallel(DataParallelDistributor):
        replications = 0

        def replicate(self, inputs):
            if isinstance(inputs, TrainState):
                self.replications += 1
            return super().replicate(inputs)

    class Record(FlaxTrainingCallback):
        def on_batch_end(self, trainer: object, model: object, state, epoch, output):
            steps.append(int(state.step))
            assert output.predictions.shape == (4, 1)

        def on_log(self, trainer: object, model: object, state, metrics, prefix=""):
            logs.append(int(state.step))

    def run(optimized: bool):
        steps.clear()
        logs.clear()
        rngs = nnx.Rngs(42)
        model = Model(rngs)
        engine = DefaultFlaxTrainingEngine()
        distributor = (
            Parallel(num_devices=2, keep_replicated=optimized)
            if parallel
            else SingleDeviceDistributor(use_jax_jit=optimized)
        )
        trainer = FlaxTrainer(
            train_dataloader=lambda data: data,
            engine=engine,
            distributor=distributor,
            callbacks=[Record(), EvaluationCallback(RegressionEvaluatorForLoss())],
            max_epochs=2,
            logging_strategy="step",
            logging_interval=2,
        )
        state = engine.create_state(rngs, trainer, model).replace(step=3)
        rows = [jax.numpy.arange(8, dtype=float).reshape(4, 2) + i for i in range(2)]
        result = trainer.train(model, rows, rngs=rngs, state=state)
        assert steps == [4, 5, 6, 7]
        assert logs == [4, 6]
        if isinstance(distributor, Parallel):
            assert distributor.replications == (1 if optimized else 4)
        return result

    class RegressionEvaluatorForLoss(RegressionEvaluator):
        def update(self, inputs, output):
            assert output.loss is not None
            self._loss.update([float(output.loss)])

    steps: list[int] = []
    logs: list[int] = []
    for left, right in zip(jax.tree.leaves(run(False)), jax.tree.leaves(run(True)), strict=True):
        if jax.numpy.issubdtype(left.dtype, jax.dtypes.prng_key):
            left, right = jax.random.key_data(left), jax.random.key_data(right)
        numpy.testing.assert_allclose(left, right, atol=1e-6)


class TestTrainingWithRegressor:
    class FlaxRegressor(BaseFlaxModel[RegressionDataModule[AsBatch], RegressorOutput]):
        def __init__(self, feature_dim: int) -> None:
            rngs = require_rngs()
            self.dense = nnx.Linear(in_features=feature_dim, out_features=1, rngs=rngs)

        def __call__(self, inputs: RegressionDataModule[AsBatch], params: None = None) -> RegressorOutput:
            del params
            preds = self.dense(ensure_jax_array(inputs.features)).squeeze(-1)
            loss: Optional[jax.Array] = None
            if inputs.target is not None:
                loss = jax.numpy.mean((preds - inputs.target) ** 2)
            return RegressorOutput(predictions=preds, loss=loss)

    @staticmethod
    def test_evaluation_returns_metrics(regression_dataset: list[RegressionExample]) -> None:
        datamodule = RegressionDataModule(features=TensorTransform(), target=ScalarTransform())
        with datamodule.train():
            instances = [datamodule.instance(example) for example in regression_dataset[:4]]
        with use_rngs(42):
            model = TestTrainingWithRegressor.FlaxRegressor(feature_dim=10)

        result = evaluate_flax_model(
            model,
            RegressionEvaluator(),
            instances,
            lambda data: [cast(RegressionDataModule[AsBatch], datamodule.batch(data))],
            random_seed=42,
        )
        assert isinstance(result, Metrics)
        assert "loss" in result and "mean_squared_error" in result

    @staticmethod
    def test_training_with_regressor(regression_dataset) -> None:
        train_data = regression_dataset[:80]
        val_data = regression_dataset[80:]

        datamodule = RegressionDataModule(
            features=TensorTransform(),
            target=ScalarTransform(),
        )

        with datamodule.train():
            train_instances = [datamodule.instance(example) for example in train_data]
        val_instances = [datamodule.instance(example) for example in val_data]

        train_dataloader = DataLoader(
            sampler=BasicBatchSampler(batch_size=16, shuffle=True, drop_last=True),
            collator=datamodule.batch,
        )
        val_dataloader = DataLoader(
            sampler=BasicBatchSampler(batch_size=16, shuffle=False),
            collator=datamodule.batch,
        )

        with use_rngs(42):
            model = TestTrainingWithRegressor.FlaxRegressor(feature_dim=10)

            class TrackBestStep(EarlyStoppingCallback):
                def on_training_cleanup(self) -> None:
                    self.restored_step = self._best_step
                    super().on_training_cleanup()

            early_stop = TrackBestStep()
            trainer = FlaxTrainer(
                train_dataloader=train_dataloader,
                val_dataloader=val_dataloader,
                max_epochs=5,
                callbacks=[EvaluationCallback(RegressionEvaluator()), early_stop],
            )

            state = trainer.train(model, train_instances, val_instances)
            assert int(state.step) == early_stop.restored_step
            assert early_stop._best_step is early_stop._checkpointer is early_stop._directory is None

    @staticmethod
    @pytest.mark.parametrize("failure", ["start", "interrupt", "stop", "restore"])
    def test_callback_cleanup(regression_dataset, failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
        datamodule = RegressionDataModule(features=TensorTransform(), target=ScalarTransform())
        with datamodule.train():
            instances = [datamodule.instance(example) for example in regression_dataset[:4]]
        events: list[str] = []
        paths: list[Path] = []

        class Checkpoint(EarlyStoppingCallback):
            def on_training_cleanup(self) -> None:
                events.append("checkpoint")
                super().on_training_cleanup()

        checkpoint = Checkpoint()

        class Callback(FlaxTrainingCallback):
            def on_training_start(self, trainer: object, model: object, state) -> None:
                if failure == "start":
                    raise ValueError("start failed")

            def on_epoch_end(self, trainer: object, model: object, state, epoch) -> None:
                assert checkpoint._directory is not None and checkpoint._checkpointer is not None
                paths.append(Path(checkpoint._directory.name))
                if failure == "interrupt":
                    raise KeyboardInterrupt()
                if failure == "stop":
                    raise StopEarly()

                def fail_restore(*args, **kwargs):
                    raise ValueError("restore failed")

                monkeypatch.setattr(checkpoint._checkpointer, "restore", fail_restore)

            def on_training_end(self, trainer: object, model: object, state):
                events.append("end")
                return state

            def on_training_cleanup(self) -> None:
                events.append("cleanup")
                if failure == "interrupt":
                    raise OSError("cleanup failed")

        trainer = FlaxTrainer(
            train_dataloader=DataLoader(sampler=BasicBatchSampler(batch_size=2), collator=datamodule.batch),
            callbacks=[EvaluationCallback(RegressionEvaluator()), checkpoint, Callback()],
            max_epochs=1,
        )
        with use_rngs(42):
            model = TestTrainingWithRegressor.FlaxRegressor(feature_dim=10)
            if failure == "stop":
                trainer.train(model, instances)
                assert events == ["end", "cleanup", "checkpoint"]
            elif failure == "interrupt":
                with pytest.raises(KeyboardInterrupt):
                    trainer.train(model, instances)
                assert events == ["cleanup", "checkpoint"]
            else:
                with pytest.raises(ValueError, match=f"{failure} failed"):
                    trainer.train(model, instances)
                assert events == (["checkpoint"] if failure == "start" else ["cleanup", "checkpoint"])
        assert checkpoint._best_step is checkpoint._checkpointer is checkpoint._directory is None
        if failure != "start":
            assert not paths[0].exists()


@dataclasses.dataclass
class TextClassificationExample:
    text: str
    label: str


class TextClassificationDataModule(
    DataModule[
        DataModuleModeT,
        TextClassificationExample,
        "TextClassificationDataModule[AsInstance]",
        "TextClassificationDataModule[AsBatch]",
    ],
    Generic[DataModuleModeT],
):
    text: Tokenizer
    label: Extra[LabelIndexer] = Extra.default()


@struct.dataclass
class ClassifierOutput:
    probs: jax.Array
    label: jax.Array
    loss: Optional[jax.Array] = None


class ClassificationEvaluator:
    def __init__(self) -> None:
        self._loss = Average("loss")
        self._accuracy = MulticlassAccuracy()

    def update(self, inputs: TextClassificationDataModule[AsBatch], output: ClassifierOutput) -> None:
        if output.loss is not None:
            self._loss.update([output.loss.item()])
        if inputs.label is not None:
            self._accuracy.update(
                self._accuracy.Input(
                    predictions=output.label.tolist(),
                    targets=inputs.label.tolist(),
                )
            )

    def compute(self) -> dict[str, float]:
        return {
            **self._loss.compute(),
            **self._accuracy.compute(),
        }

    def reset(self) -> None:
        self._loss.reset()
        self._accuracy.reset()

    def clone(self) -> Self:
        evaluator = self.__class__()
        evaluator._loss = self._loss.clone()
        evaluator._accuracy = self._accuracy.clone()
        return evaluator


@pytest.fixture
def text_classification_dataset() -> list[TextClassificationExample]:
    num_samples = 100
    rng = numpy.random.default_rng(42)
    common_words = ["the", "a", "an", "in", "on", "and", "is", "are", "was", "were"]
    sports_words = ["game", "team", "score", "player", "win", "lose", "match", "tournament", "coach", "league"]
    politics_words = [
        "election",
        "government",
        "policy",
        "vote",
        "senate",
        "law",
        "president",
        "campaign",
        "debate",
        "congress",
    ]
    science_words = [
        "research",
        "experiment",
        "data",
        "theory",
        "study",
        "scientist",
        "discovery",
        "analysis",
        "result",
        "method",
    ]

    labels = ["sports", "politics", "science"]
    dataset: list[TextClassificationExample] = []

    for _ in range(num_samples):
        label = rng.choice(labels)
        num_tokens = rng.integers(5, 15)
        tokens = rng.choice(common_words, size=num_tokens // 2).tolist()
        if label == "sports":
            tokens += rng.choice(sports_words, size=num_tokens // 2).tolist()
        elif label == "politics":
            tokens += rng.choice(politics_words, size=num_tokens // 2).tolist()
        else:
            tokens += rng.choice(science_words, size=num_tokens // 2).tolist()
        rng.shuffle(tokens)
        text = " ".join(tokens)
        dataset.append(TextClassificationExample(text=text, label=label))

    return dataset


class TestTrainingWithTextClassifier:
    class TextClassifier(BaseFlaxModel[TextClassificationDataModule[AsBatch], ClassifierOutput]):
        def __init__(
            self,
            num_classes: int,
            embedder: AnalyzedTextEmbedder,
            vectorizer: BaseSequenceVectorizer,
        ) -> None:
            rngs = require_rngs()
            self._num_classes = num_classes
            self._embedder = embedder
            self._vectorizer = vectorizer

            feature_dim = determine_ndim(
                self._embedder.get_output_dim(),
                self._vectorizer.get_output_dim(),
            )

            self._classifier = nnx.Linear(feature_dim, num_classes, rngs=rngs)

        def __call__(
            self,
            inputs: TextClassificationDataModule[AsBatch],
            params: None = None,
        ) -> ClassifierOutput:
            embeddings, mask = self._embedder(inputs.text)
            vectorized = self._vectorizer(embeddings, mask=mask)

            logits = self._classifier(vectorized)
            probs = jax.nn.softmax(logits, axis=-1)
            label = probs.argmax(axis=-1)

            loss: Optional[jax.Array] = None
            if inputs.label is not None:
                one_hot_labels = jax.nn.one_hot(inputs.label, self._num_classes)
                loss = optax.softmax_cross_entropy(logits, one_hot_labels).mean()

            return ClassifierOutput(probs=probs, label=label, loss=loss)

    def test_training_with_text_classifier(self, text_classification_dataset) -> None:
        train_data = text_classification_dataset[:80]
        val_data = text_classification_dataset[80:]

        datamodule = TextClassificationDataModule(
            text=Tokenizer(surfaces=TokenSequenceIndexer()),
            label=LabelIndexer(),
        )

        with datamodule.train():
            train_instances = [datamodule.instance(example) for example in train_data]
        val_instances = [datamodule.instance(example) for example in val_data]

        train_dataloader = DataLoader(
            sampler=BasicBatchSampler(batch_size=16, shuffle=True, drop_last=True),
            collator=datamodule.batch,
        )
        val_dataloader = DataLoader(
            sampler=BasicBatchSampler(batch_size=16, shuffle=False),
            collator=datamodule.batch,
        )

        with use_rngs(42):
            assert datamodule.label is not None
            model = self.TextClassifier(
                num_classes=datamodule.label.num_labels,
                embedder=AnalyzedTextEmbedder(
                    surface=TokenEmbedder(
                        vocab_size=datamodule.text.surfaces.vocab_size,
                        embedding_dim=64,
                    )
                ),
                vectorizer=BagOfEmbeddingsSequenceVectorizer(),
            )

            trainer = FlaxTrainer(
                train_dataloader=train_dataloader,
                val_dataloader=val_dataloader,
                max_epochs=5,
                callbacks=[EvaluationCallback(ClassificationEvaluator())],
            )

        trainer.train(model, train_instances, val_instances)
