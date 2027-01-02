# Text Classification Example

This example demonstrates text classification using both PyTorch and Flax with formed's workflow system and MLflow integration.

## Task Description

The example includes two classification tasks:

1. **Sort Detection (Toy Task)**: Binary classification to detect whether a sequence of characters is sorted or not. Used for quick testing and development.
2. **Emotion Classification**: Multi-class classification on the DAIR-AI emotion dataset (6 emotions: sadness, joy, love, anger, fear, surprise).

**Key Features:**

- Support for both PyTorch and Flax backends
- Pre-trained transformer fine-tuning (BERT-based)
- Custom LSTM-based text classifier for toy tasks
- MLflow experiment tracking and artifact logging
- Workflow-based training with automatic content-based caching
- Early stopping and comprehensive evaluation metrics
- Balanced loss weighting by label distribution

To tune the toy classifiers, follow the [Optuna example](#hyperparameter-tuning-with-optuna).
It runs real Torch and Flax training, resumes each search in a separate
process and checks the trial history against MLflow child runs.

## Quick Start

### Prerequisites

From the repository root, install the dependencies for this example.
All commands load the same [formed.yml](formed.yml), which imports both
model backends, Transformers, MLflow and Optuna, including for ordinary training.

```bash
uv sync --extra flax --extra torch --extra transformers --extra mlflow --extra optuna
```

### Run Toy Example (PyTorch)

```bash
cd examples/text_classification
uv run --no-sync python -m formed workflow run configs/toy_torch.jsonnet --execution-id toy-torch-exp
```

### Run Toy Example (Flax)

```bash
cd examples/text_classification
uv run --no-sync python -m formed workflow run configs/toy_flax.jsonnet --execution-id toy-flax-exp
```

### Run Emotion Classification with Pre-trained Model

```bash
cd examples/text_classification
uv run --no-sync python -m formed workflow run configs/finetuning_torch.jsonnet --execution-id emotion-bert
```

### View MLflow Results

The example uses MLflow for experiment tracking. After running, you can view results:

```bash
cd examples/text_classification
uv run --no-sync mlflow ui
```

Then open http://localhost:5000 in your browser.

## Configuration Files

### `configs/toy_torch.jsonnet`

Simple LSTM-based classifier for sort detection task:

- Custom embeddings (32-dim)
- Single-layer LSTM encoder (32 hidden units)
- Trained on 1000 synthetic examples
- Validates/tests on 50 examples each

### `configs/toy_flax.jsonnet`

Flax version of the toy example with similar architecture:

- Demonstrates Flax integration with formed
- Uses balanced loss weighting
- Early stopping on validation accuracy

### `configs/finetuning_torch.jsonnet`

Fine-tuning BERT-base-uncased on emotion classification:

- Loads DAIR-AI emotion dataset via Hugging Face datasets
- Uses pre-trained BERT transformer embeddings
- Batch size: 128 with size-ordered bucketing
- Learning rate: 3e-4 with cosine annealing and warmup
- Mixed precision training (bfloat16)
- Per-label metrics for detailed evaluation

## Hyperparameter tuning with Optuna

Tune the learning rate and dropout of either toy LSTM. Each trial trains
on 1,024 generated examples for up to five epochs. Optuna minimizes the
final loss on 256 validation examples. The search never loads the test split.

### Set up

Install the [prerequisites](#prerequisites), then run the following from
the repository root. The toy tasks need no dataset download or running
MLflow server.

```bash
cd examples/text_classification
export MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow.db"
```

Run the remaining commands from `examples/text_classification`. Keep the
same tracking URI, database and `mlruns/` directory when resuming.

Start with `search.jsonnet` to see what Optuna samples, scores and prunes.
Open the adjacent `workflow.jsonnet` to see how each trial trains and
evaluates the model. Each workflow reuses its toy model and data setup.
Both workflows use `datamodule.model_inputs` for training and evaluation.
Evaluators can access example IDs, while the Flax
training step can reuse its compiled code when only the IDs change.

For accelerator runs, try `buffer_size: 32` in the `ClassificationEvaluator`
configuration to transfer predictions and detached losses in groups. The
default is one batch. Calling `compute()` processes any remaining batches.

| Experiment | Search | Trial workflow | Toy definitions |
| --- | --- | --- | --- |
| Torch | [search.jsonnet](configs/optuna_torch/search.jsonnet) | [workflow.jsonnet](configs/optuna_torch/workflow.jsonnet) | [toy_torch.jsonnet](configs/toy_torch.jsonnet) |
| Flax | [search.jsonnet](configs/optuna_flax/search.jsonnet) | [workflow.jsonnet](configs/optuna_flax/workflow.jsonnet) | [toy_flax.jsonnet](configs/toy_flax.jsonnet) |

### Run four trials, then add eight more

Choose either backend or run both. The first command samples four random
combinations of learning rate and dropout. Note `best_trial.value` in the
JSON summary. The second command resumes the same session and runs eight
more trials. The TPE sampler uses the first four results to suggest promising
combinations and updates its suggestions as more trials finish.

Use a fresh session ID if you ran an earlier version of the example. Keep
the same ID for all three commands within each experiment.

#### Torch

```bash
uv run --no-sync python -m formed optuna optimize configs/optuna_torch/search.jsonnet --session-id torch-sort-tpe --n-trials 4
uv run --no-sync python -m formed optuna optimize configs/optuna_torch/search.jsonnet --session-id torch-sort-tpe --resume --n-trials 8
uv run --no-sync python -m textclf.check_optuna torch torch-sort-tpe
```

#### Flax

```bash
uv run --no-sync python -m formed optuna optimize configs/optuna_flax/search.jsonnet --session-id flax-sort-tpe --n-trials 4
uv run --no-sync python -m formed optuna optimize configs/optuna_flax/search.jsonnet --session-id flax-sort-tpe --resume --n-trials 8
uv run --no-sync python -m textclf.check_optuna flax flax-sort-tpe
```

### Verify the search

After resuming, `n_trials` should increase from 4 to 12. Compare
`best_trial.value` across the two summaries. A lower value means that a
later trial improved on the initial four. The first four execution IDs
stay the same. [`textclf.check_optuna`](textclf/check_optuna.py) checks
the saved trial history against MLflow execution IDs, then prints each
trial's intermediate `val/loss` values. It skips extra runs from interrupted
searches and reports how many were skipped.

With a batch size of 32, each epoch takes 32 training steps. A complete
trial reports at steps 32, 64, 96, 128 and 160. The median pruner waits
for five completed trials and at least three epochs of the current trial
(`n_warmup_steps: 96`). This gives slower starts time to catch up. A pruned
trial retains its last report and skips the final `validation` step.

To inspect the same runs in the MLflow UI, start the server from this
directory and open the URL it prints.

```bash
uv run --no-sync mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"
```

In the `Default` experiment, plot `objective` and `best_value` against
the MLflow step on the session run. Each completed trial contributes an
`objective` point. The `best_value` curve drops only when a trial beats
the previous minimum. A flat stretch is normal, especially if an early
trial performed well. Neither improvement nor pruning is guaranteed.
Repeat the resume command to try another eight combinations.

After the command finishes, check the session run's
`formed.workflow.cache.<fingerprint>` tag for the current slot. In the
Artifacts tab, open `cache/<fingerprint>/<slot>/` for this example's local
store. With a remote store, extract `cache/<fingerprint>/<slot>.zip`. Open
`summary.json` to see the CLI summary and copy `best_trial.execution_id`
to locate the best child run. Download `optuna.db` for the full trial
history. The separate `mlflow.db` tracks all runs in this experiment.

| Run | What to check |
| --- | --- |
| `torch-sort-tpe` or `flax-sort-tpe` | One parent across both invocations, search settings under `annotations.optuna.*`, `completed_trials`, `pruned_trials`, `best_trial` and `best_value` |
| Execution ID | One child per trial. Check `annotations.optuna.trial.number` against the checkpoint. A completed trial has `validation/loss`. A pruned execution is marked `KILLED`. |
| `model` | Sampled dropout and learning rate under Parameters, training curves and the intermediate `val/loss` used for pruning |
| `validation` | Final `loss` and `accuracy` for a completed trial |

Compare `annotations.optuna.params.learning_rate` and
`annotations.optuna.params.dropout` across Torch and Flax execution runs,
including pruned trials. The graph parameters show how Jsonnet passed the
learning rate to each optimizer as `steps.model.trainer.engine.optimizer.lr`
for Torch and `steps.model.trainer.engine.optimizer.learning_rate` for Flax.

### Change the search

Each experiment defines its own search space, sampler, objective and pruner.
For example, to cap the Torch learning rate at 0.01, set
`search_space.learning_rate.high` to `0.01` in
[optuna_torch/search.jsonnet](configs/optuna_torch/search.jsonnet).
The Flax experiment keeps its original range.

Each `workflow.jsonnet` reads the sampled values from `std.extVar('params')`.
The `model` step applies `params.dropout` to the classifier and
`params.learning_rate` to Adam. Optuna uses the intermediate `val/loss`
reports to decide whether to prune. For a completed trial, the objective
is the `loss` returned by the final `validation` step.

You can resume with a different Optuna version if it supports the saved
SQLite schema and search settings. If Optuna rejects the schema, the command
stops and preserves the checkpoint. The sampler and pruner are rebuilt
from the search definition and use the trial history in SQLite.

By default, each command saves the study once at the end. MLflow shows
metrics after every trial. For longer runs, add `--checkpoint-interval 4`
to save every four trials as well. Each save replaces the session's
checkpoint. If interrupted, resume picks up at the last save, so completed
MLflow runs since that save will be missing from the restored study.
After a rollback the MLflow plot continues from the previous point.
Use `trial_number` for the study index and `annotations.optuna.resume_count`
to distinguish child runs with a repeated trial number. Resume only needs
`optuna.db` and regenerates `summary.json` on the next save.

The sampler has no fixed seed, so independent searches can follow different
paths even with the same training data.

Use a new session ID after changing the search or model. Increment the
search definition's `version` when editing imported Jsonnet files or Python
code, since the workflow fingerprint covers only the entry file. A missing
checkpoint starts a fresh study. A cached training step reuses its model
without replaying intermediate metrics, so use a fresh MLflow experiment
if you want to repeat the full pruning demonstration from scratch.

## Workflow Structure

The training and evaluation workflows share the following structure.

1. **Dataset Steps**: Generate or load train/validation/test datasets
2. **Datamodule**: Configure data preprocessing and transformations
3. **Model Training**: Train model using `torch::train` or `flax::train`
4. **Evaluation**: Compute test metrics using `torch::evaluate` or `flax::evaluate`

All steps are automatically cached based on their fingerprints (source code + parameters).

## Model Architecture

### Toy Task (LSTM-based)

**PyTorch/Flax:**

- **Embedder**: Token embeddings (vocab size × 32)
- **Encoder**: LSTM (32 hidden units, unidirectional)
- **Vectorizer**: Bag-of-embeddings with last-token pooling
- **Classifier**: Linear layer to 2 classes
- **Dropout**: 0.1-0.2

### Fine-tuning Task (Transformer-based)

**PyTorch:**

- **Embedder**: BERT-base-uncased (12 layers, 768 hidden units)
- **Vectorizer**: First token ([CLS]) pooling
- **Classifier**: Linear layer to 6 classes
- **Dropout**: 0.15
- **Loss**: Cross-entropy with balanced class weights

## Data Module

[`TextClassificationDataModule`](textclf/datamodules.py) collates text,
optional IDs and optional labels into a complete batch. Both classifiers
accept `TextClassificationDataModule[mlt.AsModelInput]`. The workflows set
`batch_to_inputs: ref('datamodule.model_inputs')` to convert the batch before
calling the model.

```python
batch = datamodule.batch(instances)
inputs = datamodule.model_inputs(batch)
assert inputs.id is None
assert inputs.text.surfaces.ids is batch.text.surfaces.ids
```

**Features:**

- Automatic vocabulary building from training data
- Support for pre-trained tokenizers (BERT, etc.)
- Label distribution tracking for balanced loss
- Batch collation with proper padding

## Evaluation Metrics

### Classification Metrics

- **Accuracy**: Overall classification accuracy
- **F-beta Score**: Harmonic mean of precision and recall
- **Per-label Metrics**: Individual metrics for each class (fine-tuning only)

### Custom Evaluator

```python
ClassificationEvaluator(
    metrics=[accuracy, fbeta],       # Overall metrics
    label_metrics=[accuracy, fbeta],  # Per-class metrics
    datamodule=datamodule,            # For label reconstruction
)
```

## Customization

### Modify Dataset Size

Edit the configuration:

```jsonnet
train_dataset: {
  type: 'textclf::generate_sort_detection_dataset',
  num_examples: 5000,    // More training examples
  max_tokens: 20,        // Longer sequences
  random_seed: 42,
}
```

### Modify Model Architecture

For LSTM-based models:

```jsonnet
model: {
  type: 'torch::train',
  model: {
    type: 'textclf::torch_text_classifier',
    encoder: {
      type: 'lstm',
      input_dim: 32,
      hidden_dim: 64,     // Larger hidden size
      num_layers: 2,      // Deeper network
      bidirectional: true, // Use bidirectional LSTM
    },
    dropout: 0.3,         // More regularization
  },
}
```

For transformer-based models:

```jsonnet
local backbone = 'roberta-base';  // Use RoBERTa instead of BERT

model: {
  model: {
    embedder: {
      surface: {
        type: 'pretrained_transformer',
        model: backbone,
        layer_to_use: 'all',  // Use all layers
      },
    },
  },
}
```

### Modify Training Settings

```jsonnet
trainer: {
  engine: {
    optimizer: { type: 'torch.optim:AdamW', lr: 5e-5 },  // Different optimizer
    dtype: 'float32',  // Use full precision
  },
  callbacks: [
    { type: 'early_stopping', patience: 5, metric: '+val/accuracy' },
  ],
  max_epochs: 20,
  logging_interval: 10,
}
```

## Expected Results

### Toy Task (Sort Detection)

With default settings:

- Training accuracy: ~95-100%
- Validation accuracy: ~90-100%
- Test accuracy: ~90-100%
- Fast convergence (typically 3-5 epochs)

### Fine-tuning Task (Emotion Classification)

With BERT-base-uncased:

- Training accuracy: ~85-90%
- Validation accuracy: ~80-85%
- Test F-beta score: ~0.85-0.90
- Per-class F-beta varies by emotion (joy and sadness typically highest)

## Workflow Benefits

1. **Content-based Caching**: Results are cached by fingerprint. Re-running with identical configuration loads cached results instantly.
2. **Automatic Dependency Tracking**: Only modified steps and their dependents are re-executed.
3. **MLflow Integration**: All experiments, metrics, and artifacts are automatically logged.
4. **Reproducibility**: Git info, environment details, and random seeds are tracked.
5. **Easy Experimentation**: Change any step configuration and re-run to see the impact.

## Implementation Details

### Custom Steps

The example defines a custom workflow step for data generation:

```python
@workflow.step("textclf::generate_sort_detection_dataset")
def generate_sort_detection_dataset(
    vocab: Sequence[str] = "abcdefghijklmnopqrstuvwxyz",
    num_examples: int = 100,
    max_tokens: int = 10,
    random_seed: int = 42,
) -> list[ClassificationExample]:
    # Generate synthetic sort detection examples
    ...
```

### Model Registration

Models are registered using formed's component system:

```python
@ft.BaseTorchModel.register("textclf::torch_text_classifier")
class TextClassifier(ft.BaseTorchModel):
    def forward(self, inputs, params=None):
        # Model forward pass
        ...
```

### Integration with MLflow

The workflow organizer is configured to use MLflow:

```yaml
# formed.yml
workflow:
  organizer:
    type: mlflow
    log_execution_metrics: true
```

Both trainers use `workflow.use_reporter()` to report training and validation
metrics. MLflow records these values and completed epochs on the model step
run. The Torch example in `configs/toy_torch.jsonnet` also enables
`{ type: 'gradient_norm' }`. Remove that entry to skip the extra computation.

The trainer needs no MLflow callback. Keep `type: mlflow` on the organizer.
With `log_execution_metrics` enabled, the execution run also shows the
final evaluation metrics.

## Troubleshooting

### Out of Memory

Reduce batch size in the configuration:

```jsonnet
trainer: {
  train_dataloader: {
    sampler: { batch_size: 32 },  // Smaller batches
  },
}
```

### Slow Training

For the toy task, ensure you're not using large models:

- Check embedding dimension (32 is sufficient)
- Check LSTM hidden size (32 is sufficient)
- Reduce dataset size for quick experiments

For fine-tuning:

- Use gradient accumulation if reducing batch size
- Consider using a smaller backbone (distilbert-base-uncased)
- Enable mixed precision training (bfloat16 or float16)

### MLflow UI Not Working

Make sure you're in the correct directory:

```bash
cd examples/text_classification
uv run --no-sync mlflow ui
```

The MLflow tracking data is stored in `mlruns/` and `mlflow.db` in the example directory.
