# Flax

- [Distributors](#formed.integrations.flax.distributors)
- [Model](#formed.integrations.flax.model)
- Modules
    - [Embedders](#formed.integrations.flax.modules.embedders)
    - [Encoders](#formed.integrations.flax.modules.encoders)
    - [Feedforward](#formed.integrations.flax.modules.feedforward)
    - [Losses](#formed.integrations.flax.modules.losses)
    - [Samplers](#formed.integrations.flax.modules.samplers)
    - [Vectorizers](#formed.integrations.flax.modules.vectorizers)
    - [Weighters](#formed.integrations.flax.modules.weighters)
- Training
    - [Callbacks](#formed.integrations.flax.training.callbacks)
    - [Engine](#formed.integrations.flax.training.engine)
    - [Exceptions](#formed.integrations.flax.training.exceptions)
    - [State](#formed.integrations.flax.training.state)
    - [Trainer](#formed.integrations.flax.training.trainer)
- [Random](#formed.integrations.flax.random)
- [Utils](#formed.integrations.flax.utils)
- [Workflow](#formed.integrations.flax.workflow)

## Keeping metadata out of JIT compilation

Define [`model_inputs` on the data module](../../guides/integrations/ml.md#batch-metadata-and-model-inputs)
to select the fields needed by the model. `FlaxTrainer` and `flax::evaluate`
apply it automatically. When the method selects only text and labels,
changing example IDs cannot invalidate the compiled step. The evaluator
can still read `batch.id`. An explicit `batch_to_inputs` overrides the method.

When calling JAX directly, convert the batch outside the compiled function.

```python
compiled_step = jax.jit(step)
for batch in loader:
    output = compiled_step(batch.model_inputs())
    evaluator.update(batch, output)
```

Without a conversion, the entire batch is the model input. A JAX pytree
round trip preserves the data module's mode, batch size and metadata.
`MetadataTransform` sets `__is_static__ = True`, so IDs in a full batch can
still cause recompilation. Reserve static inputs for values used during
tracing. Changes to input shapes or dtypes can also trigger compilation.

## Training metrics

`FlaxTrainer` uses the callable returned by `workflow.use_reporter()` to report
evaluator results after `on_log` and before `on_eval_end`. The default
prefixes are `train/` and `val/`. The trainer reports `epoch` at
the end of each completed epoch. All reports use `int(state.step)`.

Remove `MlflowCallback` or `{ type: 'mlflow' }` from trainer callbacks.
The MLflow workflow callback records these metrics on the training step
run. [Optuna pruning](../../guides/integrations/optuna.md) can monitor the
same reports.

## Training callback lifecycle

`FlaxTrainer.train()` starts callbacks in registration order. On normal
completion or early stopping, `on_training_end` passes the final state through
the callbacks in that same order. For example, `EarlyStoppingCallback` can
restore the best checkpoint here. An interruption or failure skips the
remaining finalization work.

For each successful start, the trainer calls `on_training_cleanup(self)`
once in reverse order, even if a later callback fails to start. A callback
that fails during startup must release its own partially acquired resources.
The early stopping callback closes the Orbax checkpoint manager before
removing its temporary directory.

Cleanup continues after a cleanup error. The trainer propagates the error
if training succeeded. If training already failed or was interrupted, the
trainer logs the cleanup error and preserves the original exception.

::: formed.integrations.flax.distributors
::: formed.integrations.flax.model
::: formed.integrations.flax.modules.embedders
::: formed.integrations.flax.modules.encoders
::: formed.integrations.flax.modules.feedforward
::: formed.integrations.flax.modules.losses
::: formed.integrations.flax.modules.samplers
::: formed.integrations.flax.modules.vectorizers
::: formed.integrations.flax.modules.weighters
::: formed.integrations.flax.training.callbacks
::: formed.integrations.flax.training.engine
::: formed.integrations.flax.training.exceptions
::: formed.integrations.flax.training.state
::: formed.integrations.flax.training.trainer
::: formed.integrations.flax.random
::: formed.integrations.flax.utils
::: formed.integrations.flax.workflow
