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

Use `MetadataTransform` for example IDs, filenames and other values needed
by evaluators. The original batch retains these values. When JAX reconstructs
the batch inside a compiled step, these fields are `None`. Changing IDs
across batches does not trigger recompilation.

```python
from formed.integrations import ml

class MyDataModule(ml.DataModule):
    features: ml.TensorTransform
    id: ml.MetadataTransform
```

For a custom transform, set `__is_metadata__ = True` on its class to get the
same behavior. JAX pytree operations such as `jax.tree.map` omit metadata
values from instances and batches, including nested data modules and
`Extra` fields. A model can keep a data module for preparing new batches.
Its transforms survive an `nnx.jit` call.

Use `__is_static__ = True` for hashable values used by the compiled function.
This takes precedence over `__is_metadata__`, including when inherited from
`MetadataTransform`. Changes to static values or input shapes can trigger
recompilation.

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
