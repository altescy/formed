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

Pass [`batch_to_inputs=datamodule.model_inputs`](../../guides/integrations/ml.md#batch-metadata-and-model-inputs)
to `FlaxTrainer` and `flax::evaluate` to use `AsModelInput`. The converter
sets metadata to `None` before sharding or tracing. Changing example IDs
then leaves the compiled step reusable, while the evaluator can still
read `batch.id`.

When calling JAX directly, convert the batch outside the compiled function.

```python
compiled_step = jax.jit(step)
for batch in loader:
    output = compiled_step(datamodule.model_inputs(batch))
    evaluator.update(batch, output)
```

Without a conversion, the entire batch is the model input. A JAX pytree
round trip preserves the data module's mode, batch size and metadata.
`MetadataTransform` sets `__is_static__ = True`, so IDs in a full batch can
still cause recompilation. Reserve static inputs for values used during
tracing. Changes to input shapes or dtypes can also trigger compilation.

## Data modules and parallel training

A fitted data module stored on a model remains a host object during JAX
transformations. This preserves vocabulary counts and other fitted state.
Finish fitting before tracing. JAX treats the converter as static by
identity, so changes to it in place do not trigger recompilation.

`len(batch)` records the number of examples collated by the data module.
JAX tree operations preserve this count, even when slicing individual
arrays. Use the relevant array axis for the size of a slice or shard.
For example, inside a data-parallel step, `inputs.features.shape[0]` gives
the local example count for batch-first features.
Static metadata stays on the original batch and is never sliced by JAX.
Select model inputs before sharding to keep IDs with the evaluator.

`DataParallelDistributor` expects equal-sized shards. The trainer gathers
per-example outputs in the original order and averages per-device scalar
outputs such as mean loss. Override `gather` for other output conventions,
such as sums or per-class statistics. Replicated training state is restored
separately from the first device.

## Reducing per-batch overhead

The following options are disabled by default.

- Use `SingleDeviceDistributor(use_jax_jit=True)` for functional train and
  evaluation steps with pytree inputs and outputs. Read updated statistics
  and RNG state from the returned `TrainState`. Keep the default NNX transform
  for steps that rely on updates to the original model or graph arguments.
- Use `DataParallelDistributor(keep_replicated=True)` when all replicas apply
  the same parameter and optimizer updates. Callbacks must treat the state as
  read-only. The trainer still shares batch statistics and RNG state from
  the first replica before the next step.
- Use `jit=True` in `flax::evaluate` to compile the model forward pass with
  NNX. This works best for repeated input shapes. Small datasets may spend
  more time compiling than they save during evaluation.

## Training metrics

`FlaxTrainer` uses the callable returned by `workflow.use_reporter()` to report
evaluator results after `on_log` and before `on_eval_end`. The default
prefixes are `train/` and `val/`. The trainer reports `epoch` at
the end of each completed epoch. The default engine counts steps from the initial `state.step` on the host.
Custom engines provide the step number through the returned state.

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
