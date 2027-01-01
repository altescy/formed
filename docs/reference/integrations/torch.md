# Torch

- [Context](#formed.integrations.torch.context)
- [DataLoader](#formed.integrations.torch.dataloader)
- [Distributors](#formed.integrations.torch.distributors)
- [Initializers](#formed.integrations.torch.initializers)
- [Model](#formed.integrations.torch.model)
- [Schedulers](#formed.integrations.torch.schedulers)
- [Utils](#formed.integrations.torch.utils)
- Modules
    - [Decoders](#formed.integrations.torch.modules.decoders)
    - [Embedders](#formed.integrations.torch.modules.embedders)
    - [Encoders](#formed.integrations.torch.modules.encoders)
    - [Feedforward](#formed.integrations.torch.modules.feedforward)
    - [Losses](#formed.integrations.torch.modules.losses)
    - [Masks](#formed.integrations.torch.modules.masks)
    - [Samplers](#formed.integrations.torch.modules.samplers)
    - [States](#formed.integrations.torch.modules.states)
    - [ScalarMix](#formed.integrations.torch.modules.scalarmix)
    - [Vectorizers](#formed.integrations.torch.modules.vectorizers)
    - [Weighters](#formed.integrations.torch.modules.weighters)
- Training
    - [Callbacks](#formed.integrations.torch.training.callbacks)
    - [Engine](#formed.integrations.torch.training.engine)
    - [Exceptions](#formed.integrations.torch.training.exceptions)
    - [State](#formed.integrations.torch.training.state)
    - [Trainer](#formed.integrations.torch.training.trainer)
- [Workflow](#formed.integrations.torch.workflow)

## Model inputs

`TorchTrainer`, `torch::evaluate` and `torch::predict` use the full batch
by default. Pass [`batch_to_inputs=datamodule.model_inputs`](../../guides/integrations/ml.md#batch-metadata-and-model-inputs)
to use `AsModelInput`, or supply a custom callable.
Only the selected inputs are moved to the model's device. The evaluator or
prediction postprocessor receives the original batch and model output.
If a metric combines tensors from both, align their devices in the metric.

::: formed.integrations.torch.context
::: formed.integrations.torch.dataloader
::: formed.integrations.torch.distributors
::: formed.integrations.torch.initializers
::: formed.integrations.torch.model
::: formed.integrations.torch.schedulers
::: formed.integrations.torch.utils
::: formed.integrations.torch.modules.decoders
::: formed.integrations.torch.modules.embedders
::: formed.integrations.torch.modules.encoders
::: formed.integrations.torch.modules.feedforward
::: formed.integrations.torch.modules.losses
::: formed.integrations.torch.modules.masks
::: formed.integrations.torch.modules.samplers
::: formed.integrations.torch.modules.states
::: formed.integrations.torch.modules.scalarmix
::: formed.integrations.torch.modules.vectorizers
::: formed.integrations.torch.modules.weighters
::: formed.integrations.torch.training.callbacks
::: formed.integrations.torch.training.engine
::: formed.integrations.torch.training.exceptions
::: formed.integrations.torch.training.state
::: formed.integrations.torch.training.trainer
::: formed.integrations.torch.workflow
