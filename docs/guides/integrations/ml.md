# ML Integration Guide

## Overview

The `formed.integrations.ml` module provides framework-agnostic machine learning utilities organized into three main components:

- **Data Transformation**: Type-safe, composable transformations with automatic batching using field transforms and `DataModule`
- **Metrics**: Various metrics for classification, regression, and ranking tasks with a consistent interface
- **DataLoader**: Utilities for efficient data loading and batching in training pipelines

## Data Transformation

### Overview

The data transformation system provides a structured way to convert raw data into model-ready batches:

- **BaseTransform** provides the shared interface for individual fields and entire data modules.
- **MetadataTransform** keeps values such as example IDs in the full batch and sets them to `None` in model inputs.
- **DataModule** combines transforms and can itself be used as a transform at any nesting depth.
- **Transformation pipeline**: Raw data → `instance()` → batchable instances → `batch()` → batches

### Basic Example

```python
from typing import Any, Generic

from formed.common.iterutils import batched
from formed.integrations import ml

# Define field-level transformations using DataModule
# Field transforms and nested data modules are automatically batched
class TextClassificationDataModule(ml.DataModule):
    id: ml.MetadataTransform
    text: ml.Tokenizer
    label: ml.Extra[ml.LabelIndexer] = ml.Extra.default()  # Use Extra for optional fields (e.g., absent during inference)


train_dataset = [
    {"id": "1", "text": "I love programming.", "label": "positive"},
    {"id": "2", "text": "I hate bugs.", "label": "negative"},
]
test_dataset = [
    {"id": "3", "text": "Debugging is fun.", "label": "positive"},
    {"id": "4", "text": "I dislike errors.", "label": "negative"},
]

datamodule = TextClassificationDataModule(
    id=ml.MetadataTransform(),
    text=ml.Tokenizer(),
    label=ml.LabelIndexer(),
)

# Build vocabularies and label sets
with datamodule.train():
    # Convert raw data to batchable instances using datamodule.instance()
    train_instances = [datamodule.instance(example) for example in train_dataset]

test_instances = [datamodule.instance(example) for example in test_dataset]

# Create batches using datamodule.batch()
# The DataModule structure is preserved in batched form
for batch in map(datamodule.batch, batched(train_instances, batch_size=2)):
    print("Train Batch:", batch)
    # Train Batch: TextClassificationDataModule(
    #   id=['1', '2'],
    #   text=Tokenizer(
    #     surfaces=IDSequenceBatch(
    #       ids=array([[1, 4, 5], [1, 3, 2]]),
    #       mask=array([[ True,  True,  True], [ True,  True,  True]])
    #     ),
    #   ),
    #   label=array([0, 1]),
    # )
```

### Field transforms

Use `BaseTransform` for generic code that accepts any transform, including
a `DataModule`. Its four type arguments describe the source object, the value
extracted by the accessor, the instance value and the batch value.

Inherit from `BaseTransform` to implement a custom transform. The two
methods also work independently of a data module.

- **`instance(...)`**: Converts raw input data into a batchable instance
- **`batch(...)`**: Converts a sequence of instances into a batch

**Preprocessing with accessors:**

Use the `accessor` parameter to specify which field to process or apply preprocessing:

- `SomeTransform(..., accessor="path.to.field")` extracts data from nested structures using dot notation
- `SomeTransform(..., accessor=lambda raw: ...)` applies custom extraction logic with a function

This allows transforms to work with complex nested data structures without modifying the transform implementation.

### DataModule

A `DataModule` is a `BaseTransform`. Declare a nested data module just like
any other field. For example, `text: ml.Tokenizer` lets the outer module
apply `instance()` and `batch()` to the entire tokenizer. In model input mode,
the nested field becomes a `Tokenizer[AsModelInput]` and its own fields
switch modes recursively.

For a custom class `Words` that directly inherits from
`BaseTransform[dict, str, str, Sequence[str]]`, a field declared as
`words: Words` has type `Sequence[str]` in both batch and model input modes.
An optional field declared as `Extra[Words]` keeps `Sequence[str] | None`.

A field declared as `BaseTransform[S, T, I, B]` can also hold metadata or a
nested data module. Its instance type is `I` and its batch type is `B`.
In model input mode, Pyright infers `B | None | DataModule[AsModelInput]`.
Narrow the value before using it if needed.

**Key features:**

- **Composability**: Nest DataModules to handle complex hierarchical data
- **Type preservation**: Field structure is maintained across transformations
- **Training mode**: Use `with datamodule.train():` context to build vocabularies and other statistics

### Type System

A single DataModule class describes four views of the same fields.

| Mode | How to obtain it | Fields |
| --- | --- | --- |
| `AsConverter` | Construct the data module | Configured transforms and parameters |
| `AsInstance` | `datamodule.instance(example)` | Values for a single example |
| `AsBatch` | `datamodule.batch(instances)` | Batched values including metadata |
| `AsModelInput` | `datamodule.model_inputs(batch)` | Batched values with metadata set to `None` |

Construct the converter and use its methods to create the other three
views. The `__mode__` property is read-only. A mode annotation such as
`AsModelInput` describes the result of a conversion.
Declare the return types on the data module. The base class supplies all
three methods.

For a function that accepts both a batch and model inputs, use a union of
the two views, such as `Samples[AsBatch] | Samples[AsModelInput]`. This
keeps metadata optional inside the function and excludes converters and
individual instances.

```python
from typing import Any

from formed.integrations import ml
from formed.integrations.ml import types as mlt

class TextClassificationDataModule(
    ml.DataModule[
        mlt.DataModuleModeT,
        dict[str, Any],
        "TextClassificationDataModule[mlt.AsInstance]",
        "TextClassificationDataModule[mlt.AsBatch]",
        "TextClassificationDataModule[mlt.AsModelInput]",
    ]
):
    id: ml.MetadataTransform[Any, str]
    text: ml.Tokenizer
    label: ml.Extra[ml.LabelIndexer] = ml.Extra.default()


datamodule = TextClassificationDataModule(
    id=ml.MetadataTransform(), text=ml.Tokenizer(), label=ml.LabelIndexer()
)
with datamodule.train():
    instance = datamodule.instance({"id": "1", "text": "Hello", "label": "greeting"})

batch = datamodule.batch([instance])
inputs = datamodule.model_inputs(batch)
batch.id                  # Sequence[str]
inputs.id                 # None
inputs.text               # Tokenizer[AsModelInput]
inputs.text.surfaces.ids  # numpy.ndarray
inputs.label              # numpy.ndarray | None
```

### Special Field Types

The ML integration provides special field descriptors for common patterns:

- **`Extra`**: Marks fields that may be absent in some contexts (e.g., labels during inference)
  - Use `Extra[SomeTransform]` to declare optional fields
  - The converter exposes the configured transform or `None`.
  - Within a batch each extra field must be present for every item or absent for every item.
    If all values are missing the batch field is `None`. Mixed presence raises a
    `ValueError` identifying the field. Group examples by label availability
    when training on a mix of labeled and unlabeled data.
  - Example: `label: ml.Extra[ml.LabelIndexer] = ml.Extra.default()`

- **`Param[T]`** holds configuration or a dependency used by the converter.
  Its type is `T` on the converter. On instances, batches and model inputs,
  both its type and value are `None`. Changes to a parameter do not become
  part of the JIT cache key through the input data.
  - Declare a default with `scale: ml.Param[int] = ml.Param.default(2)`.
    For a fresh value per converter, use
    `dataclasses.field(default_factory=ml.Param.default_factory(factory))`.
  - A transform passed as a parameter is a dependency. To apply it to each
    example and include it in training, declare the transform directly or
    wrap an optional transform in `Extra`.
  - Use `MetadataTransform` for per-example values such as IDs.

For example, `Tokenizer.analyzer` is a parameter. Pass the analyzer directly
to the constructor. The converter also uses it to reconstruct text from a batch.

```python
tokenizer = ml.Tokenizer(analyzer=ml.CharacterTextAnalyzer())
with tokenizer.train():
    instance = tokenizer.instance("abc")
batch = tokenizer.batch([instance])
inputs = tokenizer.model_inputs(batch)

assert instance.analyzer is batch.analyzer is inputs.analyzer is None
assert tokenizer.reconstruct(batch) == ["abc"]
```

### Shared transforms and type inference

A transform declared with `typing.ClassVar` or assigned without a type
annotation stays on the class. All instances share it, and the data module
excludes it from batching.

For example, given `config: ClassVar[ml.ScalarTransform] = ml.ScalarTransform()`,
Pyright still uses the transform's mode-specific `__get__` overloads.
It infers `float` for `instance.config` and `numpy.ndarray` for `batch.config`.
It also infers `numpy.ndarray` for `inputs.config` in model input mode.
All three expressions return the shared `ScalarTransform` at runtime.

If you need to share a transform, keep it in a module-level variable.
To preserve access through `batch.config`, expose it as a typed property
on the data module.

```python
from formed.integrations import ml

_SHARED = ml.ScalarTransform()


class Samples(
    ml.DataModule[
        ml.DataModuleModeT,
        dict[str, float],
        "Samples[ml.AsInstance]",
        "Samples[ml.AsBatch]",
        "Samples[ml.AsModelInput]",
    ]
):
    value: ml.ScalarTransform = ml.ScalarTransform()

    @property
    def config(self) -> ml.ScalarTransform:
        return _SHARED
```

### Batch metadata and model inputs

A batch can contain more information than the model needs. For example,
`ml.MetadataTransform[Any, str]` preserves an ID as a string on each instance
and a `Sequence[str]` on the batch. Use `ml.Extra` only when the value can
actually be absent.

Call `datamodule.model_inputs(batch)` on the converter that built the batch.
It creates a new container and recursively converts nested data modules.
Arrays are shared with the original batch. A `MetadataTransform` field has
both type and value `None` in model input mode. Other transforms keep their
batched values, including static values used by the model.

An `accessor` stays on the converter, including on nested data modules.
Instances, batches and model inputs have `accessor=None`.

Use the `accessor` argument to extract or format a metadata value.
For example, given a field `id: ml.MetadataTransform[dict, str]`, configure
its transform with the following expression.

```python
ml.MetadataTransform(accessor=lambda row: f"example-{row['id']}")
```

The field has type `str` on an instance, `Sequence[str]` on a batch and
`None` on model inputs. Subclasses of `MetadataTransform` follow the same
rule. The independent `__is_static__` flag controls how JAX handles the
field when you pass a full batch to JIT.

When using named transforms in workflow configuration, the field annotation
determines which registry resolves the name. Register custom transforms on
the base class that matches the field.

| Field annotation | Example registered name |
| --- | --- |
| `ml.BaseTransform` | `scalar`, `metadata`, `tokenizer` |
| `ml.DataModule` | `tokenizer` |

Torch and Flax pass the full batch to the model by default. To use the
metadata-free view, annotate the model input as
`TextClassificationDataModule[mlt.AsModelInput]` and pass the same callable
to the trainer and any standalone evaluation or prediction step.

```python
from formed.integrations import flax as fl

trainer = fl.FlaxTrainer(
    train_dataloader=loader,
    batch_to_inputs=datamodule.model_inputs,
)
```

In a workflow, use `batch_to_inputs: ref('datamodule.model_inputs')`.
The trainer applies the conversion during both training and validation.
Evaluators and prediction postprocessors receive the original batch, so
they can still access example IDs.

A custom `Callable[[BatchT], ModelInputT]` can convert any batch type to
the input expected by a model. Both trainers use the type parameter order
`[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]`. Pyright infers
the model input type from the callable, or from the batch type when the
callable is omitted.

See [Flax and JIT compilation](../../reference/integrations/flax.md#keeping-metadata-out-of-jit-compilation)
for the effect on compilation.

## Metrics

### Overview

The `ml.metrics` module implements various metrics for machine learning tasks with a consistent interface:

**Metric lifecycle:**
- **`update(...)`**: Update internal state with predictions and targets
- **`compute()`**: Calculate final metrics and return as a dictionary
- **`reset()`**: Reset internal state for the next evaluation round

This pattern supports incremental metric computation across multiple batches.

### Basic Usage

```python
from formed.integrations import ml

metric = ml.MulticlassAccuracy(average="macro")
metric.update(
    ml.MulticlassAccuracy.Input(
        predictions=[0, 2, 1, 3],
        targets=[0, 1, 2, 3],
    ),
)
metrics = metric.compute()  # => {"accuracy": 0.5}
metric.reset()
```

Available metrics include:

- **Classification**: Accuracy, Precision, Recall, F-beta, etc.
- **Regression**: MAE, MSE, RMSE, R², etc.
- **Ranking**: MRR, NDCG, etc.
- **Utilities**: Average (for tracking losses and other scalars)

### Building Evaluators

Use base metric classes (e.g., `MulticlassClassificationMetric`) to build reusable, configurable evaluators:

```python
from typing import NamedTuple, Sequence
import numpy

class ClassificationBatch(NamedTuple):
    data: ...
    label: numpy.ndarray | None


class ClassifierOutput(NamedTuple):
    label: numpy.ndarray
    loss: float | None


class ClassificationEvaluator:
    def __init__(self, metrics: Sequence[ml.MulticlassClassificationMetric]) -> None:
        self._loss = ml.Average("loss")
        self._metrics = metrics

    def update(
        self,
        inputs: ClassificationBatch,
        output: ClassifierOutput,
    ) -> None:
        if output.loss is not None:
            self._loss.update([output.loss])
        if inputs.label is not None:
            predictions = output.label.tolist()
            targets = inputs.label.tolist()
            for metric in self._metrics:
                metric.update(metric.Input(predictions=predictions, targets=targets))

    def compute(self) -> dict[str, float]:
        metrics = self._loss.compute()
        for metric in self._metrics:
            metrics.update(metric.compute())
        return metrics

    def reset(self) -> None:
        self._loss.reset()
        for metric in self._metrics:
            metric.reset()


evaluator = ClassificationEvaluator(
    metrics=[
        ml.MulticlassAccuracy(average="macro"),
        ml.MulticlassFBeta(average="macro"),
    ]
)
```

This pattern provides:

- **Common interface**: Unified API across different metric types
- **Configurable composition**: Mix and match metrics for different tasks
- **Task-specific logic**: Encapsulate evaluation logic per task

## DataLoader

### Overview

The `ml.DataLoader` class provides efficient data loading utilities for training pipelines. It combines three key components:

- **BatchSampler**: Generates batch indices (which items to include in each batch)
- **Collator**: Transforms a sequence of items into a batch
- **DataLoader**: Orchestrates sampling and collation with optional prefetching

This separation of concerns allows flexible configuration of batching strategies independent of data transformation logic.

### Core Components

#### BatchSampler

`BaseBatchSampler` generates sequences of indices for batching:

**BasicBatchSampler** - Standard batching with shuffle support:

```python
from formed.integrations import ml

sampler = ml.BasicBatchSampler(
    batch_size=32,
    shuffle=True,      # Shuffle data before batching
    drop_last=False,   # Keep incomplete final batch
    seed=0,            # Random seed for reproducibility
)
```

**SizeOrderedBucketBatchSampler** - Batch by item size for efficiency:

```python
sampler = ml.SizeOrderedBucketBatchSampler(
    attribute="text",  # Attribute to determine size (or callable)
    batch_size=32,
    shuffle=True,      # Shuffle batches (not items within batches)
    drop_last=False,
)
```

This sampler:

1. Sorts items by size (e.g., sequence length)
2. Groups consecutive items into batches
3. Optionally shuffles the batches

Benefits:

- Reduces padding in batches (items have similar sizes)
- Improves training efficiency and memory usage
- Particularly useful for variable-length sequences

#### Collator

The collator is a function that transforms a sequence of items into a batch. Common patterns:

**Using DataModule's batch method:**

```python
# DataModule.batch is a perfect collator
collator = datamodule.batch
```

**Custom collator function:**

```python
import numpy as np

def custom_collator(items):
    # Stack features and labels
    features = np.stack([item.features for item in items])
    labels = np.array([item.label for item in items])
    return {"features": features, "labels": labels}
```

#### DataLoader

`DataLoader` combines sampler and collator to create batched iterators:

```python
from formed.integrations import ml

loader = ml.DataLoader(
    sampler=ml.BasicBatchSampler(batch_size=32, shuffle=True),
    collator=datamodule.batch,
    buffer_size=0,  # Optional prefetch buffer (see below)
)

# Create batched iterator from dataset
for batch in loader(instances):
    # Process batch
    ...
```

### Basic Usage

Complete example with DataModule integration:

```python
from formed.integrations import ml
from formed.common.iterutils import batched

# 1. Define DataModule
class MyDataModule(ml.DataModule):
    features: ml.TensorTransform
    label: ml.LabelIndexer

datamodule = MyDataModule(
    features=ml.TensorTransform(),
    label=ml.LabelIndexer(),
)

# 2. Create instances
with datamodule.train():
    train_instances = [datamodule.instance(ex) for ex in train_data]
test_instances = [datamodule.instance(ex) for ex in test_data]

# 3. Create DataLoader
train_loader = ml.DataLoader(
    sampler=ml.BasicBatchSampler(batch_size=32, shuffle=True),
    collator=datamodule.batch,
)

# 4. Iterate over batches
for batch in train_loader(train_instances):
    # batch is MyDataModule[AsBatch] with properly batched fields
    ...
```

### Advanced Features

#### Prefetch Buffering

When collation is expensive, use buffering to prefetch batches in a background process:

```python
from formed.common.ctxutils import closing

loader = ml.DataLoader(
    sampler=ml.BasicBatchSampler(batch_size=32, shuffle=True),
    collator=datamodule.batch,
    buffer_size=10,  # Prefetch up to 10 batches in background
)

# Use with context manager for proper cleanup
with closing(loader(instances)) as batches:
    for batch in batches:
        # Process batch while next batches are prepared
        ...
```

**Important notes:**

- Collator and referenced objects must be picklable (for multiprocessing)
- Always use context manager (`closing`) to ensure background process cleanup
- Adjust `buffer_size` based on collation cost and memory constraints

#### Size-Ordered Batching for Sequences

For variable-length sequences, size-ordered batching reduces padding:

```python
# Instances have varying text lengths
sampler = ml.SizeOrderedBucketBatchSampler(
    attribute="text.surfaces",  # Path to sequence field
    batch_size=32,
    shuffle=True,
)

loader = ml.DataLoader(sampler=sampler, collator=datamodule.batch)

for batch in loader(instances):
    # Batch contains items with similar lengths
    # Less padding → more efficient training
    ...
```

Alternative: use callable for custom size extraction:

```python
sampler = ml.SizeOrderedBucketBatchSampler(
    attribute=lambda item: len(item.text.surfaces.ids),
    batch_size=32,
)
```

## Workflow Integration

### DataModule in Workflows

DataModules can be constructed and used in Jsonnet workflow configurations:

```jsonnet
{
  steps: {
    # 1. Load IMDB dataset from Huggingface Datasets
    dataset: {
      type: 'datasets::load_dataset',
      path: 'stanfordnlp/imdb',
      split: 'train[:100]',
    },

    # 2. Build DataModule and create instances
    datamodule_and_instances: {
      type: 'ml::train_datamodule_with_instances',
      dataset: { type: 'ref', ref: 'dataset' },
      datamodule: {
        type: 'classification:TextClassificationDataModule',
        id: { accessor: { type: 'classification:ExampleID' } },
        text: {
          type: 'formed.integrations.ml:Tokenizer',
          surfaces: { unk_token: '<UNK>', min_df: 3, max_vocab_size: 10000 },
          characters: { unk_token: '<UNK>', min_characters: 5 },
        },
        label: {},
      },
    },

    # 3. Use the constructed DataModule and instances
    model: {
      type: 'your_training_step',
      # Reference instances from previous step
      train_dataset: { type: 'ref', ref: 'datamodule_and_instances.instances' },
      train_dataloader: {
        type: 'formed.integrations.ml:DataLoader',
        # Reference batch function from DataModule
        collator: { type: 'ref', ref: 'datamodule_and_instances.datamodule.batch' },
      },
      ...
    },
  },
}
```

### Workflow Patterns

**Using `ml::train_datamodule_with_instances`:**

This built-in step builds DataModule vocabularies and creates instances in one operation:

- Takes a dataset and a DataModule configuration
- Returns both the fitted DataModule and processed instances
- Ensures vocabularies are built correctly in training mode

**Field references:**

Access specific fields from previous steps using dot notation:

- `{ type: 'ref', ref: 'step_name.field_name' }` accesses nested fields
- Example: `'datamodule_and_instances.instances'` gets the instances field

**Method references:**

Reference DataModule methods directly in configurations:

- `{ type: 'ref', ref: 'step_name.datamodule.batch' }` references the batch method
- Allows passing transformation functions as parameters
- Enables configuration-driven pipeline construction
