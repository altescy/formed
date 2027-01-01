# Workflow Guide

## Overview

Formed's workflow system provides a flexible framework for organizing computational pipelines with automatic caching, dependency tracking, and reproducible execution. This guide explains the core concepts and how to work with workflows using Python and Jsonnet/JSON configuration files.

## Core Concepts

### Architecture Components

Formed's workflow system is built around the following core components:

- **`WorkflowStep`**
  - The fundamental unit of computation, defined using the `@workflow.step` decorator
  - Each step represents a reusable, cacheable processing unit
- **`WorkflowGraph`**
  - A Directed Acyclic Graph (DAG) that defines dependencies between steps
  - Built from Jsonnet/JSON configuration files
- **`WorkflowExecutor`**
  - Executes the DAG based on dependency relationships
  - Provides sequential execution with automatic dependency resolution
- **`WorkflowCallback`**
  - Provides hooks for additional processing at step start/end and execution start/end
  - Useful for experiment tracking, monitoring execution results, and integration with experiment management tools
- **`WorkflowCache`**
  - Loads and restores step execution results based on content-based hashes
  - Enables automatic memoization and reproducible experiments
- **`Format`**
  - Handles serialization and deserialization of execution results
  - Can be configured per-step (e.g., `pickle`, `json`, custom formats)
- **`WorkflowOrganizer`**
  - Manages workflow execution and results
  - Multiple organizer types available: `memory`, `filesystem`, `mlflow`
  - Configured via `formed.yml`

### How Workflows Execute

Workflows are executed as Directed Acyclic Graphs (DAGs) where:

- **Dependency resolution**: The executor determines execution order based on step dependencies
- **Content-based caching**: Each step has a fingerprint computed from its source code and parameters
  - Steps are only re-executed when their fingerprint changes
  - Code changes are detected via AST structure, so comments and whitespace changes are ignored
- **Automatic memoization**: Results are cached and restored based on fingerprints
  - Enables reproducible experiments and efficient re-execution

## Working with Steps

### Defining Steps

The most basic way to define a step is to decorate a function with `@workflow.step`:

```python
from formed import workflow

@workflow.step
def your_awesome_step(x: int, y: int) -> int:
    return x + y
```

Default behavior:

- **Caching**: Results are automatically cached based on content-addressed fingerprints
- **Format auto-selection**: Storage format is automatically chosen based on data type
  - JSON-compatible values and dataclass objects are saved as JSON
  - Other objects are serialized using cloudpickle
- **Change detection**: Steps are re-executed when argument values or function code changes
  - Code changes are detected via AST structure, so comments and whitespace changes are ignored
- **Jsonnet reference**: Steps are referenced in Jsonnet using `type: '<function_name>'`
  - Example: `{ steps: { result: { type: 'your_awesome_step', x: 123, y: 456 } } }`

### Step Behavior and Customization

You can customize step behavior using decorator parameters and type annotations:

```python
from typing import Annotated
from formed.workflow import WorkflowStepArgFlag

@workflow.step(
    name="my::awesome_step",   # Custom name for the step
    version="001",             # Manual version control
    deterministic=True,        # Declare step determinism
    cacheable=True,            # Enable/disable caching
    format="json",             # Specify cache format
)
def your_awesome_step(
    x: int,
    y: Annotated[int, WorkflowStepArgFlag.IGNORE],  # Exclude from fingerprint
) -> int:
    return x + y
```

**Decorator parameters:**

- **`name`**: Assign a custom name instead of using the function name
  - Useful for namespacing or when refactoring function names
- **`version`**: Manual version string for the step
  - When specified, AST-based change detection is disabled
  - Increment this when you want to force cache invalidation
- **`deterministic`** defaults to `True`. Use `False` when the same configuration can produce different values across runs. By default, steps that depend on this result also run again, including indirect consumers.
- **`cacheable`** defaults to `None`, which applies the determinism rule. Set it to `False` to skip persistence for just this step. Set it to `True` to explicitly reuse a snapshot, even with changing inputs. Within a run, consumers can still share an uncached result.
- **`format`**: Specify the serialization format for results
  - Can be a string (e.g., `"json"`, `"pickle"`) or a `Format` class instance

**Argument annotations:**

- **`WorkflowStepArgFlag.IGNORE`**: Exclude specific arguments from the step's fingerprint
  - Changes to these arguments won't trigger re-execution
  - Useful for runtime configuration that doesn't affect results (e.g., device selection, logging verbosity)

### Reusing results

The filesystem cache writes each result to a new directory and switches the
`cache/v2/<fingerprint>` symlink atomically. If a write stops before the
switch, the previous result is still available. Use the stable link to read
the current result. Earlier releases could leave incomplete streams, so the
first run recomputes those entries. Historical execution links stay intact.

Each consumer gets a separate iterator. The sequential executor reads uncached
streams on demand. Reports and exceptions from an iterator belong to the
producing step. Its end hooks run when the iterator finishes or raises. If a
consumer stops early, the executor closes the producer before execution end
without reading the remaining items. With several consumers, memory use grows
with the distance between their read positions.

The async executor buffers streams in memory. Each step has one task per
execution. Dependents wait for the same task and observe the same producer
failure. Each consumer reads persisted results from the cache, even on the
first execution. With the filesystem cache, mutating a result in one consumer
leaves the next consumer's input unchanged. If a step fails, its dependents
do not run. Independent branches can finish. A cancelled step cancels the
execution unless another step failed.

### Inspecting execution records

Use a single directory name for each filesystem execution ID and step name.
`FilesystemWorkflowOrganizer.get_execution_json(execution_id)` returns the raw JSON
record, including metadata and the archived graph, or `None` if it is missing.
Use this method to inspect records without constructing Python objects. Reserve
`get()` and artifact loading for trusted records, as they can restore pickled values.

### Describing an execution

Use `tags` to group records and `annotations` to describe how a graph was created.
For example, two runs might use the same graph but come from different comparisons.

```python
from formed import workflow

organizer = workflow.FilesystemWorkflowOrganizer()
execution = workflow.WorkflowExecutionInfo(
    workflow.WorkflowGraph.from_jsonnet("a.jsonnet"),
    metadata=workflow.WorkflowExecutionMetadata(
        tags=["benchmark"],
        annotations={"comparison": {"name": "baseline", "index": 1}},
    ),
)
run = organizer.run(workflow.DefaultWorkflowExecutor(), execution)
saved = organizer.get(run.info.id)
print(saved.info.metadata.annotations["comparison"])
```

Both execution and session annotations accept a mapping of strings to JSON
values. They default to an empty dictionary. Metadata construction copies the
input, including nested objects and arrays. Treat the resulting mapping as
read-only. To change annotations, create new metadata with `dataclasses.replace`.
Annotations do not affect step fingerprints or cache reuse. Put values that
control the computation in the graph as step inputs.

### Grouping executions in a session

Use a session to group related runs, even when their graphs differ. Only runs on
the organizer that opened the session join it. Sessions share the usual step cache.

```python
from formed import workflow

organizer = workflow.FilesystemWorkflowOrganizer()
executor = workflow.DefaultWorkflowExecutor()
metadata = workflow.WorkflowSessionMetadata(tags=["comparison"], annotations={"purpose": "baseline comparison"})

session_id = workflow.WorkflowSessionID("baseline")
with organizer.session(session_id, metadata=metadata) as session:
    first = organizer.run(executor, workflow.WorkflowGraph.from_jsonnet("a.jsonnet"))
    assert first.info.session_id == session.info.id

# A later process can open the same directory and resume a completed session.
with organizer.session(session_id, resume=True):
    second = organizer.run(executor, workflow.WorkflowGraph.from_jsonnet("b.jsonnet"))
    print(second.info.id, second.info.session_id)
```

Omit the ID to generate one. Creating a duplicate ID, resuming a missing ID,
nesting sessions, or supplying different metadata on resume raises an error.
Session annotations describe the group. Executions keep their own annotations
even when a key also appears on the session. Organizers that persist execution
records require unique execution IDs across sessions and standalone runs.
Omit the execution ID to let the storage backend assign one.
Use `workflow.use_session_context()` inside a step to access the session. It
returns `None` outside a session.

The ID type selects the record for `get`, `exists` and `remove`. A session
and an execution can have the same name. When reading an ID from a string
such as a JSON field, wrap it in the corresponding type.

```python
session = organizer.get(workflow.WorkflowSessionID("baseline"))
execution = organizer.get(workflow.WorkflowExecutionID("baseline"))
```

`organizer.get(session_id)` returns the session's definition and most recent
state, or `None` for an unknown ID. Each opening ends in `COMPLETED` on normal exit,
`CANCELED` on keyboard interrupt, async cancellation or an uncaught
`WorkflowExecutionAborted`, or `FAILURE` on another unhandled exception. A caught execution failure lets the session continue.
Callbacks receive `on_session_start` and `on_session_end` for each opening.

- The memory organizer keeps session records and caches for its lifetime.
  It does not retain execution contexts. Use the result of `run()` or a
  callback to observe individual executions.
- The filesystem organizer locks the session while open and stores its current
  record, history and log under `sessions/<id>/`. A released lock allows
  recovery after a process interruption.
- MLflow groups execution runs under one session run across resumptions.
  Use a single writer per session. An MLflow run still marked running must be
  terminated before resuming it. When a filesystem organizer uses an MLflow
  callback, the filesystem record determines whether a session can resume.
  If the initial MLflow upload failed, resuming creates the missing parent
  run and records subsequent executions there.

Use `organizer.exists(session_id)` to check for a saved session.
`organizer.remove(session_id)`
discards its record and session cache. Executions keep their historical
session IDs and shared step results remain available. Reusing the same
session ID creates a new group. To delete an execution, call
`organizer.remove(execution_id)` separately.

Keep the IDs returned by `run()` to retrieve records with `organizer.get(id)`.
Use a tracking integration such as MLflow to browse and search run history.
MLflow finalizes each run after uploading its metrics and artifacts. A
failed final upload marks the run as failed. Removing an execution detaches
step runs that hold active cache entries so other executions can still read
their results.

### Comparing annotations in MLflow

The MLflow organizer and callback log each run's own annotations as parameters
under `annotations.`. Session annotations appear on the parent run. Execution
annotations appear on the execution run, including standalone executions.
Step runs keep their existing parameters. The original JSON structure remains
available in `session.json` and `execution.json`. When a custom tag has the
same name as an internal run tag, MLflow keeps the internal value so formed
can find the execution and its parent session.

| Source | MLflow parameter | Value |
| --- | --- | --- |
| Session annotations `{"purpose": "baseline comparison"}` | `annotations.purpose` | `baseline comparison` |
| Execution annotations `{"comparison": {"index": 1}}` | `annotations.comparison.index` | `1` |
| Execution annotations `{"sources": ["dev", "test"]}` | `annotations.sources.0` | `dev` |
| Graph step input | `steps.evaluate.threshold` | `0.5` |

Each scalar value gets a dotted path. Array indices start at zero. Empty
objects and arrays appear only in the JSON artifact. Avoid ambiguous paths
such as `{"a.b": 1, "a": {"b": 2}}`. MLflow logging raises `ValueError` when
two values would produce the same parameter name.

### Session cache

`organizer.cache` shares step results across executions. Use `session.cache`
for intermediate results that belong to a single session, such as an
[Optuna checkpoint](integrations/optuna.md#inspect-a-checkpoint) containing
`optuna.db` and `summary.json`. Resuming the session
reuses those entries. Removing the session discards its cache and keeps
the shared step cache.

Both caches accept keys that implement `ICacheKey[T]`. A key provides a
stable alphanumeric `fingerprint` and a `format` of type `Format[T]`. Include
the computation, inputs and serialization version in the fingerprint.
An existing `WorkflowStepInfo` already implements this interface. In memory,
values are stored by reference, so save an immutable snapshot before
changing any mutable state.

The MLflow step cache writes to the active step run for the matching key.
Overlapping executions with the same fingerprint each publish to their own
run. Use `session.cache` for checkpoints that have no corresponding step.

The filesystem organizer stores new entries under
`sessions/<id>/cache/<instance_id>/`. A resumed session keeps its instance ID.
After removal, reusing a session name creates a distinct instance. Old cache
handles cannot read or overwrite the new instance's checkpoints.

The MLflow organizer stores session entries in the parent run. Updating a
key replaces its value. There is no revision history. A run tag selects the
current slot only after the upload succeeds. A local file store removes the
previous directory after publication. A per-key file lock protects reads
through `session.cache` while a writer replaces or deletes the entry.
A remote store alternates between
two ZIP files per key so that replacing an entry also removes obsolete files
from the published value. Deleting a key removes the tag and can leave
artifacts in the run. Adding an MLflow callback to a filesystem organizer
keeps the cache on the filesystem.

### Extending an organizer

An organizer that only supplies a step cache and callbacks can group runs
and receive reports with no extra methods. The base organizer keeps no session
records, so these groups cannot be resumed. To support persistent sessions,
save the definition at session start, update the state at session end and
implement `_get_session(session_id)`. The public `get(key)` dispatches to
`_get_session` or `_get_execution` based on the ID type. By default,
`exists(key)` checks whether `get(key)` returns a record. Override
`_session_cache(info)` to store session-specific values by `info.instance_id`.

Implement `remove(key)` if your store supports deletion. Check
`isinstance(key, WorkflowSessionID)` to select the session store. The default
implementation does nothing. Use `_session_lock(session_id)` to exclude concurrent
opens and removals. If multiple processes share the store, extend the
organizer's lock with a storage-specific lock, as the filesystem organizer does.

### Reporting values

`workflow.use_reporter()` returns a `Callable[[object], None]` that you can
call directly or pass to a helper function. Each call to `report(value)` sends
the value to the callbacks active at that moment, using the current session,
execution and step. If neither a session nor an execution is active, the call
does nothing. The same code works outside a workflow without a `None` check.

```python
from dataclasses import dataclass
from formed import workflow

@dataclass(frozen=True)
class Progress:
    current: int
    total: int

@workflow.step("example::process", cacheable=False)
def process() -> int:
    report = workflow.use_reporter()
    for i in range(3):
        report(Progress(i + 1, 3))
    return 3

class PrintProgress(workflow.WorkflowCallback):
    def on_report(self, report: workflow.WorkflowReport[object]) -> None:
        if report.step is not None and isinstance(report.value, Progress):
            print(report.step.info.name, report.value.current, report.value.total)

graph = workflow.WorkflowGraph.from_json({"steps": {"process": {"type": "example::process"}}})
organizer = workflow.MemoryWorkflowOrganizer(callbacks=PrintProgress())
organizer.run(workflow.DefaultWorkflowExecutor(), graph)
```

Delivery is synchronous. A callback exception propagates to the caller.
Each report holds references to the original value and active contexts.
Copy any data you need to keep as a snapshot. During an execution, both
organizer callbacks and callbacks supplied to `organizer.run()` receive reports.
Between executions, only the session's organizer callbacks receive them.

### Callback lifecycle

Session, execution and step callbacks start in registration order. For every
successful start, formed calls the matching end hook once in reverse order.
If a start fails, that callback must release any resources it acquired.
If an end hook raises after successful work, the remaining hooks see the
updated status, including the organizer that saves the record. Hooks that
already ran are not repeated. Cleanup continues after a failure, and any
original failure or cancellation takes precedence. If several end hooks
fail, the first error propagates with the others attached as exception notes.
The MLflow organizer starts its recorder first and ends it last, including
when you supply the recorder explicitly. Configure at most one MLflow
callback for the organizer's experiment.

Raise `WorkflowExecutionAborted` to cancel an execution from a step or callback.
The async executor also cancels outstanding branches when a cached step
triggers the interruption.

### Observing step results

Use `on_step_end` to read `step_context.result` for a completed step.
Both `on_step_start` and `on_step_end` run when the executor restores a result
from cache. In that case `step_context.state.cached` is true. Repeated references
to the same result within an execution do not repeat the hooks. A cache hit
does not replay reports from the original step. When migrating
callbacks that perform side effects only for freshly computed results, skip
both hooks when `step_context.state.cached` is true.

### Reporting metrics

The `formed.workflow.outputs` module defines values that integrations recognize
in intermediate reports and final step results. For example, MLflow records
`workflow.Metrics` and Optuna uses its values to evaluate trials. Custom
reports and step results can use any Python type.

`workflow.Metrics` takes a read-only snapshot of a mapping with string keys and real numeric
values. The optional `step` attribute identifies an iteration and stays separate
from the metric names. Pass an integer or `None`. Construction and JSON
restoration both reject booleans and non-integer indices.

When a resumed session starts reporting at or before the previous MLflow
step, the MLflow callback shifts the session's indexed reports forward so
the first new point follows the previous one. Spacing within the new series
is preserved. Other callbacks still receive the original `Metrics.step`.
This applies only to session reports. Each execution and step run has its
own metric history.

```python
from formed import workflow


@workflow.step("example::evaluate")
def evaluate() -> workflow.Metrics:
    report = workflow.use_reporter()
    for i, score in enumerate([0.6, 0.75, 0.9]):
        report(workflow.Metrics({"accuracy": score}, step=i))
    return workflow.Metrics({"accuracy": score})


class PrintMetrics(workflow.WorkflowCallback):
    def on_report(self, report: workflow.WorkflowReport[object]) -> None:
        if isinstance(report.value, workflow.Metrics):
            print("iteration", report.value.step, dict(report.value))

    def on_step_end(self, step_context, execution_context):
        if isinstance(step_context.result, workflow.Metrics):
            print("final", step_context.info.name, dict(step_context.result))


graph = workflow.WorkflowGraph.from_json({"steps": {"validation": {"type": "example::evaluate"}}})
organizer = workflow.MemoryWorkflowOrganizer(callbacks=PrintMetrics())
for _ in range(2):
    organizer.run(workflow.DefaultWorkflowExecutor(), graph)
```

The first execution prints three intermediate reports and the final result.
The second execution restores the cached `Metrics` object and prints only the
final line. Returning a value does not call `on_report`.

Downstream steps can read `metrics["accuracy"]`, call `metrics.items()` or use
a Jsonnet reference such as `{type: 'ref', ref: 'validation.accuracy'}`.
Use `dict(metrics)` when a downstream function needs a mutable dictionary.

To migrate a step that used `WorkflowStepResultFlag.METRICS`, change its return
type to `workflow.Metrics` and wrap the returned mapping with `workflow.Metrics(...)`.
Optuna and MLflow recognize the returned object at runtime. A plain dictionary
is an ordinary step result. If you set an explicit step version, increment it
so older cached dictionaries are recomputed.

### Step Runtime Context

Steps can access runtime context and utilities during execution:

```python
from formed.workflow import use_step_context, use_step_logger, use_step_workdir

@workflow.step
def my_step(x: int) -> int:
    # Access step context (info, state, fingerprint, etc.)
    context = use_step_context()

    # Access step-specific logger
    logger = use_step_logger()
    logger.info(f"Processing {x}")

    # Access step-specific working directory
    workdir = use_step_workdir()
    # Save temporary files to workdir

    return x * 2
```

These context managers provide:
- **`use_step_context()`**: Access to step metadata and execution state
- **`use_step_logger()`**: Step-specific logger instance
- **`use_step_workdir()`**: Dedicated working directory for the step

## Working with Configurations

### Configuration Structure

Workflows are defined using Jsonnet or JSON configuration files with the following structure:

```jsonnet
{
  steps: {                                      // Required root key
    dataset: {                                  // Arbitrary name for the step result
      type: 'generate_dataset',                 // Name of the step defined in Python
      size: 100                                 // Step arguments
    },
    model: {
      type: 'train_model',
      dataset: { type: 'ref', ref: 'dataset' }  // Reference another step's result
    }
  }
}
```

**Key concepts:**

- **`steps`**: Required root object containing all workflow steps
- **Step names**: Arbitrary identifiers for step results (e.g., `dataset`, `model`)
- **`type`**: The registered name of the step (function or class)
- **Step references**: Use `{ type: 'ref', ref: 'step_name' }` to pass one step's output as another step's input
- **Arguments**: All other keys in the step object are passed as arguments to the step

### Basic Workflow Example

**1. Define steps in Python:**

```python
# my_project.py
from formed import workflow

@workflow.step
def add_two_integers(a: int, b: int) -> int:
    return a + b
```

**2. Write Jsonnet configuration:**

Specify the step using `type` and provide corresponding arguments:

```jsonnet
// config.jsonnet
{
  steps: {
    result: {
      type: 'add_two_integers',
      a: 1,
      b: 2
    }
  }
}
```

**3. Configure required modules:**

In `formed.yml`, specify the Python modules containing your steps in `required_modules`.
All submodules under the specified modules will also be loaded:

```yaml
# formed.yml
required_modules:
  - my_project
```

**4. Execute from command line:**

```bash
$ ls
config.jsonnet  formed.yml  my_project.py

$ formed workflow run config.jsonnet
```

By default, the CLI reads `formed.yml` in the current directory if it exists.
Use `--settings PATH` once to select a different file. The CLI imports its
`required_modules` before building the command list, so integration commands
also appear in `--help`.

```bash
formed --settings experiment.yml --help
formed --settings experiment.yml workflow run config.jsonnet
```

You can also place `--settings` after `workflow` or after the subcommand.
`formed --version` skips settings loading.

### Advanced Configuration Patterns

#### Object Construction

[altescy/colt](https://github.com/altescy/colt) automatically maps configuration to Python objects based on type hints and function signatures:

```python
class AwesomeProcessor:
    def __init__(self, name: str):
        ...

@workflow.step
def do_experiment(processor: AwesomeProcessor):
    ...
```

The following configuration automatically constructs an `AwesomeProcessor` instance and passes it to `do_experiment`:

```jsonnet
{
  steps: {
    experiment: {
      type: 'do_experiment',
      processor: {
        name: "Alice"  // Maps to AwesomeProcessor.__init__ parameters
      }
    }
  }
}
```

#### Using Registrable

Use `colt.Registrable` to register classes with a common interface, making it easy to inject and swap logic:

```python
import colt

class BaseCallback(colt.Registrable):
    ...

@BaseCallback.register("log")
class LoggingCallback(BaseCallback):
    ...

@BaseCallback.register("notify")
class NotificationCallback(BaseCallback):
    ...

@workflow.step
def train_model(..., callbacks: list[BaseCallback]):
    ...
```

In the configuration, registered types can be referenced by their registration names:

```jsonnet
{
  steps: {
    model: {
      type: 'train_model',
      ...,
      callbacks: [
        { type: 'log', ... },      // LoggingCallback
        { type: 'notify', ... }    // NotificationCallback
      ]
    }
  }
}
```

#### Direct Module References

Use the `type: 'path.to:ClassName'` notation to reference any class or function from any module:

```python
@workflow.step
def train_sklearn(model, X, y):
    ...
```

```jsonnet
{
  steps: {
    model: {
      type: 'train_sklearn',
      model: {
        type: 'sklearn.ensemble:RandomForestClassifier',
        n_estimators: 100,
      },
      ...
    }
  }
}
```

**Syntax:** `'module.path:ClassName'` or `'module.path:function_name'`

This allows you to use any Python object without pre-registration.

### JSON Schema Support

The `formed workflow schema` command generates a JSON Schema for your workflow configuration:

```bash
formed workflow schema --output schema.json
```

Use this schema with JSON Schema-compatible LSP (Language Server Protocol) implementations for:
- Auto-completion
- Type validation
- Documentation on hover

Reference the schema in your configuration file:

```json
{
  "$schema": "./schema.json",
  "steps": {
    ...
  }
}
```

This enables IDE support for efficient configuration writing with validation and auto-completion.
