# Optimize a workflow with Optuna

Install `formed[optuna]` and save the following files in the same directory.
Each trial runs one workflow. The Optuna study retains the execution ID for
each evaluated trial.

## Define the workflow

In `workflow.jsonnet`, parse the JSON object supplied through the `params`
external variable. The sampled values become ordinary step inputs, so
steps with unchanged inputs can reuse their cached results.

```jsonnet
local params = std.parseJson(std.extVar('params'));
{
  steps: {
    evaluate: { type: 'example::evaluate', x: params.x },
  },
}
```

## Define the search

Save this as `search.jsonnet`. The workflow path is relative to this file.
The objective selects a final metric by step name and metric name. Optional
pruning monitors a single intermediate metric, which can come from a different
step. Both use the objective's direction.

```jsonnet
{
  workflow: 'workflow.jsonnet',
  search_space: { x: { type: 'float', low: 0, high: 6 } },
  objective: { step: 'evaluate', metric: 'score', direction: 'maximize' },
  sampler: { type: 'random' },
  pruning: {
    step: 'evaluate',
    metric: 'estimate',
    pruner: { type: 'median', n_startup_trials: 3 },
  },
}
```

The supported distributions are `float`, `int` and `categorical`. Remaining
fields are passed to the corresponding Optuna suggestion method. The sampler
has short names `tpe` (default) and `random`. Pruner aliases are `median`
(default), `threshold`, `successive_halving` and `hyperband`. Omit `pruning`
to disable pruning.

Colt also accepts import paths for Optuna and custom sampler and pruner
classes. For example, to try three fixed values of `x`, replace the sampler
in the search definition with the following object.

```jsonnet
sampler: {
  type: 'optuna.samplers:GridSampler',
  search_space: { x: [1, 3, 5] },
},
```

Use the same syntax for a pruner, such as
`pruner: { type: 'optuna.pruners:PercentilePruner', percentile: 25.0 }`.
The search definition can import Python code, so use trusted configurations.

## Register the step

Save the step in `example_steps.py` so the CLI and Python examples can share it.

```python
from formed import workflow


@workflow.step("example::evaluate", cacheable=False)
def evaluate(x: float) -> workflow.Metrics:
    report = workflow.use_reporter()
    score = 10 - (x - 3) ** 2
    report(workflow.Metrics({"estimate": score}, step=0))
    return workflow.Metrics({"score": score})
```

For each trial, `optimize_workflow()` adds an internal callback to that
execution alongside the organizer's configured callbacks. Configure
`objective` and optional `pruning` in `search.jsonnet`. No callback
registration is needed in `formed.yml`.

In this example, pruning uses `estimate` from intermediate `workflow.Metrics`
reports. The objective comes from `score` in the `workflow.Metrics` returned
by the completed step, including on cache hits. Reporting a value named
`score` alone does not supply the objective.

## Prune Torch and Flax training

The [text classification example](https://github.com/altescy/formed/blob/main/examples/text_classification/README.md#hyperparameter-tuning-with-optuna)
tunes two small LSTMs, resumes the searches and checks the trial history
against MLflow.

Both trainers report evaluator metrics automatically inside a workflow.
For example, suppose the workflow step named `model` trains with a validation
dataset and an evaluation callback that computes `accuracy`. A separate
step named `evaluation` returns the final `accuracy` in `workflow.Metrics`.
Use these fields in the search definition.

    objective: { step: 'evaluation', metric: 'accuracy', direction: 'maximize' },
    pruning: {
      step: 'model',
      metric: 'val/accuracy',
      pruner: { type: 'median', n_startup_trials: 5 },
    },

Use the workflow step name and the full metric name including the trainer's
validation prefix. The evaluation schedule controls when validation values
arrive. Optuna compares values at the trainer's `state.step`, even for
epoch-based evaluation. Different batch sizes can put epoch boundaries at
different steps.

With MLflow tracking enabled, the training step run records the value that
triggered pruning. The trainer releases temporary checkpoints and skips
best-state restoration on interruption. A normal early stop still restores
the best state so the evaluation step can run.

## Run and resume from the CLI

Add both modules to `formed.yml`. The CLI discovers the `optuna` command when
it imports `formed.integrations.optuna`.

```yaml
required_modules:
  - formed.integrations.optuna
  - example_steps
```

Run five trials, then add five more to the same session.

```bash
formed optuna optimize search.jsonnet --session-id quadratic --n-trials 5
formed optuna optimize search.jsonnet --session-id quadratic --resume --n-trials 5
```

Use `--n-trials`, `--timeout` in seconds, or both. Each budget applies to the
current invocation. A new search can omit `--session-id` to generate an ID.
To use a different settings file, run
`formed --settings experiment.yml optuna optimize search.jsonnet --n-trials 5`.

The command prints a JSON summary with `session_id`, cumulative trial counts
and `best_trial`. The best trial includes its number, value, parameters and
workflow execution ID. If no trial has completed, `best_trial` is `null`.

## Run and resume from Python

Save this as `run.py` and run `python run.py` once. Run `python run.py --resume`
to add five more trials. This example uses a separate session from the CLI.

```python
import sys

import example_steps
from formed import workflow
from formed.integrations.optuna import OptimizationInfo, optimize_workflow


organizer = workflow.FilesystemWorkflowOrganizer(".formed")
config = OptimizationInfo.from_jsonnet("search.jsonnet")
session_id = workflow.WorkflowSessionID("quadratic-python")
study = optimize_workflow(
    organizer,
    workflow.DefaultWorkflowExecutor(),
    config,
    session_id=session_id,
    resume="--resume" in sys.argv,
    n_trials=5,
)

if any(t.state.name == "COMPLETE" for t in study.trials):
    best = study.best_trial
    print(best.params, best.value)
    execution = organizer.get(workflow.WorkflowExecutionID(best.user_attrs["formed.execution_id"]))
    assert execution is not None
    print(execution.info.id)
    print(execution.info.metadata.annotations["optuna"])
```

Provide `n_trials`, `timeout` in seconds, or both. They apply to the current
invocation. The search runs sequentially and supports both workflow executors.
Report intermediate values with an increasing integer `step`. A pruned
execution is canceled and Optuna continues with the next trial. A cached
step contributes its final result without replaying intermediate reports.
An execution error or a missing or non-finite objective stops the search.

## Inspect a checkpoint

Optuna updates a private SQLite database during the search. By default,
formed saves the study to the session cache once at the end of each
invocation. A failed objective also saves the failed trial before the error
propagates. Metrics are reported after each trial, including pruned trials.
If a progress callback raises an exception after a trial finishes, formed
tries to save any unpublished trials before propagating the reporting error.
A failure during this save is attached to the original error as a note.

For long searches, use `--checkpoint-interval 10` on the CLI or
`checkpoint_interval=10` in Python to save every ten trials as well.
Each save copies the full database. A 25-trial search with this interval
saves after trials 10, 20 and 25. Use `1` to save after every trial.
The interval starts over on resume and can change between invocations.

An interruption such as Ctrl+C leaves the last published checkpoint intact.
Trials since that save can still appear in MLflow, but resume only uses the
saved study. If the first invocation stops before its first save, resume
starts a new study. Each checkpoint contains two files.

| File | Contents |
| --- | --- |
| `summary.json` | A human-readable export of the CLI summary. Use `best_trial.execution_id` to find the best workflow execution. |
| `optuna.db` | An Optuna SQLite database with the study, trial parameters, states, objective values, intermediate reports and execution IDs. |

Resume, `state.restore()` and `state.summary` need only `optuna.db`.
A missing or edited `summary.json` has no effect on the study. The next
checkpoint writes a fresh export.

With the filesystem organizer above, look under
`.formed/sessions/quadratic-python/cache/<instance_id>/v2/<fingerprint>/`.
This link always points to the latest published checkpoint. Read both files
after the search stops. A failed write leaves the previous checkpoint
available. If recording a failed trial also raises, formed propagates the
original trial error with the recording error attached as an exception note.
In Python, reuse the organizer and search definition to inspect the checkpoint.

```python
session = organizer.get(session_id)
assert session is not None
state = session.cache[config]
print(state.summary["best_trial"])
for trial in state.restore().trials:
    print(trial.number, trial.state.name, trial.intermediate_values)
```

Both `state.restore()` and `optimize_workflow()` return independent in-memory
studies. Editing one leaves the checkpoint unchanged. To analyze the history
outside formed, copy `optuna.db` into a working directory and run this there.

```python
import optuna

study = optuna.load_study(study_name="quadratic-python", storage="sqlite:///optuna.db")
print(study.trials)
```

The study name is the session ID. Keep the original file when upgrading
Optuna in case the new version requires a database schema migration.

## Resume behavior

`OptimizationInfo.json()` returns a copy of the settings and workflow digest
captured when you built the cache key. If the entry file or search settings
change before the search starts, rebuild `OptimizationInfo`.

At the start of a search, formed validates the entry workflow against the
key and evaluates that snapshot with new parameters for every trial.
Editing the entry file during a search does not change the running study.
Relative imports still resolve from the
workflow directory. Keep imported files and external inputs stable during
the search.

Pass the same search definition when resuming. The session records the
settings, workflow file fingerprint and search fingerprint in
`session.info.metadata.annotations["optuna"]`. The search fingerprint must
match on resume, including the JSON types of categorical choices.
The optional `version` field
belongs to the search definition. Increment it and use a new session when
changing imported Jsonnet files, external inputs or step code.

The Optuna package version can change between runs. Optuna checks the
SQLite schema when it opens the checkpoint. If the schema is incompatible,
formed propagates the error and leaves the checkpoint intact. Any required
migration is a separate Optuna operation. Pin dependencies when you need
to reproduce the original sampler and pruner behavior.

A missing checkpoint triggers a warning and a fresh search within the session.
Previous execution records remain available. An interrupted trial is not
resumed mid-step.

Optuna continues from the recorded trials. The sampler and pruner are
constructed again from the search definition. Their Python objects and
random number generator state are never saved. The sequence of suggestions
can differ from an uninterrupted run. In particular, a fixed seed can make
`RandomSampler` repeat earlier suggestions after each restart.

## Track executions with MLflow

The CLI keeps `workflow.tags` from the settings file and adds `optuna` to
each execution. In Python you can pass `metadata=` to `optimize_workflow`,
for example `metadata=workflow.WorkflowExecutionMetadata(tags=settings.workflow.tags)`.
Each trial copies the supplied execution metadata and sets its own `optuna`
annotation. The original metadata stays unchanged.

Read the trial number from
`execution.info.metadata.annotations["optuna"]["trial"]["number"]` and the
sampled values from `execution.info.metadata.annotations["optuna"]["params"]`.
These include values that Jsonnet transforms or omits. The optimizer attaches
them before execution, so pruned executions also retain them.

With MLflow, compare the following parameters in the run table.

| Run | Parameter | Meaning |
| --- | --- | --- |
| Session | `annotations.optuna.objective.direction` | Optimization direction |
| Session | `annotations.optuna.search_space.x.high` | Upper bound of the search for `x` |
| Execution | `annotations.optuna.trial.number` | Trial number in the study |
| Execution | `annotations.optuna.resume_count` | Session opening, starting at zero |
| Execution | `annotations.optuna.params.x` | Value suggested by Optuna |
| Execution | `steps.evaluate.x` | Step input after Jsonnet evaluation |

The parent run records progress after every trial. Its MLflow step normally
matches the zero-based `trial_number`. If you resume from an older checkpoint,
MLflow keeps the interrupted run's progress and appends new points after it.
For example, after reporting trials 0 through 4 with only trial 0 saved,
the next point has MLflow step 5 and `trial_number` 1. Counts and the best
trial reflect the restored study plus new trials. If the resumed study has
no completed trials, `best_trial` and `best_value` report NaN until one completes.

Use `annotations.optuna.resume_count` to distinguish executions with the same
trial number. Match the run name to `trial.user_attrs["formed.execution_id"]`
to identify the execution in the saved study. Enable `log_execution_metrics`
to record final scores on child execution runs.

The MLflow organizer publishes the checkpoint in the parent run. Read the
`formed.workflow.cache.<fingerprint>` tag to find the current slot. For a
local file store, open `cache/<fingerprint>/<slot>/`. For a remote store,
download and extract `cache/<fingerprint>/<slot>.zip`. The two slots are
reused on successive saves. Only the tagged slot is a valid checkpoint.
Use a filesystem organizer with an MLflow callback to keep checkpoints
local while tracking the same run hierarchy.
