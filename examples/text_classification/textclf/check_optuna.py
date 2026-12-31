"""Compare the saved summary, Optuna trial history and MLflow execution runs."""

import argparse

from formed.settings import load_formed_settings
from formed.workflow import WorkflowSessionID


def main() -> None:
    import mlflow

    from formed.integrations.optuna import OptimizationInfo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["torch", "flax"])
    parser.add_argument("session_id", type=WorkflowSessionID)
    args = parser.parse_args()

    organizer = load_formed_settings().workflow.organizer
    config = OptimizationInfo.from_jsonnet(f"configs/optuna_{args.backend}/search.jsonnet")
    session = organizer.get(args.session_id)
    if session is None or config not in session.cache:
        parser.error("No matching checkpoint. Check the session ID, tracking URI and search definition.")

    state = session.cache[config]
    summary = state.summary
    study = state.restore()
    (parent,) = mlflow.search_runs(
        search_all_experiments=True,
        filter_string=f"tags.formed.workflow.session.instance = '{session.info.instance_id}'",
        output_format="list",
    )
    children = mlflow.search_runs(
        experiment_ids=[parent.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}' AND tags.formed.workflow.run_type = 'execution'",
        output_format="list",
    )
    executions = {child.info.run_name for child in children}
    trials = study.trials
    if summary["session_id"] != args.session_id or summary["n_trials"] != len(trials):
        parser.error("summary.json and optuna.db disagree about the session or trial count.")
    ids = {t.user_attrs["formed.execution_id"] for t in trials}
    if len(ids) != len(trials) or ids != executions:
        parser.error("The checkpoint and MLflow child runs disagree. Check for interrupted or restarted trials.")

    for trial in trials:
        execution_id = trial.user_attrs["formed.execution_id"]
        history = " ".join(f"{step}={loss:.5f}" for step, loss in sorted(trial.intermediate_values.items()))
        print(f"#{trial.number} {trial.state.name:8} {execution_id}  val/loss {history}")

    best = summary["best_trial"]
    if best is not None:
        if best["execution_id"] != study.best_trial.user_attrs["formed.execution_id"]:
            parser.error("summary.json and optuna.db disagree about the best execution.")
        print(
            f"Best trial #{best['number']}  {best['execution_id']}  validation/loss={best['value']}  {best['params']}"
        )


if __name__ == "__main__":
    main()
