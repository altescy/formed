local workflow = import '../optuna_workflow.libsonnet';
local base = import '../toy_flax.jsonnet';
local params = std.parseJson(std.extVar('params'));

workflow(base, params.dropout, { type: 'optax:adam', learning_rate: params.learning_rate })
