local workflow = import '../optuna_workflow.libsonnet';
local base = import '../toy_torch.jsonnet';
local params = std.parseJson(std.extVar('params'));

workflow(base, params.dropout, { type: 'torch.optim:Adam', lr: params.learning_rate })
