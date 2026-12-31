function(workflow) {
  workflow: workflow,
  search_space: {
    learning_rate: { type: 'float', low: 1e-4, high: 0.05, log: true },
    dropout: { type: 'float', low: 0.0, high: 0.5 },
  },
  sampler: { type: 'random' },
  objective: { step: 'validation', metric: 'loss', direction: 'minimize' },
  pruning: {
    step: 'model',
    metric: 'val/loss',
    // Complete the first two trials before comparing later trials to them.
    pruner: { type: 'median', n_startup_trials: 2 },
  },
}
