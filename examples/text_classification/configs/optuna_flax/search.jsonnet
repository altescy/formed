{
  workflow: 'workflow.jsonnet',
  search_space: {
    learning_rate: { type: 'float', low: 1e-4, high: 0.05, log: true },
    dropout: { type: 'float', low: 0.0, high: 0.5 },
  },
  // Sample four trials at random, then use their results to guide the search.
  sampler: { type: 'tpe', n_startup_trials: 4 },
  objective: { step: 'validation', metric: 'loss', direction: 'minimize' },
  pruning: {
    step: 'model',
    metric: 'val/loss',
    // Wait for five completed trials and three epochs (32 batches each).
    pruner: { type: 'median', n_startup_trials: 5, n_warmup_steps: 96 },
  },
}
