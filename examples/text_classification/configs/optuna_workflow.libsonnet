// Reuse the toy models and evaluators. Keep the test split out of the search.
function(base, dropout, optimizer)
  local steps = base.steps;
  local validation = { type: 'ref', ref: 'val_dataset' };
  {
    steps: {
      train_dataset: steps.train_dataset { num_examples: 256 },
      val_dataset: steps.val_dataset { num_examples: 64 },
      datamodule: steps.datamodule,
      model: steps.model {
        model+: { dropout: dropout },
        val_dataset: validation,
        trainer+: {
          engine: { type: 'default', optimizer: optimizer },
          max_epochs: 3,
          logging_strategy: 'epoch',
          logging_interval: 1,
          logging_first_step: false,
          eval_strategy: 'epoch',
          // Let the pruner decide whether to interrupt each trial.
          callbacks: [{ type: 'evaluation', evaluator: steps.test_metrics.evaluator }],
        },
      },
      validation: steps.test_metrics { dataset: validation },
    },
  }
