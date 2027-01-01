local toy = (import '../toy_torch.jsonnet').steps;
local params = std.parseJson(std.extVar('params'));
local ref(name) = { type: 'ref', ref: name };

{
  steps: {
    train_dataset: toy.train_dataset { num_examples: 1024 },
    val_dataset: toy.val_dataset { num_examples: 256 },
    datamodule: toy.datamodule,

    model: {
      type: 'torch::train',
      model: toy.model.model { dropout: params.dropout },
      train_dataset: ref('train_dataset'),
      val_dataset: ref('val_dataset'),
      trainer: {
        batch_to_inputs: toy.model.trainer.batch_to_inputs,
        train_dataloader: toy.model.trainer.train_dataloader,
        val_dataloader: toy.model.trainer.val_dataloader,
        engine: {
          type: 'default',
          optimizer: { type: 'torch.optim:Adam', lr: params.learning_rate },
        },
        max_epochs: 5,
        logging_strategy: 'epoch',
        logging_interval: 1,
        logging_first_step: false,
        eval_strategy: 'epoch',
        // Report val/loss each epoch so Optuna can prune the trial.
        callbacks: [{ type: 'evaluation', evaluator: toy.test_metrics.evaluator }],
      },
    },

    // Score the trained model on the validation split, keeping the test split unseen.
    validation: {
      type: 'torch::evaluate',
      batch_to_inputs: toy.model.trainer.batch_to_inputs,
      model: ref('model'),
      dataset: ref('val_dataset'),
      evaluator: toy.test_metrics.evaluator,
      dataloader: toy.test_metrics.dataloader,
      random_seed: 0,
    },
  },
}
