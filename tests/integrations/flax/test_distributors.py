import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from formed.integrations.flax import (
    BaseFlaxModel,
    DataParallelDistributor,
    DefaultFlaxTrainingEngine,
    FlaxTrainer,
    SingleDeviceDistributor,
)


def test_gather_preserves_custom_unreplicate() -> None:
    class LegacyDistributor(SingleDeviceDistributor):
        def unreplicate(self, inputs):
            return jax.tree_util.tree_map(lambda x: x[0], inputs)

    outputs = {"predictions": jnp.array([[1, 2, 3]]), "loss": jnp.array([0.5])}
    gathered = LegacyDistributor().gather(outputs)
    np.testing.assert_array_equal(gathered["predictions"], [1, 2, 3])
    assert gathered["loss"].shape == ()
    assert gathered["loss"] == 0.5


@pytest.mark.parametrize("num_devices", [0, -1, jax.local_device_count() + 1])
def test_reject_invalid_device_count(num_devices: int) -> None:
    with pytest.raises(ValueError, match="num_devices"):
        DataParallelDistributor(num_devices=num_devices)


def test_training_on_one_selected_device_preserves_state_shapes() -> None:
    # CI also runs this on a host with two logical CPU devices.
    class Model(BaseFlaxModel[jax.Array, dict[str, jax.Array]]):
        def __init__(self) -> None:
            self.weight = nnx.Param(jnp.ones((1,)))

        def __call__(self, inputs: jax.Array, params: None = None) -> dict[str, jax.Array]:
            predictions = inputs * self.weight[...]
            return {"predictions": predictions, "loss": predictions.mean()}

    trainer = FlaxTrainer(
        train_dataloader=lambda data: data,
        distributor=DataParallelDistributor(num_devices=1),
        engine=DefaultFlaxTrainingEngine(optimizer=optax.sgd(0.1)),
        max_epochs=1,
    )
    state = trainer.train(Model(), [jnp.ones(4), jnp.ones(4)], rngs=nnx.Rngs(0))
    assert jnp.shape(state.step) == ()
    assert int(state.step) == 2
    model = nnx.merge(state.graphdef, state.params, *state.additional_states)
    assert model.weight[...].shape == (1,)
    np.testing.assert_allclose(model.weight[...], [0.8])
