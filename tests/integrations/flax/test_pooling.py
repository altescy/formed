import jax
import jax.numpy as jnp
import numpy as np
import pytest

from formed.integrations.flax.utils import masked_pool


@pytest.mark.parametrize(("width", "expected"), [(1, 5.0), (2, 3.5), (6, 8 / 3)])
def test_hierarchical_pooling_under_jit(width: int, expected: float) -> None:
    x = jnp.array([[1.0, 9.0, 5.0, 2.0], [1.0, 3.0, 4.0, 7.0]])
    mask = jnp.array([[True, False, True, True], [False, True, False, False]])

    @jax.jit
    def pool(x, mask):
        return masked_pool(x[..., None], mask=mask, pooling="hier", window_size=width)

    np.testing.assert_allclose(pool(x, mask)[:, 0], [expected, 3.0])
    grads = jax.grad(lambda z: pool(z, mask).sum())(x)
    np.testing.assert_array_equal(grads[~mask], 0)
    np.testing.assert_allclose(grads.sum(axis=1), 1.0)
    assert jnp.isnan(pool(x, jnp.zeros_like(mask))).all()
