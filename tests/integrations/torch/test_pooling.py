import pytest
import torch

from formed.integrations.torch.utils import masked_pool


@pytest.mark.parametrize("width", [1, 2, 6])
def test_hierarchical_pooling(width: int) -> None:
    x = torch.tensor([[1.0, 9.0, 5.0, 2.0], [1.0, 3.0, 4.0, 7.0]], requires_grad=True)
    mask = torch.tensor([[True, False, True, True], [False, True, False, False]])
    pooled = masked_pool(x.unsqueeze(-1), mask=mask, pooling="hier", window_size=width)
    expected = torch.stack([row[m].unfold(0, min(width, int(m.sum())), 1).mean(-1).max() for row, m in zip(x, mask)])
    torch.testing.assert_close(pooled[:, 0], expected)
    torch.testing.assert_close(torch.autograd.grad(pooled.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])


def test_hierarchical_empty_mask() -> None:
    x = torch.ones(2, 4, 3)
    pooled = masked_pool(x, mask=torch.zeros(2, 4, dtype=torch.bool), pooling="hier", window_size=2)
    assert pooled.isnan().all()
