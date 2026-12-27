import itertools

import numpy as np
import torch

from atlas_rs.esci import losses
from atlas_rs.esci.data import group_ptr, in_valid
from atlas_rs.esci.metrics import ndcg_per_query


def test_ndcg_perfect_reversed_and_undefined():
    gains = np.array([1, 0.1, 0, 0, 0])
    ptr = np.array([0, 3, 5])
    best = ndcg_per_query(np.array([3, 2, 1, 1, 0.0]), gains, ptr)
    assert best[0] == 1 and np.isnan(best[1])
    worst = ndcg_per_query(np.array([1, 2, 3, 1, 0.0]), gains, ptr)
    expected = (0.1 / np.log2(3) + 1 / 2) / (1 + 0.1 / np.log2(3))
    assert np.isclose(worst[0], expected)


def test_group_ptr_and_split_is_stable_under_case():
    assert group_ptr([5, 5, 7, 9, 9]).tolist() == [0, 2, 3, 5]
    assert all(in_valid(q) == in_valid(q.upper() + " ") for q in ("usb c cable", "red shoes", "tv"))


def test_plackett_luce_sums_to_one_and_ignores_padding():
    s = torch.tensor([[0.3, -1.0, 2.0, 99.0]])
    mask = torch.tensor([[True, True, True, False]])
    orders = torch.tensor([[list(p) + [3] for p in itertools.permutations(range(3))]])
    assert torch.isclose(losses.plackett_luce_logp(s, orders, mask).exp().sum(), torch.tensor(1.0))


def test_torch_and_numpy_ndcg_agree():
    s, g = torch.randn(4, 6), torch.rand(4, 6)
    mask = torch.ones(4, 6, dtype=torch.bool)
    a = losses.list_ndcg(s.argsort(1, descending=True)[:, None], g, mask)[:, 0].numpy()
    b = ndcg_per_query(s.numpy().ravel(), g.numpy().ravel(), np.arange(0, 25, 6))
    assert np.allclose(a, b, atol=1e-5)


def test_every_loss_learns_the_ideal_order_and_skips_padding():
    gains = torch.tensor([[0.0, 1.0, 0.1, 0.01, 1.0]])
    mask = torch.tensor([[True, True, True, True, False]])
    for name, fn in losses.LOSSES.items():
        torch.manual_seed(0)
        s = torch.zeros(1, 5, requires_grad=True)
        opt = torch.optim.Adam([s], 0.05)
        for _ in range(500):
            opt.zero_grad()
            fn(s, gains, mask, ref_scores=torch.zeros(1, 5)).backward()
            opt.step()
        assert s[0, :4].argmax() == 1, name
        assert s[0, 2] > s[0, 0], name
        assert s[0, 4] == 0, name


def test_grpo_gradient_matches_exact_policy_gradient():
    """Without group normalization the estimator must be the gradient of expected nDCG."""
    g = torch.tensor([[1.0, 0.0, 0.1]])
    m = torch.ones(1, 3, dtype=torch.bool)
    s = torch.tensor([[0.2, 0.5, -0.3]], requires_grad=True)
    orders = torch.tensor([[list(p) for p in itertools.permutations(range(3))]])
    r = losses.list_ndcg(orders, g, m)
    exact = torch.autograd.grad((losses.plackett_luce_logp(s, orders, m).exp() * r).sum(), s)[0]
    est = -torch.autograd.grad(losses.grpo(s, g, m, group=200_000), s)[0]
    assert torch.nn.functional.cosine_similarity(exact, est).item() > 0.999
