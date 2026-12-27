"""Ranking losses over a padded batch of candidate lists.

Every function takes `scores` [B, L], `gains` [B, L] and a boolean `mask` [B, L] and does not care
what produced the scores, so the feature MLP and the LLM reranker train with the same code.
"""
import torch
import torch.nn.functional as F

NEG = -1e9


def pointwise(scores, gains, mask, **_):
    """Binary cross-entropy on soft relevance targets."""
    return F.binary_cross_entropy_with_logits(scores[mask], gains[mask])


def listwise(scores, gains, mask, **_):
    """Softmax cross-entropy between the gain distribution and the score distribution (ListNet)."""
    target = gains * mask
    keep = target.sum(1) > 0
    target = target[keep] / target[keep].sum(1, keepdim=True)
    logp = F.log_softmax(scores.masked_fill(~mask, NEG)[keep], dim=1)
    return -(target * logp.masked_fill(~mask[keep], 0)).sum(1).mean()


def dpo(scores, gains, mask, ref_scores=None, beta=1.0, **_):
    """DPO where the policy picks one of two products with probability softmax(score).

    log pi(w > l) differences reduce to score differences, measured against the frozen reference.
    """
    margin = scores - (ref_scores if ref_scores is not None else 0)
    diff = margin[:, :, None] - margin[:, None, :]
    pair = (gains[:, :, None] > gains[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    per_list = (F.softplus(-beta * diff) * pair).sum((1, 2)) / pair.sum((1, 2)).clamp(min=1)
    return per_list[pair.any(2).any(1)].mean()


def plackett_luce_logp(scores, order, mask):
    """Log-probability of the permutations `order` [B, G, L] under a Plackett-Luce policy."""
    s = scores.masked_fill(~mask, NEG)[:, None].expand(-1, order.shape[1], -1).gather(2, order)
    m = mask[:, None].expand(-1, order.shape[1], -1).gather(2, order)
    tail = torch.logcumsumexp(s.flip(2), 2).flip(2)
    return ((s - tail) * m).sum(2)


def list_ndcg(order, gains, mask):
    disc = 1 / torch.log2(torch.arange(2, gains.shape[1] + 2, device=gains.device).float())
    g = gains * mask
    dcg = (g[:, None].expand(-1, order.shape[1], -1).gather(2, order) * disc).sum(2)
    ideal = (g.sort(1, descending=True).values * disc).sum(1, keepdim=True)
    return dcg / ideal.clamp(min=1e-9)


def grpo(scores, gains, mask, group=16, generator=None, **_):
    """Group-relative policy gradient with nDCG as the reward.

    Samples `group` rankings per query from the current policy and normalizes rewards inside the
    group. One on-policy step is taken per sample, so GRPO's probability ratio is 1 and its clip
    is never active; what remains is this gradient.
    """
    keep = (gains * mask).sum(1) > 0
    scores, gains, mask = scores[keep], gains[keep], mask[keep]
    with torch.no_grad():
        u = torch.rand(len(scores), group, scores.shape[1], generator=generator,
                       device=scores.device).clamp(1e-9, 1 - 1e-7)
        noisy = scores.masked_fill(~mask, NEG)[:, None] - torch.log(-torch.log(u))
        order = noisy.argsort(2, descending=True)
        r = list_ndcg(order, gains, mask)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
    return -(adv * plackett_luce_logp(scores, order, mask)).mean()


LOSSES = {"pointwise": pointwise, "listwise": listwise, "dpo": dpo, "grpo": grpo}
