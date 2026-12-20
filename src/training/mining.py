import torch


def categories(ap, an, margin):
    return {
        "easy": an >= ap + margin,
        "semi-hard": (ap < an) & (an < ap + margin),
        "hard": an <= ap,
    }


def triplet_loss(ap, an, margin):
    return (ap - an + margin).clamp_min(0).mean()


def mine(z, labels, mode, margin):
    # Try both photos as anchors and ignore self-pairs.
    d = (z[:, None, :] - z[None, :, :]).square().sum(-1)
    match = labels[:, None] == labels[None, :]
    a, p = torch.where(match & ~torch.eye(len(z), device=z.device, dtype=torch.bool))
    ap = d[a, p, None]
    an = d[a]
    negative = ~match[a]
    eligible = categories(ap, an, margin)[mode] & negative

    closest = an.masked_fill(~eligible, torch.inf).min(dim=1).values
    valid = closest.isfinite()
    # Count violations across all negatives, including those the miner skipped.
    active = ((an < ap + margin) & negative).sum() / negative.sum()
    if not valid.any():
        return None, active.item(), 0, 0

    pos, neg = ap[valid, 0], closest[valid]
    loss = triplet_loss(pos, neg, margin)
    return loss, active.item(), len(pos), int((pos + margin > neg).sum())
