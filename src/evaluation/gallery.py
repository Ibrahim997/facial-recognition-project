import random

import numpy as np

from src.recognition.matching import centroid, nearest
from src.settings import SEED

SIZES = [1, 2, 5, 10, 20, 40]


def episodes(faces, z, size, repeats=30):
    """Two gallery photos and one held-out probe per known person."""
    rng = random.Random(SEED + size)
    pool = [k for k, v in faces.groups.items() if len(v) >= 3]
    known_dist, correct, unknown_dist = [], [], []

    for _ in range(repeats):
        people = rng.sample(pool, size)
        samples = [rng.sample(faces.groups[k], 3) for k in people]
        centers = np.stack([centroid(z[[a, b]]) for a, b, _ in samples])
        idx, dist = nearest(z[[q for _, _, q in samples]], centers)
        known_dist.extend(dist)
        correct.extend(idx == np.arange(size))

        strangers = rng.sample([k for k in faces.groups if k not in people], 50)
        probes = [rng.choice(faces.groups[k]) for k in strangers]
        unknown_dist.extend(nearest(z[probes], centers)[1])
    return np.array(known_dist), np.array(correct), np.array(unknown_dist)


def summarize(episode, t):
    known, correct, unknown = episode
    return dict(
        threshold=t,
        known_probes=len(known),
        unknown_probes=len(unknown),
        rank1=float(correct.mean()),
        correct_accept=float(((known <= t) & correct).mean()),
        wrong_name=float(((known <= t) & ~correct).mean()),
        known_rejected=float((known > t).mean()),
        unknown_accepted=float((unknown <= t).mean()),
    )
