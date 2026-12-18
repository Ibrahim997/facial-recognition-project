import itertools
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.settings import ART, DATA, SEED, read
from src.models.network import pixels


class Faces:
    def __init__(self, split):
        self.names = read(ART / "identities.json")
        people = set(read(ART / "splits.json")[split])

        with np.load(DATA / "faces.npz") as d:
            mask = np.isin(d["labels"], [i for i, n in enumerate(self.names) if n in people])
            self.labels = d["labels"][mask]
            self.paths = d["paths"][mask]
            self.images = d["images"][mask]

        self.x = pixels(torch.from_numpy(self.images))

        self.groups = {}
        for i, y in enumerate(self.labels):
            self.groups.setdefault(int(y), []).append(i)
        self.multiple = [k for k, v in self.groups.items() if len(v) > 1]

    def pairs(self, cap=10):
        # Limit pairs per person so frequent identities do not dominate the ROC.
        rng = random.Random(SEED)
        same, diff = [], []
        for k in self.multiple:
            group = self.groups[k]
            combos = list(itertools.combinations(group, 2))
            for i, j in rng.sample(combos, min(cap, len(combos))):
                other = rng.choice(self.multiple)
                while other == k:
                    other = rng.choice(self.multiple)
                same.append((i, j))
                diff.append((i, rng.choice(self.groups[other])))
        # Validation pairs the two halves by their shared anchor.
        return np.array(same + diff), np.repeat([1, 0], len(same))


class Triplets(Dataset):
    """The sampler supplies two distinct photos per identity and a valid negative."""

    def __init__(self, faces):
        self.faces = faces

    def __len__(self):
        return len(self.faces.labels)

    def __getitem__(self, indices):
        a, p, n = indices
        x = self.faces.x
        return x[a], x[p], x[n], self.faces.labels[a], self.faces.labels[n]


class BalancedBatches:
    def __init__(self, faces, people, steps, seed):
        self.faces, self.people, self.steps, self.seed = faces, people, steps, seed

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = random.Random(self.seed)
        for _ in range(self.steps):
            people = rng.sample(self.faces.multiple, self.people)
            pairs = [rng.sample(self.faces.groups[k], 2) for k in people]
            yield [(a, p, pairs[(i + 1) % len(pairs)][0]) for i, (a, p) in enumerate(pairs)]


def loader(faces, epoch, people=32, steps=64):
    sampler = BalancedBatches(faces, people, steps, SEED + epoch)
    return DataLoader(Triplets(faces), batch_sampler=sampler)
