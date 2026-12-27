"""Calibrate only after validation has selected the weights."""

import hashlib

import torch
import numpy as np

from src.data.faces import Faces
from src.evaluation.metrics import distances, threshold
from src.evaluation.gallery import SIZES, episodes, summarize
from src.models.network import FaceEncoder, embed
from src.settings import ART, OUT, MODEL, PREPROCESS, SEED, MARGIN, save, read


def calibrate():
    torch.set_num_threads(4)
    best = read(OUT / "selection.json")["best"]
    checkpoint = torch.load(ART / (best["run"] + ".pt"), map_location="cpu", weights_only=True)
    model = FaceEncoder(**MODEL)
    model.load_state_dict(checkpoint["state"])
    torch.save(model.state_dict(), ART / "encoder.pt")

    data = Faces("calibration")
    z = embed(model, data.x)
    pairs, y = data.pairs()
    d = distances(z, pairs)
    t = threshold(y, d)

    levels, stats = {}, {}
    for size in SIZES:
        ep = episodes(data, z, size)
        # Set the cutoff just below the first stranger distance beyond the 10% limit.
        unknown = np.sort(ep[2])
        limit = float(np.nextafter(unknown[int(0.1 * len(unknown))], np.float32(-np.inf)))
        levels[str(size)] = limit
        stats[size] = summarize(ep, limit)

    save(
        OUT / "calibration.json",
        dict(
            verification_threshold=t,
            balanced_accuracy=float(((d <= t) == y).mean()),
            pairs=len(d),
            gallery=stats,
        ),
    )

    cfg = dict(
        model=MODEL,
        preprocessing=PREPROCESS,
        seed=SEED,
        margin=MARGIN,
        distance="squared L2",
        verification_threshold=t,
        gallery_thresholds=levels,
        experiment=best["run"],
        epoch=best["epoch"],
        parameters=sum(p.numel() for p in model.parameters()),
        weights_sha256=hashlib.sha256((ART / "encoder.pt").read_bytes()).hexdigest(),
    )
    save(ART / "config.json", cfg)
    print(cfg)


if __name__ == "__main__":
    calibrate()
