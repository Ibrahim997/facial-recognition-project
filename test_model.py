"""Frozen inference only. Run without arguments for the held-out LFW evaluation."""

import argparse
import csv
import json
from pathlib import Path

import torch
import numpy as np

from src.recognition.matching import load_encoder, cutoff
from src.recognition.vision import Vision, decode
from src.settings import OUT, save


def verify(model, cfg, files):
    vision = Vision(model, cfg)
    a, b = [vision.single(decode(Path(p).read_bytes())) for p in files]
    d = float(np.square(a - b).sum())
    limit = cfg["verification_threshold"]
    return dict(
        result="Same person" if d <= limit else "Different person", distance=d, threshold=limit
    )


def evaluate(model, cfg):
    from sklearn.metrics import (
        roc_auc_score,
        roc_curve,
        confusion_matrix,
        precision_recall_fscore_support,
    )
    from src.evaluation.gallery import episodes, summarize, SIZES
    from src.evaluation.metrics import distances
    from src.evaluation import plots
    from src.models.network import embed
    from src.data.faces import Faces

    data = Faces("test")
    z = embed(model, data.x)
    pairs, y = data.pairs()
    d = distances(z, pairs)
    t = cfg["verification_threshold"]
    pred = (d <= t).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    fpr, tpr, _ = roc_curve(y, -d)
    auc = float(roc_auc_score(y, -d))

    stats = dict(
        run=cfg["experiment"],
        pairs=len(y),
        verification_identities=len(data.multiple),
        threshold=t,
        accuracy=float((pred == y).mean()),
        auc=auc,
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        confusion_matrix=cm.tolist(),
        genuine_mean=float(d[y == 1].mean()),
        impostor_mean=float(d[y == 0].mean()),
        gallery={k: summarize(episodes(data, z, k), cutoff(cfg, k)) for k in SIZES},
    )
    save(OUT / "test.json", stats)

    with (OUT / "pairs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_a", "image_b", "same", "distance", "predicted_same"])
        for (i, j), label, dist, decision in zip(pairs, y, d, pred):
            writer.writerow(
                [Path(data.paths[i]).name, Path(data.paths[j]).name, label, dist, decision]
            )

    plots.verification(data, z, pairs, y, d, t, fpr, tpr, auc, cm)
    plots.exploration()
    plots.training()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", nargs=2, metavar=("IMAGE_A", "IMAGE_B"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    net, config = load_encoder()
    result = verify(net, config, args.verify) if args.verify else evaluate(net, config)
    print(json.dumps(result, indent=2))
