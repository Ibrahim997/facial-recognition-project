import hashlib

import numpy as np
import torch

from src.models.network import FaceEncoder
from src.settings import ART, read


def centroid(vectors):
    center = np.mean(vectors, axis=0)
    return center / max(np.linalg.norm(center), 1e-8)


def nearest(queries, centers):
    d = np.square(queries[:, None, :] - centers[None, :, :]).sum(-1)
    # Each row holds the distances from one query to the gallery.
    idx = d.argmin(1)
    return idx, d[np.arange(len(d)), idx]


def cutoff(config, size):
    levels = config["gallery_thresholds"]
    # Between calibrated sizes, use the next larger gallery.
    key = next((k for k in sorted(map(int, levels)) if k >= size), max(map(int, levels)))
    return levels[str(key)]


def load_encoder(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = read(ART / "config.json")
    if hashlib.sha256((ART / "encoder.pt").read_bytes()).hexdigest() != cfg["weights_sha256"]:
        raise ValueError(
            "The checkpoint and configuration do not match. Restore both together."
        )

    encoder = FaceEncoder(**cfg["model"])
    encoder.load_state_dict(
        torch.load(ART / "encoder.pt", map_location="cpu", weights_only=True)
    )
    return encoder.to(device).eval(), cfg
