"""Build the image cache and freeze the identity split before training."""

import hashlib
import io
import random
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.settings import ART, DATA, OUT, PREPROCESS, SEED, save

URL = "https://www.kaggle.com/api/v1/datasets/download/jessicali9530/lfw-dataset"
DIGEST = "fff0f15b1f848f0d834f8df58ca2e3273bda21e37bd9a895acf66de60521ba10"


def archive():
    DATA.mkdir(exist_ok=True)
    path = DATA / "lfw.zip"
    file = path if path.exists() else path.with_suffix(".part")
    if not path.exists():
        print("Downloading LFW Deep-funneled from Kaggle...")
        with urllib.request.urlopen(URL, timeout=120) as response, file.open("wb") as f:
            shutil.copyfileobj(response, f)
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError(
                "Unexpected archive. Check for a sign-in page or a changed dataset version."
            )
    if file != path:
        file.replace(path)
    return path


def prepare():
    with zipfile.ZipFile(archive()) as z:
        paths = sorted(p for p in z.namelist() if p.lower().endswith(".jpg"))
        names = [Path(p).parent.name for p in paths]
        counts = Counter(names)
        assert (len(paths), len(counts)) == (13233, 5749)
        shapes = Counter()
        size = PREPROCESS["size"]
        faces = np.empty((len(paths), size, size, 3), dtype=np.uint8)
        for i, p in enumerate(paths):
            with Image.open(io.BytesIO(z.read(p))) as im:
                shapes[f"{im.width}x{im.height}"] += 1
                faces[i] = (
                    im.convert("RGB")
                    .crop(PREPROCESS["crop"])
                    .resize((size, size), Image.Resampling.BILINEAR)
                )
    rng = random.Random(SEED)
    # Split within photo-count bands so each group includes rare and common identities.
    splits = {s: [] for s in ["validation", "calibration", "test", "train"]}
    for lo, hi in [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 9999)]:
        group = sorted(n for n, k in counts.items() if lo <= k <= hi)
        rng.shuffle(group)
        cut = round(len(group) * 0.1)
        for i, key in enumerate(splits):
            splits[key].extend(group[i * cut : (i + 1) * cut if i < 3 else None])
    assert len(set(sum(splits.values(), []))) == sum(map(len, splits.values())) == len(counts)

    summary = {
        key: dict(
            people=len(v),
            images=sum(counts[n] for n in v),
            repeated=sum(counts[n] > 1 for n in v),
        )
        for key, v in splits.items()
    }
    save(ART / "splits.json", splits)
    save(ART / "identities.json", sorted(counts))
    save(
        OUT / "dataset.json",
        dict(
            source=URL,
            sha256=DIGEST,
            seed=SEED,
            sizes=shapes,
            images=len(paths),
            people=len(counts),
            singletons=sum(k == 1 for k in counts.values()),
            splits=summary,
            counts=counts,
        ),
    )

    indices = {n: i for i, n in enumerate(sorted(counts))}
    np.savez(DATA / "faces.npz", images=faces, labels=[indices[n] for n in names], paths=paths)
    print(shapes, summary)


if __name__ == "__main__":
    prepare()
