from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
ART = ROOT / 'artifacts'
OUT = ROOT / 'results'
SEED = 2026
PREPROCESS = dict(size=40, crop=[65, 67, 185, 187], mode="RGB", scale=127.5,
                  standardize="per image, shared across channels, std floor 0.1")
MODEL = dict(dim=128, dropout=0.1)
MARGIN = 0.2


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))
