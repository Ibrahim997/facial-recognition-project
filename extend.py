"""Longer run for the best active miner, selected using only validation AUC."""

import torch

from train import trial
from src.data.faces import Faces
from src.settings import OUT, read, save

if __name__ == "__main__":
    torch.set_num_threads(4)
    selection = read(OUT / "selection.json")
    trials = selection["trials"][:4]
    mode = max((r for r in trials if r["updates"]), key=lambda r: r["val_auc"])["mining"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trials.append(trial(mode, 0.0014, Faces("train"), Faces("validation"), 32, 64, device))
    selection["trials"] = trials
    selection["best"] = max(trials, key=lambda r: r["val_auc"])
    save(OUT / "selection.json", selection)
