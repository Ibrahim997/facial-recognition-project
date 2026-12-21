import argparse
import random
import time

import numpy as np
import torch

from src.settings import ART, OUT, SEED, MARGIN, MODEL, save
from src.data.faces import Faces, loader
from src.models.network import FaceEncoder, embed
from src.training.mining import mine
from src.evaluation.metrics import validate


def trial(mode, lr, train, val, epochs, steps, device):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = FaceEncoder(**MODEL).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.05)
    pairs, y = val.pairs()
    run = f"{mode}-{lr:g}"
    rows, best, best_epoch = [], -1, 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t = time.perf_counter()
        model.train(mode != "easy")  # Keep batch statistics fixed for the easy baseline.
        total = violations = selected = active = updates = 0
        rate = opt.param_groups[0]["lr"]

        for a, p, n, labels, other in loader(train, epoch, steps=steps):
            # Each negative is already in the anchor batch, so encode it only once.
            assert torch.all(labels != other)
            x = torch.cat((a, p)).to(device, memory_format=torch.channels_last)
            flip = torch.rand(len(x), 1, 1, 1, device=device) < 0.5
            x = torch.where(flip, x.flip(3), x)

            with torch.set_grad_enabled(mode != "easy"):
                z = model(x)
                loss, frac, count, num = mine(z, labels.repeat(2).to(device), mode, MARGIN)
            violations += frac
            if loss is None:
                continue
            selected += count
            active += num
            total += loss.item() * count

            if num and mode != "easy":
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                updates += 1

        scores = validate(embed(model, val.x), pairs, y, MARGIN)
        row = dict(
            run=run,
            mining=mode,
            epoch=epoch,
            lr=rate,
            train_loss=total / max(1, selected),
            active_pct=100 * active / max(1, selected),
            candidate_active_pct=100 * violations / steps,
            selected=selected,
            updates=updates,
            **scores,
            seconds=time.perf_counter() - t,
            elapsed=time.perf_counter() - start,
        )
        rows.append(row)
        print(
            run,
            epoch,
            {k: round(v, 4) for k, v in row.items() if isinstance(v, float)},
            flush=True,
        )

        if updates:
            schedule.step()
        if scores["val_auc"] > best:
            best, best_epoch = scores["val_auc"], epoch
            torch.save(
                dict(
                    state=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=schedule.state_dict(),
                    model=MODEL,
                    row=row,
                    seed=SEED,
                    planned_epochs=epochs,
                    steps=steps,
                    margin=MARGIN,
                ),
                ART / f"{run}.pt",
            )

        save(OUT / f"{run}.json", rows)
        if epoch - best_epoch >= 4:
            break
    return rows[best_epoch - 1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = Faces("train"), Faces("validation")
    print(device, len(train.labels), len(val.labels), flush=True)

    winners = []
    for mode, lr in [
        ("semi-hard", 0.002),
        ("hard", 0.002),
        ("easy", 0.002),
        ("semi-hard", 0.0007),
    ]:
        winners.append(trial(mode, lr, train, val, args.epochs, args.steps, device))
    best = max(winners, key=lambda r: r["val_auc"])
    save(
        OUT / "selection.json",
        dict(best=best, trials=winners, criterion="Highest validation ROC AUC"),
    )
    print("Selected", best)
