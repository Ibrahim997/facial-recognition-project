import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def distances(z, pairs):
    a, b = pairs.T
    return np.square(z[a] - z[b]).sum(axis=1)


def validate(z, pairs, y, margin):
    d = distances(z, pairs)
    pos, neg = np.split(d, 2)
    return dict(
        val_auc=float(roc_auc_score(y, -d)),
        genuine=float(pos.mean()),
        impostor=float(neg.mean()),
        val_loss=float(np.maximum(0, pos - neg + margin).mean()),
    )


def threshold(y, d):
    # Smaller distances are stronger matches, so ROC uses the negative distance.
    fpr, tpr, t = roc_curve(y, -d, drop_intermediate=False)
    return float(-t[1 + np.argmax((tpr - fpr)[1:])])
