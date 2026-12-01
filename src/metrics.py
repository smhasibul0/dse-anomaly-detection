"""Evaluation metrics for time-series anomaly detection (thesis Section 3.10).

All functions take boolean arrays of equal length: `pred` (flagged days) and `label`
(anomalous days). An event is a maximal run of consecutive labelled days; a predicted
segment is a maximal run of consecutive flagged days.

- point_f1:      plain point-wise F1, no adjustment.
- event_f1:      each event and each predicted segment counted once. Recall = share of
                 events hit by at least one flag. Precision = share of predicted segments
                 that overlap an event.
- pa_k_f1(K):    PA%K (Kim et al., 2022). If at least K% of an event's days are flagged,
                 all its days count as detected; then point-wise F1. K = 0 means one flag
                 is enough, which is the usual point adjustment (F1-PA, Xu et al., 2018).
                 K = 100 is the plain point-wise F1.
"""
import numpy as np


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (inclusive) of each run of True values."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _prf(tp: float, fp: float, fn: float) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def point_f1(pred, label) -> dict:
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    return _prf((pred & label).sum(), (pred & ~label).sum(), (~pred & label).sum())


def event_f1(pred, label) -> dict:
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    events, segs = runs(label), runs(pred)
    hit = sum(pred[a:b + 1].any() for a, b in events)
    good = sum(label[a:b + 1].any() for a, b in segs)
    out = _prf(good, len(segs) - good, 0)
    rec = hit / len(events) if events else 0.0
    p = out["precision"]
    return {"precision": p, "recall": rec, "f1": 2 * p * rec / (p + rec) if p + rec else 0.0,
            "events": len(events), "events_hit": int(hit), "segments": len(segs)}


def adjust(pred, label, k: float = 0.0) -> np.ndarray:
    """Point adjustment: mark a whole event detected if > k% of it is flagged (k=0: any flag)."""
    pred, label = np.asarray(pred, bool).copy(), np.asarray(label, bool)
    for a, b in runs(label):
        share = pred[a:b + 1].mean()
        if (k == 0 and share > 0) or (k > 0 and share * 100 >= k):
            pred[a:b + 1] = True
    return pred


def pa_k_f1(pred, label, k: float) -> dict:
    return point_f1(adjust(pred, label, k), label)


def pa_k_curve(pred, label, ks=range(0, 101, 10)) -> dict:
    """F1 at each K and the area under the F1-versus-K curve (trapezoid, K scaled to 0-1)."""
    ks = list(ks)
    f = [pa_k_f1(pred, label, k)["f1"] for k in ks]
    return {"k": ks, "f1": f, "auc": float(np.trapezoid(f, np.array(ks) / 100))}


def all_scores(pred, label) -> dict:
    curve = pa_k_curve(pred, label)
    return {
        "point_f1": point_f1(pred, label)["f1"],
        "event_f1": event_f1(pred, label)["f1"],
        "event_recall": event_f1(pred, label)["recall"],
        "event_precision": event_f1(pred, label)["precision"],
        "f1_pa": pa_k_f1(pred, label, 0)["f1"],
        "pa_k_auc": curve["auc"],
        "flags": int(np.asarray(pred, bool).sum()),
    }
