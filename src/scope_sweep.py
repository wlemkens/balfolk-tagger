"""Sweep the min-per-class threshold to trade off accuracy vs coverage.

Higher threshold -> drop rarer dances -> fewer classes but higher accuracy, and fewer
tracks are classifiable. Features are loaded once from cache; a fast LogisticRegression
head is refit per threshold (the deployable MLP scores a hair higher, but the frontier
shape is what we're after).

    python src/scope_sweep.py --index data/tracks.csv --cache-dir data/cache
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from data import track_split
from features import track_features
from data import load_index


def _clip_matrix(kept, split_paths):
    """Rows = clips of tracks in split_paths. Returns X, y(labels), track_id."""
    X, y, tid = [], [], []
    for p, l, f in kept:
        if p in split_paths:
            X.append(f)
            y.extend([l] * len(f))
            tid.extend([p] * len(f))
    return np.concatenate(X), np.array(y), np.array(tid)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/tracks.csv")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--thresholds", default="5,10,15,20,30,40,50")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backbone", default="mert", choices=["panns", "mert", "both"])
    args = ap.parse_args()

    pairs = load_index(args.index)
    total_tagged = len(pairs)
    counts = Counter(l for _, l in pairs)

    print("Featurizing (from cache) ...")
    tracks = []  # (path, label, feats[n_clips, dim])
    for i, (p, l) in enumerate(pairs):
        if counts[l] < 5:  # 5 is the lowest threshold we sweep
            continue
        try:
            tracks.append((p, l, track_features(p, cache_dir=args.cache_dir, backbone=args.backbone)))
        except Exception:
            continue
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{total_tagged}")

    print(f"\n{'min/cls':>7} {'classes':>8} {'tracks':>7} {'coverage':>9} {'macroF1':>8} {'accuracy':>9}")
    print("-" * 52)
    for thr in [int(x) for x in args.thresholds.split(",")]:
        cnt = Counter(l for _, l, _ in tracks)
        kept = [(p, l, f) for (p, l, f) in tracks if cnt[l] >= thr]
        if not kept:
            continue
        kpairs = [(p, l) for p, l, _ in kept]
        tr, te = track_split(kpairs, args.test_size, args.seed)
        Xtr, ytr, _ = _clip_matrix(kept, {p for p, _ in tr})
        Xte, yte, tid = _clip_matrix(kept, {p for p, _ in te})

        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(scaler.transform(Xtr), ytr)
        probs = clf.predict_proba(scaler.transform(Xte))
        uniq = np.unique(tid)
        tp = np.stack([probs[tid == t].mean(0) for t in uniq])
        y_true = np.array([yte[tid == t][0] for t in uniq])
        y_pred = clf.classes_[tp.argmax(1)]

        n_classes = len(set(l for _, l, _ in kept))
        n_tracks = len(kept)
        cov = n_tracks / total_tagged
        f1 = f1_score(y_true, y_pred, average="macro")
        acc = accuracy_score(y_true, y_pred)
        print(f"{thr:>7} {n_classes:>8} {n_tracks:>7} {cov:>8.0%} {f1:>8.3f} {acc:>9.3f}")


if __name__ == "__main__":
    main()
