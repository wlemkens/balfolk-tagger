"""Album/artist leakage check: does the score survive when no artist is shared between
train and test? Compares a random track-split vs a group-by-artist split, same MERT
features and same LogisticRegression head — so the only variable is the split.

If grouped ≈ random, the model recognizes dances (not production style). If grouped is
much lower, the random-split score was inflated by artist/style leakage.

    python src/leakage_check.py --min-per-class 5
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from data import load_index, track_split
from features import track_features


def _artist(path: str) -> str:
    parts = path.split("/")
    for marker in ("workshop-source-data", "balfolk-source-data"):
        if marker in parts:
            i = parts.index(marker)
            if i + 1 < len(parts):
                return parts[i + 1]
    return path  # fallback: unique -> its own group


def _clip_mat(tracks, keep_paths):
    X, y, tid = [], [], []
    for p, l, f in tracks:
        if p in keep_paths:
            X.append(f); y.extend([l] * len(f)); tid.extend([p] * len(f))
    return np.concatenate(X), np.array(y), np.array(tid)


def _eval(tracks, train_paths, test_paths):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler
    Xtr, ytr, _ = _clip_mat(tracks, train_paths)
    Xte, yte, tid = _clip_mat(tracks, test_paths)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    probs = clf.predict_proba(sc.transform(Xte))
    uniq = np.unique(tid)
    tp = np.stack([probs[tid == t].mean(0) for t in uniq])
    yt = np.array([yte[tid == t][0] for t in uniq])
    yp = clf.classes_[tp.argmax(1)]
    return f1_score(yt, yp, average="macro"), accuracy_score(yt, yp)


def main():
    from sklearn.model_selection import StratifiedGroupKFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/tracks.csv")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--backbone", default="mert")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = load_index(args.index)
    counts = Counter(l for _, l in pairs)
    pairs = [(p, l) for p, l in pairs if counts[l] >= args.min_per_class]
    print(f"{len(pairs)} tracks, {len(set(l for _, l in pairs))} classes, "
          f"{len(set(_artist(p) for p, _ in pairs))} artists")

    print("Featurizing (from cache)...")
    tracks = []
    for p, l in pairs:
        try:
            tracks.append((p, l, track_features(p, cache_dir=args.cache_dir, backbone=args.backbone)))
        except Exception:
            pass
    kept = {p for p, _, _ in tracks}

    # Random track split (what the 0.766 used).
    tr, te = track_split([(p, l) for p, l, _ in tracks], 0.2, args.seed)
    rand_test = {p for p, _ in te} & kept
    rand_train = {p for p, _ in tr} & kept
    # leakage magnitude: test artists also present in train
    tr_art = {_artist(p) for p in rand_train}
    shared = sum(1 for p in rand_test if _artist(p) in tr_art)
    print(f"random split: {len(rand_test)} test tracks, {shared} "
          f"({shared/max(1,len(rand_test)):.0%}) have their artist ALSO in train")
    f1r, accr = _eval(tracks, rand_train, rand_test)

    # Group-by-artist split (no artist in both sides).
    paths = [p for p, _, _ in tracks]
    y = [l for _, l, _ in tracks]
    g = [_artist(p) for p in paths]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    tr_idx, te_idx = next(iter(sgkf.split(paths, y, g)))
    gtrain = {paths[i] for i in tr_idx}
    gtest = {paths[i] for i in te_idx}
    overlap = {_artist(p) for p in gtrain} & {_artist(p) for p in gtest}
    print(f"grouped split: {len(gtest)} test tracks, shared artists = {len(overlap)} (should be 0)")
    f1g, accg = _eval(tracks, gtrain, gtest)

    print(f"\n{'split':<22}{'macroF1':>9}{'accuracy':>10}")
    print(f"{'random track':<22}{f1r:>9.3f}{accr:>10.3f}")
    print(f"{'group-by-artist':<22}{f1g:>9.3f}{accg:>10.3f}")
    print(f"\ndrop from leakage: macroF1 {f1r-f1g:+.3f}, acc {accr-accg:+.3f}")


if __name__ == "__main__":
    main()
