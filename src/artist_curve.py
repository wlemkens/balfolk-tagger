"""Honest learning curve: how does group-by-artist accuracy depend on the number of
distinct ARTISTS per dance in training? Fixed held-out test (artists disjoint from train);
cap the training artists-per-class at k (keeping all their tracks) and sweep k.

Shows how many artists a dance needs before it plateaus. MERT+rhythm features, from cache.

    python src/artist_curve.py --min-per-class 5
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from data import artist_of, load_index
from features import track_features


def _mat(items):
    X, y, tid = [], [], []
    for p, l, f in items:
        X.append(f); y.extend([l] * len(f)); tid.extend([p] * len(f))
    return np.concatenate(X), np.array(y), np.array(tid)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/tracks.csv")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--caps", default="1,2,3,5,8,12,20,9999")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = load_index(args.index)
    counts = Counter(l for _, l in pairs)
    pairs = [(p, l) for p, l in pairs if counts[l] >= args.min_per_class]

    print("Loading MERT features (from cache)...")
    tracks = []
    for p, l in pairs:
        try:
            tracks.append((p, l, track_features(p, cache_dir=args.cache_dir, backbone="mert")))
        except Exception:
            pass

    # Fixed group-by-artist test set (artists disjoint from train pool).
    paths = [p for p, _, _ in tracks]
    y = [l for _, l, _ in tracks]
    g = [artist_of(p) for p in paths]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    tr_idx, te_idx = next(iter(sgkf.split(paths, y, g)))
    train_pool = [tracks[i] for i in tr_idx]
    test = [tracks[i] for i in te_idx]
    Xte, yte, tid = _mat(test)

    # Train pool grouped by (class -> artist -> [items]).
    by_cls_art = defaultdict(lambda: defaultdict(list))
    for p, l, f in train_pool:
        by_cls_art[l][artist_of(p)].append((p, l, f))
    rng = np.random.default_rng(args.seed)

    print(f"\n{'artists/class cap':>17}{'avg artists':>13}{'train trk':>11}{'macroF1':>9}{'accuracy':>10}")
    print("-" * 60)
    for cap in [int(x) for x in args.caps.split(",")]:
        chosen, n_art = [], []
        for cls, arts in by_cls_art.items():
            names = list(arts)
            rng.shuffle(names)
            keep = names[:cap]
            n_art.append(len(keep))
            for a in keep:
                chosen.extend(arts[a])
        Xtr, ytr, _ = _mat(chosen)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        probs = clf.predict_proba(sc.transform(Xte))
        uniq = np.unique(tid)
        tp = np.stack([probs[tid == t].mean(0) for t in uniq])
        yt = np.array([yte[tid == t][0] for t in uniq])
        yp = clf.classes_[tp.argmax(1)]
        label = "all" if cap > 999 else str(cap)
        print(f"{label:>17}{np.mean(n_art):>13.1f}{len(chosen):>11}"
              f"{f1_score(yt,yp,average='macro'):>9.3f}{accuracy_score(yt,yp):>10.3f}")


if __name__ == "__main__":
    main()
