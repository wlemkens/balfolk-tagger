"""Does accuracy drop from too FEW SAMPLES or from the CLASSES themselves?

Hold the class set and test set fixed; cap training to k tracks/class and sweep k.
If macro-F1 rises with k, more samples per class would help (data-limited). Where it
plateaus tells you how many samples a class needs to reach its ceiling. Classes that
stay low even at high k are intrinsically confusable, not data-limited.

    python src/learning_curve.py --min-per-class 20
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from data import load_index, track_split
from features import track_features


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/tracks.csv")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--min-per-class", type=int, default=20, help="fixed class set")
    ap.add_argument("--caps", default="5,10,20,40,80,10000")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = load_index(args.index)
    counts = Counter(l for _, l in pairs)
    pairs = [(p, l) for p, l in pairs if counts[l] >= args.min_per_class]
    classes = sorted({l for _, l in pairs})
    print(f"Fixed class set: {len(classes)} classes (min-per-class {args.min_per_class})")

    tr, te = track_split(pairs, 0.2, args.seed)
    label = {p: l for p, l in pairs}
    print("Featurizing (from cache)...")
    feats = {}
    for p, _ in pairs:
        try:
            feats[p] = track_features(p, cache_dir=args.cache_dir)
        except Exception:
            pass

    # Fixed test matrix.
    Xte, yte, tid = [], [], []
    for p, _ in te:
        if p in feats:
            Xte.append(feats[p]); yte += [label[p]] * len(feats[p]); tid += [p] * len(feats[p])
    Xte = np.concatenate(Xte); yte = np.array(yte); tid = np.array(tid)

    by_class = defaultdict(list)
    for p, l in tr:
        if p in feats:
            by_class[l].append(p)

    rng = np.random.default_rng(args.seed)
    print(f"\n{'cap/cls':>7} {'avg train/cls':>13} {'macroF1':>8} {'accuracy':>9}")
    print("-" * 42)
    for cap in [int(x) for x in args.caps.split(",")]:
        Xtr, ytr, ntr = [], [], []
        for l, paths in by_class.items():
            paths = list(paths)
            rng.shuffle(paths)
            chosen = paths[:cap]
            ntr.append(len(chosen))
            for p in chosen:
                Xtr.append(feats[p]); ytr += [l] * len(feats[p])
        Xtr = np.concatenate(Xtr); ytr = np.array(ytr)
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(scaler.transform(Xtr), ytr)
        probs = clf.predict_proba(scaler.transform(Xte))
        uniq = np.unique(tid)
        tp = np.stack([probs[tid == t].mean(0) for t in uniq])
        y_true = np.array([yte[tid == t][0] for t in uniq])
        y_pred = clf.classes_[tp.argmax(1)]
        print(f"{cap if cap < 9999 else 'all':>7} {np.mean(ntr):>13.1f} "
              f"{f1_score(y_true, y_pred, average='macro'):>8.3f} {accuracy_score(y_true, y_pred):>9.3f}")


if __name__ == "__main__":
    main()
