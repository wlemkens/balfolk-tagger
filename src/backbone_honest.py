"""Which representation generalizes to UNSEEN artists? Compares feature variants under one
group-by-artist split (no artist in both train/test), same LogisticRegression head. All
variants are sliced from the cached "both" features (PANNs 2048 | MERT 768 | rhythm 100),
so the split and clips are identical — the only variable is which block(s) are used.

    python src/backbone_honest.py --min-per-class 5
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from data import load_index
from features import track_features

D_PANNS, D_MERT = 2048, 768  # rhythm = the remainder


def _artist(path: str) -> str:
    parts = path.split("/")
    for marker in ("workshop-source-data", "balfolk-source-data"):
        if marker in parts and parts.index(marker) + 1 < len(parts):
            return parts[parts.index(marker) + 1]
    return path


VARIANTS = {
    "rhythm-only":        lambda f: f[:, D_PANNS + D_MERT:],
    "PANNs+rhythm":       lambda f: np.concatenate([f[:, :D_PANNS], f[:, D_PANNS + D_MERT:]], 1),
    "MERT+rhythm":        lambda f: np.concatenate([f[:, D_PANNS:D_PANNS + D_MERT], f[:, D_PANNS + D_MERT:]], 1),
    "PANNs+MERT+rhythm":  lambda f: f,
}


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/tracks.csv")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = load_index(args.index)
    counts = Counter(l for _, l in pairs)
    pairs = [(p, l) for p, l in pairs if counts[l] >= args.min_per_class]

    print("Loading cached 'both' features...")
    tracks = []  # (path, label, feats[n,2916])
    for p, l in pairs:
        try:
            tracks.append((p, l, track_features(p, cache_dir=args.cache_dir, backbone="both")))
        except Exception:
            pass
    paths = [p for p, _, _ in tracks]
    y = [l for _, l, _ in tracks]
    g = [_artist(p) for p in paths]
    print(f"{len(tracks)} tracks, {len(set(y))} classes, {len(set(g))} artists")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    folds = list(sgkf.split(paths, y, g))  # 5 grouped folds, reused across all variants

    print(f"\n{'variant':<20}{'dims':>6}{'macroF1 (mean±sd)':>20}{'accuracy (mean±sd)':>22}")
    print("-" * 68)
    for name, sl in VARIANTS.items():
        f1s, accs = [], []
        for tr_idx, te_idx in folds:
            train_i, test_i = set(tr_idx), set(te_idx)
            Xtr, ytr, Xte, yte, tid = [], [], [], [], []
            for i, (p, l, f) in enumerate(tracks):
                fv = sl(f)
                if i in train_i:
                    Xtr.append(fv); ytr += [l] * len(fv)
                elif i in test_i:
                    Xte.append(fv); yte += [l] * len(fv); tid += [p] * len(fv)
            Xtr, Xte = np.concatenate(Xtr), np.concatenate(Xte)
            ytr, yte, tid = np.array(ytr), np.array(yte), np.array(tid)
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
            probs = clf.predict_proba(sc.transform(Xte))
            uniq = np.unique(tid)
            tp = np.stack([probs[tid == t].mean(0) for t in uniq])
            yt = np.array([yte[tid == t][0] for t in uniq])
            yp = clf.classes_[tp.argmax(1)]
            f1s.append(f1_score(yt, yp, average="macro")); accs.append(accuracy_score(yt, yp))
        dims = sl(tracks[0][2]).shape[1]
        print(f"{name:<20}{dims:>6}{np.mean(f1s):>12.3f} ±{np.std(f1s):.3f}"
              f"{np.mean(accs):>14.3f} ±{np.std(accs):.3f}")


if __name__ == "__main__":
    main()
