"""Stage 0 baseline: cached features -> LogisticRegression head, evaluated at the
TRACK level (clip probs averaged per track) with macro-F1 + a confusion matrix.

    python src/train.py --index data/tracks.csv --cache-dir data/cache --out model.joblib

`--index` is a CSV/JSON of (path,dance) or a directory laid out <root>/<dance>/*.mp3.
See data.load_index for the accepted formats.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from data import assert_no_leakage, filter_rare, load_index, track_split
from features import track_features


def _stack(pairs, cache_dir, clip_s, hop_s, backbone="panns"):
    """Compute per-clip features for a list of (path,label). Returns X, y, track_id."""
    X, y, tid = [], [], []
    for i, (path, label) in enumerate(pairs):
        try:
            feats = track_features(path, cache_dir=cache_dir, clip_s=clip_s, hop_s=hop_s,
                                   backbone=backbone)
        except Exception as e:  # a few unreadable files shouldn't kill a 4700-track run
            print(f"  skip {path}: {e}", file=sys.stderr)
            continue
        X.append(feats)
        y.extend([label] * len(feats))
        tid.extend([i] * len(feats))
        if (i + 1) % 100 == 0:
            print(f"  featurized {i + 1}/{len(pairs)} tracks")
    if not X:
        raise RuntimeError("No features computed — check paths in the index and that deps are installed.")
    return np.concatenate(X), np.array(y), np.array(tid)


def _aggregate(track_ids, probs):
    """Mean clip-probability per track -> (unique_track_ids, mean_probs)."""
    uniq = np.unique(track_ids)
    return uniq, np.stack([probs[track_ids == t].mean(axis=0) for t in uniq])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="CSV/JSON of (path,dance) or a dir of <dance>/*.mp3")
    ap.add_argument("--audio-root", default=None, help="base dir for relative paths in the index")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--clip-s", type=float, default=20.0)
    ap.add_argument("--hop-s", type=float, default=10.0)
    ap.add_argument("--min-per-class", type=int, default=5, help="drop dances with fewer tracks")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.preprocessing import StandardScaler

    pairs = load_index(args.index, args.audio_root)
    print(f"Loaded {len(pairs)} tracks across {len({l for _, l in pairs})} dances")
    pairs, dropped = filter_rare(pairs, args.min_per_class)
    if dropped:
        print(f"Dropped {len(dropped)} rare dances (< {args.min_per_class} tracks): {dropped}")

    train_pairs, test_pairs = track_split(pairs, args.test_size, args.seed)
    assert_no_leakage([p for p, _ in train_pairs], [p for p, _ in test_pairs])
    print(f"Split: {len(train_pairs)} train / {len(test_pairs)} test tracks")

    print("Featurizing train...")
    Xtr, ytr, _ = _stack(train_pairs, args.cache_dir, args.clip_s, args.hop_s)
    print("Featurizing test...")
    Xte, yte, tid_te = _stack(test_pairs, args.cache_dir, args.clip_s, args.hop_s)

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    print("Fitting LogisticRegression head...")
    clf.fit(scaler.transform(Xtr), ytr)

    # Track-level eval: average clip probabilities within each test track.
    probs = clf.predict_proba(scaler.transform(Xte))
    uniq, track_probs = _aggregate(tid_te, probs)
    y_true = np.array([yte[tid_te == t][0] for t in uniq])
    y_pred = clf.classes_[track_probs.argmax(axis=1)]

    # Baselines and headline metrics.
    vals, counts = np.unique(y_true, return_counts=True)
    majority = counts.max() / counts.sum()
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== Track-level results ({len(y_true)} tracks) ===")
    print(f"majority-class baseline acc: {majority:.3f}")
    print(f"accuracy:  {acc:.3f}")
    print(f"macro-F1:  {macro_f1:.3f}   <- primary metric (long tail)")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    # Top confusions — the key diagnostic (expect within-meter mix-ups like valse<->mazurka).
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    off = [(cm[i, j], labels[i], labels[j])
           for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]]
    print("\nTop confusions (true -> predicted):")
    for n, t, p in sorted(off, reverse=True)[:15]:
        print(f"  {n:3d}  {t} -> {p}")

    import joblib
    joblib.dump({"scaler": scaler, "clf": clf, "classes": list(clf.classes_),
                 "clip_s": args.clip_s, "hop_s": args.hop_s}, args.out)
    print(f"\nSaved model -> {args.out}")


if __name__ == "__main__":
    main()
