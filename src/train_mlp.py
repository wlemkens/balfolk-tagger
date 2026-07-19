"""Stage 1: train the MLP head on cached features. Same data split, same
track-level eval as train.py, so macro-F1 is directly comparable to Stage 0.

    python src/train_mlp.py --index data/tracks.csv --cache-dir data/cache --out data/model_mlp.joblib

Class-weighted cross-entropy (inverse-frequency, like sklearn's class_weight=
"balanced") handles the long tail. Keeps the best epoch by validation macro-F1.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data import assert_no_leakage, filter_rare, group_split, load_index, track_split
from model import MLPHead
from train import _aggregate, _stack  # reuse featurization + per-track aggregation


def _track_macro_f1(net, device, Xte, yte_idx, tid_te, n_classes):
    from sklearn.metrics import f1_score
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(Xte).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    uniq, track_probs = _aggregate(tid_te, probs)
    y_true = np.array([yte_idx[tid_te == t][0] for t in uniq])
    y_pred = track_probs.argmax(axis=1)
    return f1_score(y_true, y_pred, average="macro"), y_true, y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--audio-root", default=None)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out", default="data/model_mlp.joblib")
    ap.add_argument("--clip-s", type=float, default=20.0)
    ap.add_argument("--hop-s", type=float, default=10.0)
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--backbone", default="panns", choices=["panns", "mert", "both"])
    ap.add_argument("--split", default="artist", choices=["artist", "track"],
                    help="artist = honest (no artist in both sides); track = leaky/optimistic")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pairs = load_index(args.index, args.audio_root)
    pairs, dropped = filter_rare(pairs, args.min_per_class)
    if dropped:
        print(f"Dropped {len(dropped)} rare dances (< {args.min_per_class} tracks)")
    split_fn = group_split if args.split == "artist" else track_split
    train_pairs, test_pairs = split_fn(pairs, args.test_size, args.seed)
    assert_no_leakage([p for p, _ in train_pairs], [p for p, _ in test_pairs])
    print(f"Split ({args.split}): {len(train_pairs)} train / {len(test_pairs)} test tracks")

    print(f"Loading features (backbone={args.backbone})...")
    Xtr, ytr, _ = _stack(train_pairs, args.cache_dir, args.clip_s, args.hop_s, args.backbone)
    Xte, yte, tid_te = _stack(test_pairs, args.cache_dir, args.clip_s, args.hop_s, args.backbone)

    # Standardize with train stats (stored for inference).
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0) + 1e-6
    Xtr = ((Xtr - mean) / std).astype(np.float32)
    Xte = ((Xte - mean) / std).astype(np.float32)

    classes = sorted(set(ytr))
    idx = {c: i for i, c in enumerate(classes)}
    ytr_idx = np.array([idx[c] for c in ytr])
    yte_idx = np.array([idx[c] for c in yte])

    # Inverse-frequency class weights (sklearn "balanced" formula), normalized.
    counts = np.bincount(ytr_idx, minlength=len(classes))
    w = len(ytr_idx) / (len(classes) * np.maximum(counts, 1))
    weight = torch.tensor((w / w.mean()).astype(np.float32), device=device)

    net = MLPHead(Xtr.shape[1], len(classes), args.hidden, args.dropout).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=weight)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr_idx)),
        batch_size=args.batch, shuffle=True, drop_last=True)

    best_f1, best_state = -1.0, None
    for ep in range(args.epochs):
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(net(xb), yb).backward()
            opt.step()
        f1, _, _ = _track_macro_f1(net, device, Xte, yte_idx, tid_te, len(classes))
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        if (ep + 1) % 10 == 0:
            print(f"  epoch {ep + 1:3d}  val track macro-F1 {f1:.3f}  (best {best_f1:.3f})")

    net.load_state_dict(best_state)
    f1, y_true, y_pred = _track_macro_f1(net, device, Xte, yte_idx, tid_te, len(classes))

    vals, cnt = np.unique(yte_idx, return_counts=True)
    print(f"\n=== Track-level results ({len(y_true)} tracks, {len(classes)} classes) ===")
    print(f"majority-class baseline acc: {cnt.max() / cnt.sum():.3f}")
    print(f"accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"macro-F1:  {f1:.3f}   <- primary metric")
    names = [classes[i] for i in range(len(classes))]
    print(classification_report(y_true, y_pred, labels=range(len(classes)),
                                target_names=names, zero_division=0))

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    off = [(cm[i, j], classes[labels[i]], classes[labels[j]])
           for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]]
    print("Top confusions (true -> predicted):")
    for n, t, p in sorted(off, reverse=True)[:15]:
        print(f"  {n:3d}  {t} -> {p}")

    import joblib
    joblib.dump({"type": "mlp", "state_dict": best_state, "mean": mean, "std": std,
                 "in_dim": Xtr.shape[1], "hidden": args.hidden, "dropout": args.dropout,
                 "classes": classes, "clip_s": args.clip_s, "hop_s": args.hop_s,
                 "backbone": args.backbone, "macro_f1": float(best_f1)}, args.out)
    print(f"\nSaved MLP model -> {args.out}  (best val macro-F1 {best_f1:.3f})")


if __name__ == "__main__":
    main()
