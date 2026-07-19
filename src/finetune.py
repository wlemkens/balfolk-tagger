"""Lever 1: fine-tune the PANNs backbone end-to-end (backbone + rhythm block -> MLP head).

Unlike train.py/train_mlp.py this reads RAW AUDIO (gradients flow into the backbone),
so it can't use the embedding cache and is much slower per step. Rhythm features are
still used (computed per clip). One random clip per track per epoch keeps it tractable.

Pause/resume is first-class:
  * checkpoints `latest.pt` every --ckpt-every steps (reboot-safe: lose <1 min of work)
  * --max-minutes budget -> saves and exits cleanly (self-pause after ~an hour)
  * SIGINT/SIGTERM -> saves and exits
  * --resume loads latest.pt and continues (works across a reboot)

  # first hour
  python src/finetune.py --index data/tracks.csv --out data/ft --max-minutes 60
  # later (even after reboot)
  python src/finetune.py --index data/tracks.csv --out data/ft --max-minutes 60 --resume
"""
from __future__ import annotations

import argparse
import os
import signal
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from audio import clip_start_times, load_clip, track_duration
from data import assert_no_leakage, filter_rare, load_index, track_split
from features import SR, _rhythm
from model import MLPHead

_stop = False  # flipped by signal handler -> checkpoint and exit at next safe point


def _on_signal(signum, frame):
    global _stop
    _stop = True


class ClipDataset(Dataset):
    """Random clip(s) per track. clips_per_track>1 makes an epoch see that many random clips
    per track (denser data, closer to the frozen head's all-clips training)."""

    def __init__(self, pairs, label_idx, clip_s, hop_s, seed, train, clips_per_track=1):
        self.pairs = pairs
        self.label_idx = label_idx
        self.clip_s, self.hop_s = clip_s, hop_s
        self.train = train
        self.cpt = clips_per_track if train else 1
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.pairs) * self.cpt

    def __getitem__(self, i):
        path, label = self.pairs[i // self.cpt]
        starts = clip_start_times(track_duration(path), self.clip_s, self.hop_s)
        j = self.rng.integers(len(starts)) if self.train else len(starts) // 2
        clip = load_clip(path, starts[j], self.clip_s, SR)  # decode only this clip
        rhy = _rhythm(clip).astype(np.float32)
        return torch.from_numpy(clip), torch.from_numpy(rhy), self.label_idx[label], i


class FineTuneNet(nn.Module):
    """PANNs backbone -> [emb || rhythm] -> ADAPTIVE input normalization (BatchNorm) -> MLPHead.

    The head is the SAME MLPHead as the frozen Stage-1 model, initialized from its weights;
    the input BatchNorm is initialized to reproduce that model's fixed standardization, so at
    init (backbone still pretrained) this net reproduces the 0.321 frozen model. Crucially the
    BatchNorm RE-NORMALIZES as the backbone drifts during fine-tuning — a fixed (x-mean)/std
    could not, which is what let a tiny embedding shift blow up the head (loss -> 25).
    `frozen` runs the backbone under no_grad (head-only warmup).
    """

    def __init__(self, backbone, mean, std, in_dim, n_classes, hidden=512, dropout=0.3,
                 head_state=None):
        super().__init__()
        self.backbone = backbone
        self.in_bn = nn.BatchNorm1d(in_dim)
        with torch.no_grad():  # init BN to reproduce the frozen model's fixed standardization
            self.in_bn.running_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
            self.in_bn.running_var.copy_(torch.as_tensor(std, dtype=torch.float32) ** 2)
            self.in_bn.weight.fill_(1.0)
            self.in_bn.bias.zero_()
        self.head = MLPHead(in_dim, n_classes, hidden, dropout)
        if head_state is not None:
            self.head.load_state_dict(head_state)
        self.frozen = False

    def set_frozen(self, frozen: bool):
        self.frozen = frozen
        for p in self.backbone.parameters():
            p.requires_grad = not frozen

    def train_modes(self):
        """Head + input BN in train mode; backbone always eval (its BN running stats stay fixed;
        batch=16 is too small to re-estimate them)."""
        self.head.train()
        self.in_bn.train()
        self.backbone.eval()

    def forward(self, wav, rhy):
        if self.frozen:
            with torch.no_grad():
                emb = self.backbone(wav)["embedding"]
        else:
            emb = self.backbone(wav)["embedding"]
        x = self.in_bn(torch.cat([emb, rhy], dim=1))
        return self.head(x)


_VAL_CACHE = None  # decoded val inputs, built once per process (val set is fixed)


def _build_val_cache(val_pairs, label_idx, clip_s, hop_s, max_clips):
    """Decode each val track once -> (clips f16, rhythm f32, label). ~17 min, then reused."""
    cache = []
    for path, label in val_pairs:
        starts = clip_start_times(track_duration(path), clip_s, hop_s)
        if len(starts) > max_clips:  # evenly spaced subset for speed
            starts = [starts[k] for k in np.linspace(0, len(starts) - 1, max_clips).astype(int)]
        clips = np.stack([load_clip(path, s, clip_s, SR) for s in starts])
        rhy = np.stack([_rhythm(c) for c in clips]).astype(np.float32)
        cache.append((clips.astype(np.float16), rhy, label_idx[label]))
    return cache


def _load_or_build_val_cache(val_pairs, label_idx, clip_s, hop_s, max_clips, cache_path):
    """Val inputs are fixed, so persist them to disk: ~17 min decode -> ~seconds load,
    surviving reboots. A signature guards against a changed split silently loading stale data."""
    import hashlib
    sig = hashlib.sha1(("|".join(sorted(p for p, _ in val_pairs))
                        + f"{clip_s}|{hop_s}|{max_clips}").encode()).hexdigest()[:16]
    if cache_path and os.path.exists(cache_path):
        blob = torch.load(cache_path, weights_only=False)
        if blob.get("sig") == sig:
            return blob["cache"]
    cache = _build_val_cache(val_pairs, label_idx, clip_s, hop_s, max_clips)
    if cache_path:
        tmp = cache_path + ".tmp"
        torch.save({"sig": sig, "cache": cache}, tmp)
        os.replace(tmp, cache_path)  # atomic
    return cache


def _evaluate(net, val_pairs, label_idx, classes, clip_s, hop_s, device, max_clips=4, cache_path=None):
    """Track-level macro-F1: mean class-prob over up to max_clips per track.

    Val inputs are cached (RAM within a process, disk across reboots); only the
    GPU forward re-runs each eval, since the backbone changes but its inputs don't.
    """
    global _VAL_CACHE
    from sklearn.metrics import accuracy_score, f1_score
    if _VAL_CACHE is None:
        _VAL_CACHE = _load_or_build_val_cache(val_pairs, label_idx, clip_s, hop_s, max_clips, cache_path)
    net.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for clips16, rhy, lab in _VAL_CACHE:
            wav_t = torch.from_numpy(clips16.astype(np.float32)).to(device)
            rhy_t = torch.from_numpy(rhy).to(device)
            probs = torch.softmax(net(wav_t, rhy_t), dim=1).mean(0)
            y_pred.append(int(probs.argmax()))
            y_true.append(lab)
    return f1_score(y_true, y_pred, average="macro"), accuracy_score(y_true, y_pred)


def _save(path, net, opt, epoch, step, best_f1, best_state, classes, meta):
    tmp = path + ".tmp"
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                "epoch": epoch, "step": step, "best_f1": best_f1, "best_state": best_state,
                "classes": classes, "meta": meta,
                "rng_torch": torch.get_rng_state(), "rng_np": np.random.get_state()}, tmp)
    os.replace(tmp, path)  # atomic: a reboot mid-write can't corrupt latest.pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--audio-root", default=None)
    ap.add_argument("--out", default="data/ft", help="dir for latest.pt / best.joblib")
    ap.add_argument("--clip-s", type=float, default=20.0)
    ap.add_argument("--hop-s", type=float, default=10.0)
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--clips-per-track", type=int, default=1,
                    help="random clips per track per epoch (denser data, closer to all-clips)")
    ap.add_argument("--bb-lr", type=float, default=5e-5)   # low LR for the pretrained backbone
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--warmup-epochs", type=int, default=2, help="epochs with backbone frozen (head-only)")
    ap.add_argument("--bb-warmup-steps", type=int, default=200,
                    help="linearly ramp backbone LR from 0 over this many steps after unfreeze")
    ap.add_argument("--clip-grad", type=float, default=1.0, help="max grad norm; 0 disables")
    ap.add_argument("--init-from", default="data/model_mlp.joblib",
                    help="frozen MLP to init head + standardization from (the 0.321 model)")
    ap.add_argument("--fresh-head", action="store_true",
                    help="random head instead of warm-start (stable but relearns from scratch)")
    ap.add_argument("--hidden", type=int, default=512, help="head hidden width (fresh-head only)")
    ap.add_argument("--dropout", type=float, default=0.3, help="head dropout (fresh-head only)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=800, help="steps between val evals")
    ap.add_argument("--ckpt-every", type=int, default=200, help="steps between latest.pt saves")
    ap.add_argument("--max-minutes", type=float, default=0, help="wall-clock budget; 0 = no limit")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "latest.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Deterministic split (seed-reconstructed on resume, so no need to persist it).
    pairs = load_index(args.index, args.audio_root)
    pairs, _ = filter_rare(pairs, args.min_per_class)
    train_pairs, val_pairs = track_split(pairs, args.test_size, args.seed)
    assert_no_leakage([p for p, _ in train_pairs], [p for p, _ in val_pairs])
    classes = sorted({l for _, l in pairs})
    label_idx = {c: i for i, c in enumerate(classes)}
    print(f"{len(train_pairs)} train / {len(val_pairs)} val tracks, {len(classes)} classes, device={device}")

    from panns_inference import AudioTagging
    backbone = AudioTagging(checkpoint_path=None, device=device).model
    if args.fresh_head:
        rhythm_dim = len(_rhythm(np.zeros(int(args.clip_s * SR), np.float32)))
        in_dim, hidden, dropout = 2048 + rhythm_dim, args.hidden, args.dropout
        # BN init to 0/1: train-mode uses batch stats immediately, so it self-calibrates.
        net = FineTuneNet(backbone, np.zeros(in_dim), np.ones(in_dim), in_dim, len(classes),
                          hidden=hidden, dropout=dropout, head_state=None).to(device)
        print(f"Fresh random head, in_dim={in_dim}, {len(classes)} classes (relearns from scratch)")
    else:
        # Warm-start: init head + standardization from the frozen Stage-1 MLP (starts at ~0.321).
        import joblib
        fm = joblib.load(args.init_from)
        assert fm.get("type") == "mlp", f"{args.init_from} is not an MLP model artifact"
        assert fm["classes"] == classes, "class list mismatch between frozen MLP and this split"
        in_dim = fm["in_dim"]
        net = FineTuneNet(backbone, fm["mean"], fm["std"], in_dim, len(classes),
                          hidden=fm["hidden"], dropout=fm["dropout"], head_state=fm["state_dict"]).to(device)
        print(f"Initialized head from {args.init_from} (frozen macro-F1 was {fm.get('macro_f1', 0.321):.3f})")
    opt = torch.optim.AdamW([
        {"params": net.backbone.parameters(), "lr": args.bb_lr},
        {"params": net.head.parameters(), "lr": args.head_lr},
    ], weight_decay=1e-4)

    counts = np.bincount([label_idx[l] for _, l in train_pairs], minlength=len(classes))
    w = len(train_pairs) / (len(classes) * np.maximum(counts, 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor((w / w.mean()).astype(np.float32), device=device))

    start_epoch, step, best_f1, best_state = 0, 0, -1.0, None
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"])
        start_epoch, step, best_f1, best_state = ck["epoch"], ck["step"], ck["best_f1"], ck["best_state"]
        torch.set_rng_state(ck["rng_torch"].cpu()); np.random.set_state(ck["rng_np"])
        print(f"Resumed from {ckpt_path}: epoch {start_epoch}, step {step}, best macro-F1 {best_f1:.3f}")

    meta = {"clip_s": args.clip_s, "hop_s": args.hop_s}
    t0 = time.time()
    budget = args.max_minutes * 60 if args.max_minutes else float("inf")
    unfreeze_at = None  # step at which the backbone was unfrozen (for the LR ramp)

    def checkpoint(reason=""):
        _save(ckpt_path, net, opt, epoch, step, best_f1, best_state, classes, meta)
        if reason:
            print(f"[checkpoint] {reason} at epoch {epoch}, step {step} "
                  f"({(time.time() - t0) / 60:.1f} min, best macro-F1 {best_f1:.3f})", flush=True)

    for epoch in range(start_epoch, args.epochs):
        ds = ClipDataset(train_pairs, label_idx, args.clip_s, args.hop_s, args.seed + epoch,
                         train=True, clips_per_track=args.clips_per_track)
        loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                            drop_last=True, pin_memory=(device == "cuda"))
        # Warmup: keep backbone frozen (in eval mode, no grad) so the head settles before
        # the backbone is perturbed. Unfreeze once past --warmup-epochs.
        warming = epoch < args.warmup_epochs
        net.set_frozen(warming)
        net.train_modes()
        if not warming and unfreeze_at is None:
            unfreeze_at = step
            print(f"  [unfreeze] backbone conv training, BN frozen (epoch {epoch}, step {step}); "
                  f"ramping bb-lr over {args.bb_warmup_steps} steps", flush=True)
        for wav, rhy, y, _ in loader:
            wav, rhy, y = wav.to(device), rhy.to(device), y.to(device)
            if not warming:  # gently ramp the backbone LR from 0 so unfreezing doesn't shock the head
                ramp = min(1.0, (step - unfreeze_at) / max(1, args.bb_warmup_steps))
                opt.param_groups[0]["lr"] = args.bb_lr * ramp
            opt.zero_grad()
            loss = crit(net(wav, rhy), y)
            loss.backward()
            if args.clip_grad:
                nn.utils.clip_grad_norm_(net.parameters(), args.clip_grad)
            opt.step()
            step += 1

            if step % 50 == 0:
                print(f"  epoch {epoch} step {step} loss {loss.item():.3f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            if step % args.ckpt_every == 0:
                checkpoint()
            if step % args.eval_every == 0:
                f1, acc = _evaluate(net, val_pairs, label_idx, classes, args.clip_s, args.hop_s, device,
                            cache_path=os.path.join(args.out, "val_cache.pt"))
                if f1 > best_f1:
                    best_f1 = f1
                    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                print(f"  [eval] step {step}  val macro-F1 {f1:.3f}  acc {acc:.3f}  (best {best_f1:.3f})", flush=True)
                checkpoint()
                net.set_frozen(warming); net.train_modes()
            if _stop or (time.time() - t0) >= budget:
                checkpoint("paused (signal)" if _stop else "paused (time budget)")
                print(f"Resume with the same command + --resume", flush=True)
                return

    # Final eval + export best model for predict.py (torch-native artifact).
    f1, acc = _evaluate(net, val_pairs, label_idx, classes, args.clip_s, args.hop_s, device,
                            cache_path=os.path.join(args.out, "val_cache.pt"))
    if f1 > best_f1:
        best_f1, best_state = f1, {k: v.cpu().clone() for k, v in net.state_dict().items()}
    checkpoint()
    torch.save({"type": "finetune", "state_dict": best_state, "classes": classes,
                "in_dim": in_dim, "hidden": fm["hidden"], "dropout": fm["dropout"], **meta},
               os.path.join(args.out, "best.pt"))
    print(f"\nDONE. best val macro-F1 {best_f1:.3f} (acc {acc:.3f}) -> {args.out}/best.pt")


if __name__ == "__main__":
    main()
