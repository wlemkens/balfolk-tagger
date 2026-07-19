"""Inference: one audio file OR a whole directory -> dance predictions.

    python src/predict.py --model model.joblib path/to/track.mp3        # one file -> JSON
    python src/predict.py --model model.joblib ~/Music/some-dir --out preds.csv  # directory -> CSV

Aggregates clip probabilities across the whole track. Abstains ("unknown") when
the top probability is below --tau. Directory mode loads the model/backbone ONCE
and writes a CSV (path, predicted, confidence, top3, and the file's existing genre
tag for comparison).
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from features import track_features

_AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"}


def _clip_probs(model: dict, feats: np.ndarray) -> np.ndarray:
    if model.get("type") == "mlp":
        from model import mlp_proba
        return mlp_proba(model, feats)
    return model["clf"].predict_proba(model["scaler"].transform(feats))


def track_clip_probs(path: str, model: dict, max_clips: int = 12) -> np.ndarray:
    """Per-clip class probabilities, TIME-ORDERED -> (n_clips, n_classes)."""
    feats = track_features(path, clip_s=model["clip_s"], hop_s=model["hop_s"],
                           backbone=model.get("backbone", "panns"), max_clips=max_clips)
    return _clip_probs(model, feats)


def track_probs(path: str, model: dict, max_clips: int = 12) -> np.ndarray:
    """Mean class-probability vector for a track, aligned to model['classes']."""
    return track_clip_probs(path, model, max_clips).mean(axis=0)


def detect_medley(clip_probs: np.ndarray, classes, min_frac: float = 0.30,
                  conf_thr: float = 0.40) -> tuple[bool, list]:
    """Detect a medley from the time-ordered per-clip predictions: >=2 dances each confidently
    dominant over a contiguous stretch (>=min_frac of clips), in temporal blocks (not interleaved
    flip-flop, which is model confusion not a medley). Returns (is_medley, ordered dance sequence)."""
    n = len(clip_probs)
    if n < 4:
        return False, []
    top = clip_probs.argmax(1)
    conf = clip_probs.max(1)
    keep = conf >= conf_thr
    if keep.sum() < 4:
        return False, []
    # fraction of clips each class confidently dominates
    from collections import Counter
    frac = Counter(int(top[i]) for i in range(n) if keep[i])
    strong = [c for c, k in frac.items() if k / n >= min_frac]
    if len(strong) < 2:
        return False, []
    # contiguity: compress the confident-clip label stream into runs; a real medley is a few
    # blocks, interleaved confusion is many runs.
    stream = [int(top[i]) for i in range(n) if keep[i] and top[i] in strong]
    runs = [stream[0]]
    for c in stream[1:]:
        if c != runs[-1]:
            runs.append(c)
    if len(runs) > len(strong) + 1:   # too many switches -> confusion, not a medley
        return False, []
    # order by first confident appearance
    firstpos = {c: next(i for i in range(n) if keep[i] and top[i] == c) for c in strong}
    seq = sorted(strong, key=lambda c: firstpos[c])
    return True, [classes[c] for c in seq]


def predict(path: str, model: dict, tau: float = 0.35, max_clips: int = 8) -> dict:
    probs = track_probs(path, model, max_clips)
    classes = np.array(model["classes"])
    order = probs.argsort()[::-1]
    top3 = [{"dance": classes[i], "p": round(float(probs[i]), 3)} for i in order[:3]]
    conf = float(probs[order[0]])
    return {"dance": classes[order[0]] if conf >= tau else "unknown",
            "confidence": round(conf, 3), "top3": top3}


def predict_dir(dirpath: str, model: dict, out_csv: str, max_clips: int = 12,
                resume: bool = True) -> None:
    """Predict every audio file under dirpath -> one predictions CSV (the pipeline's raw material;
    build_queue.py filters it). Columns: path, predicted, confidence, top3, existing_tag, agrees,
    tag_prob, tag_rank, is_medley, medley_seq. Model/backbone/MERT loaded once.

    resume (default True): skip files already in out_csv and append (each row flushed) — safe to
    kill/reboot mid-run and just re-launch; it picks up where it left off. Pass resume=False
    (CLI --fresh) to consciously overwrite and start from scratch.
    """
    from data import LABEL_ALIASES, _ffprobe_genre, is_combo, normalize_label
    classes = list(model["classes"])
    cidx = {c: i for i, c in enumerate(classes)}
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(os.path.expanduser(dirpath))
                   for f in fs if os.path.splitext(f)[1].lower() in _AUDIO_EXT)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

    header = ["path", "predicted", "confidence", "top3", "existing_tag", "agrees",
              "tag_prob", "tag_rank", "is_medley", "medley_seq"]
    done = set()
    had_file = resume and os.path.exists(out_csv)
    if had_file:
        with open(out_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        good = [r for r in rows if r.get("predicted") != "ERROR"]
        done = {r["path"] for r in good}
        n_err = len(rows) - len(good)
        if n_err:  # drop ERROR rows so they get retried; atomic rewrite (kill-safe)
            tmp = out_csv + ".tmp"
            with open(tmp, "w", newline="") as fh:
                wr = csv.writer(fh); wr.writerow(header)
                for r in good:
                    wr.writerow([r.get(c, "") for c in header])
            os.replace(tmp, out_csv)
            print(f"retrying {n_err} previously-errored track(s)")
    print(f"{len(files)} audio files under {dirpath}"
          + (f"  ({len(done)} done, resuming)" if done else ""))
    n_tagged = n_agree = n_medley = 0
    with open(out_csv, "a" if had_file else "w", newline="") as fh:
        w = csv.writer(fh)
        if not had_file:
            w.writerow(header)
        for i, f in enumerate(files):
            if f in done:
                continue
            try:
                cp = track_clip_probs(f, model, max_clips)
            except Exception as e:
                w.writerow([f, "ERROR", "", str(e)[:80], "", "", "", "", "", ""]); fh.flush(); continue
            probs = cp.mean(axis=0)
            order = probs.argsort()[::-1]
            pred, conf = classes[order[0]], float(probs[order[0]])
            top3 = "; ".join(f"{classes[j]}:{probs[j]:.2f}" for j in order[:3])
            is_m, seq = detect_medley(cp, classes)
            n_medley += is_m
            raw = (_ffprobe_genre(f) or "").strip()
            tag = normalize_label(LABEL_ALIASES.get(raw, raw))
            agrees = tp = tr = ""
            if tag and not is_combo(tag) and tag in cidx:
                n_tagged += 1
                tp = round(float(probs[cidx[tag]]), 3)
                tr = int((order == cidx[tag]).argmax()) + 1
                agrees = str(tag == pred)
                n_agree += tag == pred
            w.writerow([f, pred, round(conf, 3), top3, tag, agrees, tp, tr,
                        str(is_m), " -> ".join(seq)])
            fh.flush()  # each row durable -> reboot-safe resume
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(files)}  (medleys {n_medley})", flush=True)
                import torch  # periodic cache clear guards against fragmentation over 10k tracks
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    print(f"\nWrote {out_csv}")
    print(f"tagged (known, non-medley): {n_tagged} | model agrees: {n_agree} "
          f"({n_agree/max(1,n_tagged):.0%}) | medleys flagged: {n_medley}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", help="one audio file, or a directory (batch mode)")
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--tau", type=float, default=0.35, help="abstain below this top probability")
    ap.add_argument("--out", default="data/predictions.csv", help="CSV output (directory mode)")
    ap.add_argument("--max-clips", type=int, default=12, help="clips/track at inference (more = finer medley detection, slower)")
    ap.add_argument("--fresh", action="store_true",
                    help="overwrite --out and start from scratch (default: resume, skipping done files)")
    args = ap.parse_args()

    import joblib
    model = joblib.load(args.model)
    if os.path.isdir(os.path.expanduser(args.audio)):
        predict_dir(args.audio, model, args.out, args.max_clips, resume=not args.fresh)
    else:
        print(json.dumps(predict(args.audio, model, args.tau, args.max_clips), indent=2))


if __name__ == "__main__":
    main()
