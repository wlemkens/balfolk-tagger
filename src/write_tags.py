#!/usr/bin/env python3
"""Write predicted dance labels back into files' genre tags.

Reads predictions.csv, expands each predicted class through data.expand_labels() (so a
musically-equivalent group writes ALL its dance names, and a specific dance also writes the
general one it subsumes), and sets the genre tag to that list. Aliases never appear — they were
collapsed before training, so the model can't predict them; only the reference label is ever written.

Skips: ERROR rows, medleys (is_medley True — one file, several movements, not one label),
'unknown', and anything below --tau confidence. Dry-run by default; pass --apply to touch files.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import expand_labels


def rows_to_changes(rows, tau):
    """Pure: (csv rows) -> [(path, [labels])] for the rows we'd actually write.
    Returns changes plus a Counter-ish dict of skip reasons for reporting."""
    changes, skipped = [], {"error": 0, "medley": 0, "unknown": 0, "low_conf": 0}
    for r in rows:
        pred = (r.get("predicted") or "").strip()
        if pred == "ERROR":
            skipped["error"] += 1
        elif str(r.get("is_medley")).strip().lower() == "true":
            skipped["medley"] += 1
        elif pred == "unknown" or not pred:
            skipped["unknown"] += 1
        elif float(r.get("confidence") or 0) < tau:
            skipped["low_conf"] += 1
        else:
            changes.append((r["path"], expand_labels(pred)))
    return changes, skipped


def _write_genre(path, labels):
    import mutagen
    f = mutagen.File(path, easy=True)
    if f is None:
        raise ValueError("unreadable / unsupported by mutagen")
    if f.tags is None:
        f.add_tags()
    f["genre"] = labels          # easy interface writes proper multi-value per format
    f.save()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", default="data/predictions.csv")
    ap.add_argument("--tau", type=float, default=0.35,
                    help="skip predictions below this confidence (matches predict.py)")
    ap.add_argument("--apply", action="store_true",
                    help="actually write tags (default: dry-run, print changes only)")
    ap.add_argument("--limit", type=int, help="only process the first N writable rows (testing)")
    args = ap.parse_args()

    with open(args.predictions, newline="") as fh:
        rows = list(csv.DictReader(fh))
    changes, skipped = rows_to_changes(rows, args.tau)
    if args.limit:
        changes = changes[:args.limit]

    print(f"{len(rows)} rows | {len(changes)} to write | skipped: "
          + ", ".join(f"{k}={v}" for k, v in skipped.items()))
    if not args.apply:
        for path, labels in changes:
            print(f"  {'; '.join(labels)}  <-  {os.path.basename(path)}")
        print(f"\nDRY RUN — nothing written. Re-run with --apply to write {len(changes)} tag(s).")
        return

    errors = 0
    for i, (path, labels) in enumerate(changes):
        try:
            _write_genre(path, labels)
        except Exception as e:
            errors += 1
            print(f"  ERROR {os.path.basename(path)}: {e}")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(changes)} written", flush=True)
    print(f"\nWrote {len(changes) - errors} tag(s), {errors} error(s).")


def _selfcheck():
    rows = [
        {"path": "a.mp3", "predicted": "Branle de Noirmoutier", "confidence": "0.9", "is_medley": "False"},
        {"path": "b.mp3", "predicted": "Bourrée de la Grand Potterie", "confidence": "0.8", "is_medley": "False"},
        {"path": "c.mp3", "predicted": "Scottish", "confidence": "0.10", "is_medley": "False"},  # low conf
        {"path": "d.mp3", "predicted": "Mazurka", "confidence": "0.9", "is_medley": "True"},      # medley
        {"path": "e.mp3", "predicted": "unknown", "confidence": "0.9", "is_medley": "False"},
        {"path": "f.mp3", "predicted": "ERROR", "confidence": "", "is_medley": "False"},
    ]
    changes, skipped = rows_to_changes(rows, tau=0.35)
    paths = [p for p, _ in changes]
    assert paths == ["a.mp3", "b.mp3"], paths
    # equivalence: a predicted canonical writes only the first member (not all siblings)
    assert dict(changes)["a.mp3"] == ["Branle de Noirmoutier"]
    # subsumption: a specific still also writes the general it subsumes into
    assert dict(changes)["b.mp3"] == ["Bourrée de la Grand Potterie", "Bourrée in 3"]
    assert skipped == {"error": 1, "medley": 1, "unknown": 1, "low_conf": 1}, skipped
    print("write_tags.py self-check OK")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        _selfcheck()
