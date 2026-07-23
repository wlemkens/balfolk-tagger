"""Build a verification queue CSV for src/verify.py from various sources.

The queue is just a list of tracks to listen to, one per row, with whatever the
network already thinks (so the player needs no model). Sources:

  # tracks whose tag is a provisionally-excluded/uncertain label (Plinn, ...)
  python src/build_queue.py --uncertain

  # tracks the network confidently disagrees with (suspected mislabels)
  python src/build_queue.py --disagree --predictions data/predictions.csv

  # tracks the network is unsure about (low top-1 confidence)
  python src/build_queue.py --low-conf --predictions data/predictions.csv --max-conf 0.4

  # everything the network scored
  python src/build_queue.py --all --predictions data/predictions.csv

Generate the predictions CSV once with the existing directory mode of predict.py:
  python src/predict.py ~/Music/workshop-source-data --model data/model_mert_new.joblib \\
      --out data/predictions.csv
That CSV's columns (path, predicted, confidence, top3, existing_tag, agrees) carry
everything --disagree/--low-conf/--all need; this script only filters them.

Rows already marked confirmed in data/verified.csv are always excluded.
Queue columns: path, tag_label, pred, pred_conf, top3, source.
"""
from __future__ import annotations

import argparse
import csv
import os

from data import MEDLEY_LABELS, is_combo, rare_orphans, track_key

QUEUE_COLS = ["path", "tag_label", "pred", "pred_conf", "top3", "source"]


def _abs(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def confirmed_paths(verified_csv: str) -> set[str]:
    """track_key()s already confirmed (confirmed == 1) in the verified ledger. Root-insensitive
    so a track confirmed as its *-source-data copy also excludes its balfolk-tagged-data twin."""
    if not os.path.exists(verified_csv):
        return set()
    with open(verified_csv, newline="") as f:
        return {track_key(r["path"]) for r in csv.DictReader(f) if r.get("confirmed") in ("1", "True", "true")}


def _read_predictions(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def from_predictions(rows: list[dict], source: str, *, disagree_conf: float | None = None,
                     max_conf: float | None = None, medley: bool = False) -> list[dict]:
    """Filter predict.py directory-mode rows into queue rows.

    disagree_conf set -> keep confident disagreements (existing_tag != predicted, conf >= thr).
    max_conf set      -> keep low-confidence tracks (conf <= thr).
    medley            -> keep tracks the model flagged as a medley (is_medley column).
    none of the above -> keep all.
    """
    out = []
    for r in rows:
        pred, tag = r.get("predicted", ""), (r.get("existing_tag") or "").strip()
        raw_conf = (r.get("confidence") or "").strip()
        if not raw_conf:
            continue  # ERROR / unscored rows from predict_dir have a blank confidence
        try:
            conf = float(raw_conf)
        except ValueError:
            continue
        if disagree_conf is not None and not (tag and pred != tag and conf >= disagree_conf):
            continue
        if max_conf is not None and conf > max_conf:
            continue
        if medley and r.get("is_medley") != "True":
            continue
        out.append({"path": r["path"], "tag_label": tag, "pred": pred,
                    "pred_conf": r.get("confidence", ""),
                    "top3": r.get("medley_seq") if medley and r.get("medley_seq") else r.get("top3", ""),
                    "source": source})
    # most-actionable first: confident disagreements high->low, low-conf low->high
    out.sort(key=lambda x: float(x["pred_conf"] or 0), reverse=disagree_conf is not None)
    return out


def from_index(index_csvs: list[str], labels: set[str], predictions: str | None,
               source: str) -> list[dict]:
    """Rows from tracks.csv/combos.csv whose label is in `labels` (e.g. MEDLEY_LABELS).

    Enriched with the network's prediction if a predictions CSV is supplied (left join by path).
    """
    pred_by_path = {}
    if predictions:
        for r in _read_predictions(predictions):
            pred_by_path[_abs(r["path"])] = r
    out = []
    for idx in index_csvs:
        if not os.path.exists(idx):
            continue
        with open(idx, newline="") as f:
            for r in csv.DictReader(f):
                if r["dance"] not in labels:
                    continue
                pr = pred_by_path.get(_abs(r["path"]), {})
                out.append({"path": r["path"], "tag_label": r["dance"],
                            "pred": pr.get("predicted", ""), "pred_conf": pr.get("confidence", ""),
                            "top3": pr.get("top3", ""), "source": source})
    return out


def _single_dance_pairs(index_csvs: list[str]) -> list[tuple[str, str]]:
    """(path, dance) rows from the index CSV(s), single-dance only (combos/medleys skipped) —
    the training-class view used to find rare orphan classes."""
    pairs = []
    for idx in index_csvs:
        if not os.path.exists(idx):
            continue
        with open(idx, newline="") as f:
            for r in csv.DictReader(f):
                d = (r.get("dance") or "").strip()
                if d and not is_combo(d):
                    pairs.append((r["path"], d))
    return pairs


def write_queue(rows: list[dict], out_path: str, exclude: set[str]) -> int:
    kept = [r for r in rows if track_key(r["path"]) not in exclude]  # exclude holds track_key()s
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=QUEUE_COLS)
        w.writeheader()
        w.writerows(kept)
    return len(kept)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--uncertain", action="store_true", help="tracks tagged with an uncertain/medley label")
    src.add_argument("--rare", action="store_true",
                     help="tracks of rare classes (< min-per-class) with no subsumption rescue")
    src.add_argument("--disagree", action="store_true", help="confident network disagreements (mislabel suspects)")
    src.add_argument("--low-conf", action="store_true", help="low network confidence")
    src.add_argument("--medley", action="store_true", help="tracks the network flagged as a medley")
    src.add_argument("--all", action="store_true", help="every scored track")
    ap.add_argument("--predictions", help="predictions CSV from `predict.py <dir> --out ...`")
    ap.add_argument("--index", nargs="+", default=["data/tracks.csv", "data/combos.csv"],
                    help="index CSV(s) for --uncertain (and label enrichment)")
    ap.add_argument("--disagree-conf", type=float, default=0.5, help="min confidence for --disagree")
    ap.add_argument("--max-conf", type=float, default=0.4, help="max confidence for --low-conf")
    ap.add_argument("--min-per-class", type=int, default=5, help="rare-class threshold for --rare")
    ap.add_argument("--verified", default="data/verified.csv", help="confirmed-ledger to exclude")
    ap.add_argument("--out", default="data/queue.csv")
    args = ap.parse_args()

    if args.uncertain:
        rows = from_index(args.index, MEDLEY_LABELS, args.predictions, "uncertain")
    elif args.rare:
        orphans = rare_orphans(_single_dance_pairs(args.index), args.min_per_class)
        print(f"{len(orphans)} orphan classes (< {args.min_per_class} tracks, no subsumption):")
        for lab, c in orphans:
            print(f"  {c:3d}  {lab}")
        if orphans:
            print("\n# to augment training, add a parent for each under `subsumes:` in src/dances.yaml:")
            for lab, _ in orphans:
                print(f'#   "{lab}": "<general dance>"')
        rows = from_index(args.index, {l for l, _ in orphans}, args.predictions, "rare-orphan")
        rows.sort(key=lambda r: (r["tag_label"], r["path"]))  # group same-dance tracks together
    else:
        if not args.predictions:
            ap.error("--disagree/--low-conf/--all require --predictions")
        preds = _read_predictions(args.predictions)
        if args.disagree:
            rows = from_predictions(preds, "disagree", disagree_conf=args.disagree_conf)
        elif args.low_conf:
            rows = from_predictions(preds, "low-conf", max_conf=args.max_conf)
        elif args.medley:
            rows = from_predictions(preds, "medley", medley=True)
        else:
            rows = from_predictions(preds, "all")

    n = write_queue(rows, args.out, confirmed_paths(args.verified))
    print(f"wrote {n} tracks to {args.out} (from {len(rows)} matched, "
          f"{len(rows) - n} already confirmed)")


def _selfcheck():
    preds = [
        {"path": "/m/a.mp3", "predicted": "Wals", "confidence": "0.9", "top3": "Wals:0.9", "existing_tag": "Mazurka", "agrees": "False"},
        {"path": "/m/b.mp3", "predicted": "Polka", "confidence": "0.3", "top3": "Polka:0.3", "existing_tag": "Polka", "agrees": "True"},
        {"path": "/m/c.mp3", "predicted": "Jig", "confidence": "0.55", "top3": "Jig:0.55", "existing_tag": "Jig", "agrees": "True"},
        {"path": "/m/e.mp3", "predicted": "ERROR", "confidence": "", "top3": "boom", "existing_tag": "", "agrees": ""},
    ]
    dis = from_predictions(preds, "disagree", disagree_conf=0.5)
    assert [r["path"] for r in dis] == ["/m/a.mp3"], dis  # only confident mismatch, ERROR skipped
    low = from_predictions(preds, "low-conf", max_conf=0.4)
    assert [r["path"] for r in low] == ["/m/b.mp3"], low
    allr = from_predictions(preds, "all")
    assert len(allr) == 3, allr  # ERROR row (blank conf) dropped

    # twin exclusion: confirming a *-source-data copy excludes its balfolk-tagged-data twin
    excl = {track_key("/home/u/Music/balfolk-source-data/Esquisse/2007 - Dual/03 Splinn.mp3")}
    twin = [{"path": "/home/u/Music/balfolk-tagged-data/Esquisse/2007 - Dual/03 Splinn.mp3"}]
    assert [r for r in twin if track_key(r["path"]) not in excl] == [], "twin not excluded"

    # --rare wiring: single-dance pairs -> rare_orphans -> from_index queue rows
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        idx = os.path.join(d, "tracks.csv")
        with open(idx, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["path", "dance"])
            w.writerows([("w1", "Wals"), ("w2", "Wals"), ("w3", "Wals"),   # not rare (3)
                         ("z1", "Zeta"), ("a1", "Alpha"), ("z2", "Zeta"), ("a2", "Alpha"),  # rare, interleaved
                         ("c1", "Wals - Jig")])                            # combo skipped
        pairs = _single_dance_pairs([idx])
        assert ("c1", "Wals - Jig") not in pairs, pairs       # combo excluded
        orphans = rare_orphans(pairs, min_per_class=3)
        assert orphans == [("Alpha", 2), ("Zeta", 2)], orphans  # both rare, no parent
        rows = from_index([idx], {l for l, _ in orphans}, None, "rare-orphan")
        rows.sort(key=lambda r: (r["tag_label"], r["path"]))    # same grouping as --rare
        assert [r["tag_label"] for r in rows] == ["Alpha", "Alpha", "Zeta", "Zeta"], rows  # grouped by dance
        assert rows[0]["source"] == "rare-orphan"
    print("build_queue.py self-check OK")


if __name__ == "__main__":
    import sys
    if "--selfcheck" in sys.argv:
        _selfcheck()
    else:
        main()
