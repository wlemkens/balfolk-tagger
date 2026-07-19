"""Regenerate the confusion matrix for a saved model on its held-out test split,
and write it as CSV (spreadsheet) + a self-contained HTML heatmap.

    python src/confmat.py --model data/model_mert_full2.joblib --index data/tracks.csv \
        --backbone mert --out-prefix data/confmat

Reuses the exact same filter_rare -> track_split(test_size, seed) as train.py /
train_mlp.py, so the test tracks match training. Track-level eval: clip probs
averaged per track (same as train_mlp.py).
"""
from __future__ import annotations

import argparse
import html

import numpy as np

from data import filter_rare, load_index, track_split
from train import _aggregate, _stack


def clip_probs(model: dict, X: np.ndarray) -> np.ndarray:
    if model.get("type") == "mlp":
        from model import mlp_proba
        return mlp_proba(model, X)
    return model["clf"].predict_proba(model["scaler"].transform(X))


def write_csv(path, labels, cm):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ pred", *labels, "support"])
        for i, lab in enumerate(labels):
            w.writerow([lab, *cm[i].tolist(), int(cm[i].sum())])


def write_html(path, labels, cm, acc, macro_f1):
    n = len(labels)
    row_sum = cm.sum(axis=1, keepdims=True)
    frac = np.divide(cm, row_sum, out=np.zeros_like(cm, float), where=row_sum > 0)
    cells = []
    for i in range(n):
        tds = [f'<th class="rh" title="{html.escape(labels[i])}">{html.escape(labels[i])}'
               f'<span class="sup">{int(row_sum[i,0])}</span></th>']
        for j in range(n):
            c, fr = int(cm[i, j]), frac[i, j]
            if c == 0:
                tds.append('<td class="z"></td>')
                continue
            # green on the diagonal, red off it; intensity ~ row fraction
            hue = 145 if i == j else 8
            bg = f"hsl({hue} 70% {95 - fr*55:.0f}%)"
            fg = "#000" if fr < 0.6 else "#fff"
            tds.append(f'<td style="background:{bg};color:{fg}" '
                       f'title="{html.escape(labels[i])} → {html.escape(labels[j])}: '
                       f'{c} ({fr*100:.0f}%)">{c}</td>')
        cells.append(f"<tr>{''.join(tds)}</tr>")
    head = "".join(f'<th class="ch"><span>{html.escape(l)}</span></th>' for l in labels)
    doc = f"""<!doctype html><meta charset="utf-8">
<title>Confusion matrix — {n} dances</title>
<style>
  body{{font:13px/1.3 system-ui,sans-serif;margin:16px;color:#111}}
  h1{{font-size:18px}} .meta{{color:#555;margin-bottom:12px}}
  .wrap{{overflow:auto;max-height:88vh;border:1px solid #ddd}}
  table{{border-collapse:collapse}}
  td,th{{border:1px solid #eee;text-align:center;min-width:26px;height:22px}}
  td{{font-variant-numeric:tabular-nums}} td.z{{background:#fafafa}}
  th.rh{{position:sticky;left:0;background:#fff;text-align:right;padding:0 6px;
        white-space:nowrap;z-index:2}}
  th.rh .sup{{color:#999;margin-left:6px;font-weight:400}}
  th.ch{{position:sticky;top:0;background:#fff;height:120px;z-index:3;vertical-align:bottom}}
  th.ch span{{display:inline-block;writing-mode:vertical-rl;transform:rotate(180deg);
             white-space:nowrap;padding:4px 0}}
  thead th:first-child{{position:sticky;left:0;top:0;z-index:4;background:#fff}}
</style>
<h1>Confusion matrix</h1>
<div class="meta">model on held-out test set &middot; {int(cm.sum())} tracks &middot;
{n} dances &middot; accuracy {acc:.3f} &middot; macro-F1 {macro_f1:.3f} &middot;
rows = true label, columns = predicted, cell colour = share of the true row
(green on the diagonal = correct).</div>
<div class="wrap"><table>
<thead><tr><th>true \\ pred</th>{head}</tr></thead>
<tbody>{''.join(cells)}</tbody>
</table></div>"""
    with open(path, "w") as f:
        f.write(doc)


def main():
    import joblib
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/model_mert_full2.joblib")
    ap.add_argument("--index", default="data/tracks.csv")
    ap.add_argument("--audio-root", default=None)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--backbone", default="mert")
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-prefix", default="data/confmat")
    args = ap.parse_args()

    model = joblib.load(args.model)
    pairs = load_index(args.index, args.audio_root)
    pairs, _ = filter_rare(pairs, args.min_per_class)
    _, test_pairs = track_split(pairs, args.test_size, args.seed)
    print(f"Evaluating {len(test_pairs)} held-out tracks with backbone={args.backbone} ...")

    clip_s, hop_s = model.get("clip_s", 20.0), model.get("hop_s", 10.0)
    Xte, yte, tid = _stack(test_pairs, args.cache_dir, clip_s, hop_s, backbone=args.backbone)
    probs = clip_probs(model, Xte)

    classes = np.array([str(c) for c in model["classes"]])
    uniq, track_probs = _aggregate(tid, probs)
    y_true = np.array([yte[tid == t][0] for t in uniq])
    y_pred = classes[track_probs.argmax(axis=1)]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(f"accuracy {acc:.3f}   macro-F1 {macro_f1:.3f}   {len(y_true)} tracks, {len(labels)} labels")

    write_csv(f"{args.out_prefix}.csv", labels, cm)
    write_html(f"{args.out_prefix}.html", labels, cm, acc, macro_f1)
    print(f"Wrote {args.out_prefix}.csv and {args.out_prefix}.html")


if __name__ == "__main__":
    main()
