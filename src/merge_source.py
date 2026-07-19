"""One-shot: fold a new audio source into tracks.csv / combos.csv, skipping doubles.

Labels come from genre tags (same as data.py --scan). New files with no genre tag
are skipped, exactly like the existing pipeline. Dedup is by normalized title +
dance against the current dataset; near-name variants ("similar or related") are
reported for review, not silently dropped.

    python src/merge_source.py /path/to/new-source           # dry run: report only
    python src/merge_source.py /path/to/new-source --apply    # append + back up
"""
from __future__ import annotations

import csv
import difflib
import os
import re
import sys
import unicodedata
from collections import Counter

from data import scan_genre_tags  # reuse the exact genre-tag scanner

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TRACKS = os.path.join(DATA, "tracks.csv")
COMBOS = os.path.join(DATA, "combos.csv")
FUZZY = 0.92  # title similarity (same dance) above which we call it a likely double


def norm_title(path: str) -> str:
    """Filename -> comparable title: drop track no., parenthetical, accents, punct."""
    s = os.path.splitext(os.path.basename(path))[0]
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\([^)]*\)", "", s)         # (Polka) dance hint
    s = re.sub(r"^\s*\d+[.\-\s]+", "", s)   # leading "12. " / "12 - "
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def read_pairs(path: str) -> list[tuple[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [(r["path"], r["dance"]) for r in csv.DictReader(f)]


def dedup(new_pairs, existing_pairs):
    """Split new_pairs into (add, exact_dupes, fuzzy_dupes, conflicts) vs existing.

    exact_dupes : same (norm title, dance) already present
    conflicts   : same norm title present but under a *different* dance
    fuzzy_dupes : norm title >= FUZZY similar to an existing title of the same dance
    add         : everything else
    """
    by_dance: dict[str, list[str]] = {}
    exact: set[tuple[str, str]] = set()
    title_to_dances: dict[str, set[str]] = {}
    for p, d in existing_pairs:
        t = norm_title(p)
        exact.add((t, d))
        by_dance.setdefault(d, []).append(t)
        title_to_dances.setdefault(t, set()).add(d)

    add, exact_dupes, fuzzy_dupes, conflicts = [], [], [], []
    seen_new: set[tuple[str, str]] = set()
    for p, d in new_pairs:
        t = norm_title(p)
        key = (t, d)
        if key in exact or key in seen_new:
            exact_dupes.append((p, d))
        elif t in title_to_dances:  # same tune name, different dance label
            conflicts.append((p, d, sorted(title_to_dances[t])))
        elif difflib.get_close_matches(t, by_dance.get(d, []), n=1, cutoff=FUZZY):
            match = difflib.get_close_matches(t, by_dance[d], n=1, cutoff=FUZZY)[0]
            fuzzy_dupes.append((p, d, match))
        else:
            add.append((p, d))
            seen_new.add(key)
    return add, exact_dupes, fuzzy_dupes, conflicts


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    apply = "--apply" in sys.argv[2:]

    single, combo, n_files, untagged, dropped = scan_genre_tags(root)
    print(f"scanned {n_files} files: {len(single)} single-dance, "
          f"{len(combo)} combo, {untagged} untagged (skipped), {dropped} dropped (junk labels)\n")

    for name, new, dst in (("single-dance", single, TRACKS), ("combo", combo, COMBOS)):
        add, ex, fz, cf = dedup(new, read_pairs(dst))
        print(f"== {name} vs {os.path.basename(dst)} ==")
        print(f"  add:            {len(add)}")
        print(f"  exact doubles:  {len(ex)}  (skipped)")
        print(f"  fuzzy doubles:  {len(fz)}  (skipped; see below)")
        print(f"  label conflict: {len(cf)}  (skipped; see below)")
        if name == "single-dance":
            top = Counter(d for _, d in add).most_common(12)
            print("  new-label top:  " + ", ".join(f"{d}:{n}" for d, n in top))
        for p, d, m in fz[:15]:
            print(f"    fuzzy  [{d}] {norm_title(p)!r}  ~=  {m!r}")
        for p, d, ds in cf[:15]:
            print(f"    conflict [{d}] {norm_title(p)!r}  existing={ds}")
        print()

        if apply and add:
            bak = dst + ".bak"
            if os.path.exists(dst) and not os.path.exists(bak):
                os.replace(dst, bak)
                cur = read_pairs(bak)
            else:
                cur = read_pairs(dst)
            with open(dst, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["path", "dance"])
                w.writerows(cur + add)
            print(f"  -> wrote {len(cur) + len(add)} rows to {dst} "
                  f"(+{len(add)}, backup {os.path.basename(bak)})\n")


if __name__ == "__main__":
    main()
