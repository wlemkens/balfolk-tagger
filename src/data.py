"""Metadata index loading + leakage-safe track-level train/test split.

The split is the one thing that quietly ruins audio classifiers: clips from the
same track must never straddle train and test, or the reported score is fantasy.
Everything here is numpy-only so it self-checks without audio deps.
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dances import DANCE_EQUIVALENCE, DANCE_SUBSUMES, LABEL_ALIASES  # re-exported for callers

_AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"}

# Column names we'll accept from a CSV/JSON without being told which is which.
_PATH_KEYS = ("path", "file", "filename", "filepath", "audio", "track")
_LABEL_KEYS = ("dance", "label", "tag", "class", "category", "type")


def load_index(index_path: str, audio_root: str | None = None) -> list[tuple[str, str]]:
    """Return a list of (absolute_audio_path, dance_label).

    Accepts three layouts, auto-detected:
      * CSV/TSV  with a path-ish column and a label-ish column (headers matched loosely)
      * JSON     list of objects with path-ish and label-ish keys
      * directory  laid out as <root>/<dance>/<file>.mp3  (subdir == label)
    Paths are resolved against `audio_root` (default: the index file's directory).
    """
    if os.path.isdir(index_path):
        return _from_dir(index_path)

    root = audio_root or os.path.dirname(os.path.abspath(index_path))
    ext = os.path.splitext(index_path)[1].lower()
    rows = _read_json(index_path) if ext == ".json" else _read_table(index_path)

    pairs = []
    for r in rows:
        p = _pick(r, _PATH_KEYS)
        lab = _pick(r, _LABEL_KEYS)
        if not p or not lab:
            continue
        ap = p if os.path.isabs(p) else os.path.join(root, p)
        pairs.append((ap, str(lab).strip()))
    if not pairs:
        raise ValueError(
            f"No (path,label) rows parsed from {index_path}. "
            f"Expected a path-like column ({_PATH_KEYS}) and a label-like column ({_LABEL_KEYS})."
        )
    return pairs


def _pick(row: dict, keys) -> str | None:
    low = {k.lower(): v for k, v in row.items()}
    for k in keys:
        if low.get(k) not in (None, ""):
            return low[k]
    return None


def _read_json(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("tracks", data.get("data", []))


def _read_table(path: str) -> list[dict]:
    with open(path, newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
        return list(csv.DictReader(f, delimiter=delim))


def _from_dir(root: str) -> list[tuple[str, str]]:
    pairs = []
    for dance in sorted(os.listdir(root)):
        d = os.path.join(root, dance)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if os.path.splitext(fn)[1].lower() in _AUDIO_EXT:
                pairs.append((os.path.join(d, fn), dance))
    return pairs


# --- Building an index from embedded genre tags (balfolk-db exports label dances there) ---

def _ffprobe_genre(path: str) -> str | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format_tags=genre",
             "-of", "json", path],
            capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout or "{}").get("format", {}).get("tags", {}).get("genre")
    except Exception:
        return None


# Separators that ALWAYS mark a tag naming multiple dances (a medley), e.g.
# "Bourrée in 3;Bourrée in 2", "Wals in 8, 11, 5".
# "/" is handled separately (_has_dance_slash) because spacing varies ("Wals/Jig", "Wals / Jig")
# and a numeric time signature ("Mazurka in 5/11") is one dance, not a medley.
# " - " is also separate: it's ambiguous — "Mazurka - Wals" is a medley, but
# "Gavotte des Montagnes - Ton Simpl" is one dance + a movement qualifier.
_MEDLEY_SEPS = (";", " & ", ",")


def _has_dance_slash(tag: str) -> bool:
    """True if a '/' separates dance names at any spacing. Digit/digit slashes are time
    signatures ('Mazurka in 5/11'), one dance — strip those first, then any '/' left is a sep."""
    return "/" in re.sub(r"\d+\s*/\s*\d+", "", tag)

# Movement qualifiers that follow a dance name (after " - " or a space); they belong to the
# dance, they don't make it a medley. Compared casefolded.
_QUALIFIER_TOKENS = {"ton simpl", "ton simple", "ton double", "ton doubl", "bal", "baleu"}


def _dash_is_qualifier(tag: str) -> bool:
    """True if every ' - '-separated part after the first is a movement qualifier
    (so the dash joins a dance to its movement, not two dances)."""
    parts = [p.strip() for p in tag.split(" - ")]
    return len(parts) > 1 and all(p.casefold() in _QUALIFIER_TOKENS for p in parts[1:])


def normalize_label(tag: str) -> str:
    """Canonical single-dance label: collapse whitespace and fold a ' - <movement>' qualifier
    into a space ('Gavotte des Montagnes - Ton Simpl' -> 'Gavotte des Montagnes Ton Simpl').
    Case across variants is unified later by grouping (scan_genre_tags)."""
    t = " ".join(tag.split())
    if _dash_is_qualifier(t):
        t = t.replace(" - ", " ")
    return t

# Label config (LABEL_ALIASES, DANCE_EQUIVALENCE, DANCE_SUBSUMES) lives in dances.py — imported
# above. The derived lookups and expand_labels() stay here (logic, not config).
_EQUIV_TO_CANON = {name: grp[0] for grp in DANCE_EQUIVALENCE for name in grp}
_CANON_TO_GROUP = {grp[0]: list(grp) for grp in DANCE_EQUIVALENCE}


def expand_labels(label: str) -> list[str]:
    """Predicted/canonical class -> all human dance labels it stands for: every
    musical-equivalence sibling, plus any general dance those subsume into. Call at
    OUTPUT time (predict/verify); training uses the collapsed canonical class only."""
    out = list(_CANON_TO_GROUP.get(label, [label]))
    for name in list(out):                       # subsumption is shallow; one pass
        gen = DANCE_SUBSUMES.get(name)
        if gen and gen not in out:
            out.append(gen)
    return out


# Junk / non-dance tags dropped entirely (neither trained nor held out).
DROP_LABELS = {"Balfolk"}

# Suite/medley labels: one recording strings several movements together (Ton Simpl -> Ton Double
# -> Bal ...), so a clip is only one movement, mislabeled as the whole suite. Matched EXACTLY (not
# substring) so movement labels like "Suite Plinn Ton Simpl" are kept as clean single-movement data.
# Excluded from training (routed to combos.csv), kept for whole-track inference.
# NOTE: "Plinn", "Gavotte des montagnes" (bare) and "Trikot de kas abarh" are excluded provisionally
# but UNCERTAIN (may be single movements / standalone) — see data/to_verify.md.
MEDLEY_LABELS = {
    "Suite Plinn", "Suite Gavottes des montagnes",
    "Plinn", "Gavotte des montagnes",     # bare names: probably medleys/ton-simpl — verify
    "Trikot de kas abarh",                 # maybe standalone — verify
}


def is_combo(tag: str) -> bool:
    if tag in MEDLEY_LABELS:
        return True
    if any(sep in tag for sep in _MEDLEY_SEPS):
        return True
    if _has_dance_slash(tag):
        return True
    if " - " in tag:
        return not _dash_is_qualifier(tag)  # "Mazurka - Wals" yes; "... - Ton Simpl" no
    return False


def scan_genre_tags(root: str, workers: int = 8):
    """Walk `root`, read each file's genre tag via ffprobe.

    Returns (single, combo, n_files, n_untagged, n_dropped):
      * single = [(path, dance)]  — one dance per track, for training/eval (aliases applied)
      * combo  = [(path, tag)]    — multi-dance / medley tracks, excluded from training; kept
                 for whole-track validation.
    DROP_LABELS are skipped entirely (counted in n_dropped).
    """
    roots = [root] if isinstance(root, str) else list(root)
    files = [os.path.join(dp, f)
             for r in roots for dp, _, fs in os.walk(os.path.expanduser(r)) for f in fs
             if os.path.splitext(f)[1].lower() in _AUDIO_EXT]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        genres = list(ex.map(_ffprobe_genre, files))

    single_raw, combo, untagged, dropped = [], [], 0, 0
    for p, g in zip(files, genres):
        tag = LABEL_ALIASES.get((g or "").strip(), (g or "").strip())
        tag = _EQUIV_TO_CANON.get(tag, tag)   # collapse musically-equivalent dances to one class
        if not tag:
            untagged += 1
        elif tag in DROP_LABELS:
            dropped += 1
        elif is_combo(tag):
            combo.append((p, tag))
        else:
            single_raw.append((p, normalize_label(tag)))
    # Unify case/spelling variants: group by casefolded label, canonicalize each group to its
    # most-common variant (so "Gavotte des montagnes Ton Simpl" & "... Montagnes ..." merge).
    by_key = defaultdict(Counter)
    for p, lab in single_raw:
        by_key[lab.casefold()][lab] += 1
    canon = {k: c.most_common(1)[0][0] for k, c in by_key.items()}
    single = [(p, canon[lab.casefold()]) for p, lab in single_raw]
    return single, combo, len(files), untagged, dropped


def write_index(pairs: list[tuple[str, str]], out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "dance"])
        w.writerows(pairs)


def filter_rare(pairs: list[tuple[str, str]], min_per_class: int) -> tuple[list, list[str]]:
    """Drop classes with fewer than `min_per_class` tracks. Returns (kept, dropped_labels)."""
    counts = defaultdict(int)
    for _, lab in pairs:
        counts[lab] += 1
    dropped = sorted(l for l, c in counts.items() if c < min_per_class)
    kept = [(p, l) for p, l in pairs if counts[l] >= min_per_class]
    return kept, dropped


def track_split(pairs: list[tuple[str, str]], test_size: float = 0.2,
                seed: int = 0) -> tuple[list, list]:
    """Split at the TRACK level, stratified by dance.

    For each dance, roughly `test_size` of its tracks go to test. Dances with a
    single track keep it in train (can't stratify one item). Returns (train, test)
    lists of (path, label). No track appears in both.
    """
    rng = np.random.default_rng(seed)
    by_label = defaultdict(list)
    for p, l in pairs:
        by_label[l].append(p)

    train, test = [], []
    for lab, paths in by_label.items():
        paths = sorted(set(paths))  # dedup + determinism
        rng.shuffle(paths)
        n_test = int(round(len(paths) * test_size))
        if len(paths) >= 2:
            n_test = max(1, min(n_test, len(paths) - 1))  # keep >=1 in each side
        else:
            n_test = 0
        for p in paths[:n_test]:
            test.append((p, lab))
        for p in paths[n_test:]:
            train.append((p, lab))
    return train, test


def assert_no_leakage(train_paths, test_paths) -> None:
    overlap = set(train_paths) & set(test_paths)
    assert not overlap, f"Track leakage: {len(overlap)} tracks in both splits, e.g. {list(overlap)[:3]}"


def artist_of(path: str) -> str:
    """Artist = the folder directly under the source dir (<source>/<artist>/<album>/track)."""
    parts = path.split("/")
    for m in ("workshop-source-data", "balfolk-source-data"):
        if m in parts and parts.index(m) + 1 < len(parts):
            return parts[parts.index(m) + 1]
    return path  # fallback: unique -> its own group


def track_key(path: str) -> str:
    """Root-insensitive track identity: the path BELOW the Music library root, so the same
    recording under balfolk-source-data / workshop-source-data / balfolk-tagged-data is ONE
    track. Used to exclude already-confirmed tracks from queues regardless of which copy was
    confirmed. Falls back to the abs path when there's no 'Music/<root>/' segment."""
    ap = os.path.abspath(os.path.expanduser(path))
    parts = ap.split("/")
    if "Music" in parts:
        i = parts.index("Music")
        if i + 2 < len(parts):          # Music / <root> / <rest...>
            return "/".join(parts[i + 2:])
    return ap


def group_split(pairs, test_size: float = 0.2, seed: int = 0) -> tuple[list, list]:
    """Split so NO ARTIST is in both train and test — the honest split (random track-split
    leaks artist/production style and overstates accuracy by ~0.3 macro-F1 on this data)."""
    from sklearn.model_selection import StratifiedGroupKFold
    paths = [p for p, _ in pairs]
    y = [l for _, l in pairs]
    g = [artist_of(p) for p in paths]
    n = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(iter(sgkf.split(paths, y, g)))
    return [pairs[i] for i in tr_idx], [pairs[i] for i in te_idx]


def _selfcheck() -> None:
    pairs = [(f"{d}/{i}.mp3", d) for d in ("valse", "mazurka", "scottish")
             for i in range(10)]
    pairs += [("rare/0.mp3", "rare_dance")]  # singleton class

    kept, dropped = filter_rare(pairs, min_per_class=2)
    assert dropped == ["rare_dance"], dropped
    assert len(kept) == 30

    tr, te = track_split(kept, test_size=0.2, seed=1)
    trp = [p for p, _ in tr]
    tep = [p for p, _ in te]
    assert_no_leakage(trp, tep)
    assert len(te) == 6 and len(tr) == 24, (len(tr), len(te))  # 2 per class to test
    # every class present in both sides
    assert {l for _, l in te} == {"valse", "mazurka", "scottish"}
    # determinism
    tr2, _ = track_split(kept, test_size=0.2, seed=1)
    assert [p for p, _ in tr2] == trp

    # track_key: same recording under different library roots -> one key (root-insensitive)
    assert track_key("/home/u/Music/balfolk-source-data/A/B/c.mp3") == "A/B/c.mp3"
    assert track_key("/home/u/Music/balfolk-tagged-data/A/B/c.mp3") == "A/B/c.mp3"  # twin
    assert track_key("/m/a.mp3") == "/m/a.mp3"  # no Music root -> abs-path fallback

    # slash combo detection: any spacing is a medley; digit/digit time signatures are not
    assert is_combo("Wals / Jig") and is_combo("Wals/Jig") and is_combo("Wals/ Jig")
    assert not is_combo("Mazurka in 5/11") and not is_combo("Wals in 5/11")
    assert is_combo("Mazurka in 5/11 / Scottish")  # dance-slash survives after stripping 5/11

    # label expansion: equivalence expands to all siblings; subsumption adds the general one-way
    assert set(expand_labels("Branle de Noirmoutier")) == {
        "Branle de Noirmoutier", "Branle de l'épine", "Ronde de l'épine"}
    assert expand_labels("Bourrée de la Grand Potterie") == [
        "Bourrée de la Grand Potterie", "Bourrée in 3"]
    assert expand_labels("Bourrée in 3") == ["Bourrée in 3"]   # general does NOT expand back
    assert _EQUIV_TO_CANON["Ronde de l'épine"] == "Branle de Noirmoutier"  # collapses at ingest
    print("data.py self-check OK")


def _scan_cli(root: str, out: str) -> None:
    single, combo, n_files, untagged, dropped = scan_genre_tags(root)
    counts = Counter(l for _, l in single)
    write_index(single, out)
    combo_out = os.path.join(os.path.dirname(out) or ".", "combos.csv")
    write_index(combo, combo_out)  # (path, full multi-dance tag) — held out of training

    print(f"{n_files} files scanned: {len(single)} single-dance, {len(combo)} combo "
          f"(held out), {untagged} untagged, {dropped} dropped (junk labels)")
    print(f"{len(counts)} distinct dances. Top 15:")
    for lab, n in counts.most_common(15):
        print(f"  {n:5d}  {lab}")
    tail = sum(1 for n in counts.values() if n < 5)
    print(f"{tail} dances have <5 tracks (dropped by train.py --min-per-class 5)")
    print(f"\nWrote {out} (training) and {combo_out} (combos, for whole-track validation)")
    print(f"Next: python src/train.py --index {out} --cache-dir data/cache")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Scan genre tags into an index CSV, or self-check.")
    ap.add_argument("--scan", metavar="DIR", nargs="+", help="audio root(s) to scan for genre tags")
    ap.add_argument("--out", default="data/tracks.csv")
    args = ap.parse_args()
    if args.scan:
        _scan_cli(args.scan, args.out)
    else:
        _selfcheck()
