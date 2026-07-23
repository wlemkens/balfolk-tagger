"""Find duplicate RECORDINGS by acoustic fingerprint (chromaprint / fpcalc), not by name.
Same recording re-encoded/re-ripped under a different filename or format is detected; a live
vs studio take of the same tune is NOT (different audio -> kept, it's useful augmentation).

Policy for this dataset:
  * balfolk-source-data is the REFERENCE library. It should contain no duplicates within itself
    (reported if it does), and its copies are never proposed for removal.
  * workshop-source-data holds working copies. When a recording also exists in balfolk, the
    WORKSHOP copy is the removable one. Workshop-only duplicates keep a single copy (FLAC preferred).

Detection = near-equal duration (mp3 padding drifts it a second or two) AND low fingerprint bit
error rate (BER) after sliding a small offset. Same recording: BER ~0.07-0.24; different
master/rip of the same recording: up to ~0.30; a different performance or tune: ~0.44+.

Fingerprints are cached (keyed by path+mtime) so only the first scan pays the fpcalc cost.

    python src/find_dupes.py                 # report; writes the workshop removal list
    python src/find_dupes.py --delete        # move the listed workshop copies to a trash dir
    python src/find_dupes.py --self-check
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from data import _AUDIO_EXT

REFERENCE_ROOT = os.path.expanduser("~/Music/balfolk-source-data")   # never removed; must be unique
DEDUP_ROOTS = [os.path.expanduser("~/Music/workshop-source-data")]   # removable copies live here
CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fp_cache.pkl")
REMOVE_LIST = os.path.join(os.path.dirname(__file__), "..", "data", "workshop_dupes_to_remove.txt")
TAG_CONFLICTS = os.path.join(os.path.dirname(__file__), "..", "data", "tag_conflicts.txt")
DUP_MANIFEST = os.path.join(os.path.dirname(__file__), "..", "data", "dup_groups.json")
TRASH_DIR = os.path.expanduser("~/Music/.dupe-trash")

FP_SECONDS = 120     # fingerprint the first N seconds; enough to identify, bounds fpcalc cost
DUR_TOL = 3.0        # seconds; encoder padding + trims drift the same recording this much
MAX_OFF = 15         # fingerprint-frame offsets to slide when aligning (a frame ~0.12 s)
BER_MAX = 0.32       # <= this: same recording. Different performance/tune sits at ~0.44+.
GRAY_MAX = 0.42      # BER_MAX..this: ambiguous (borderline master/rip) -> reported for review

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)   # byte -> popcount


def fpcalc(path: str):
    """(fingerprint as uint32 array, duration seconds) or (None, None) on failure."""
    try:
        out = subprocess.run(["fpcalc", "-raw", "-length", str(FP_SECONDS), path],
                             capture_output=True, text=True, timeout=90)
        d = dict(l.split("=", 1) for l in out.stdout.strip().splitlines() if "=" in l)
        fp = np.array([int(x) for x in d["FINGERPRINT"].split(",")], dtype=np.uint32)
        return fp, float(d["DURATION"])
    except Exception:
        return None, None


def best_ber(a: np.ndarray, b: np.ndarray) -> float:
    """Lowest bit-error-rate between two raw fingerprints, sliding a small alignment offset to
    absorb the intro-trim difference between two rips of the same recording."""
    return min(_ber_at(a, b, o) for o in range(-MAX_OFF, MAX_OFF + 1))


def _ber_at(a: np.ndarray, b: np.ndarray, off: int) -> float:
    x, y = (a[off:], b) if off >= 0 else (a, b[-off:])
    n = min(len(x), len(y))
    if n < 50:
        return 1.0
    xor = np.bitwise_xor(x[:n], y[:n]).view(np.uint8)
    return float(_POP[xor].sum()) / (32 * n)


def cached_fingerprints(files, workers: int = 12) -> tuple[dict, dict]:
    """{path: fp}, {path: duration}. Reuses cached entries whose mtime is unchanged; fpcalc's
    only the rest, then rewrites the cache."""
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
    todo = [p for p in files if cache.get(p, (None,))[0] != _mtime(p)]
    if todo:
        print(f"fingerprinting {len(todo)} new/changed files (of {len(files)})...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for p, (fp, dur) in zip(todo, ex.map(fpcalc, todo)):
                cache[p] = (_mtime(p), fp, dur)
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(CACHE_PATH, "wb") as f:
            pickle.dump(cache, f)
    fps = {p: cache[p][1] for p in files if cache[p][1] is not None}
    durs = {p: cache[p][2] for p in files if cache[p][1] is not None}
    return fps, durs


def _mtime(p: str) -> float:
    try:
        return os.path.getmtime(p)
    except OSError:
        return -1.0


def _files(roots) -> list[str]:
    return [os.path.join(dp, f)
            for r in roots for dp, _, fs in os.walk(r) for f in fs
            if os.path.splitext(f)[1].lower() in _AUDIO_EXT]


def cluster(files, fps, durs):
    """Union-find over duration-gated fingerprint matches. Returns (clusters, gray_pairs):
    clusters = lists of same-recording paths; gray_pairs = (p, q, ber) borderline matches."""
    order = sorted((p for p in files if fps.get(p) is not None), key=lambda p: durs[p])
    idx = {p: i for i, p in enumerate(order)}
    parent = list(range(len(order)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    gray = []
    for i in range(len(order)):
        pi = order[i]
        for j in range(i + 1, len(order)):
            pj = order[j]
            if durs[pj] - durs[pi] > DUR_TOL:
                break
            ber = best_ber(fps[pi], fps[pj])
            if ber <= BER_MAX:
                parent[find(i)] = find(j)
            elif ber <= GRAY_MAX:
                gray.append((pi, pj, ber))

    groups: dict[int, list] = {}
    for i in range(len(order)):
        groups.setdefault(find(i), []).append(order[i])
    clusters = [sorted(g) for g in groups.values() if len(g) > 1]
    # only surface gray pairs that aren't already resolved into the same confident cluster
    of = {p: find(idx[p]) for p in order}
    gray = [(p, q, b) for p, q, b in gray if of[p] != of[q]]
    return clusters, gray


def read_genre(path: str) -> list[str]:
    """Genre tag(s) as a list ([] if none/unreadable)."""
    import mutagen
    try:
        f = mutagen.File(path, easy=True)
        if f is None or not f.tags:
            return []
        return [g for g in f.tags.get("genre", []) if g and g.strip()]
    except Exception:
        return []


def write_genre(path: str, labels: list[str]) -> None:
    import mutagen
    f = mutagen.File(path, easy=True)
    if f is None:
        raise ValueError("unsupported by mutagen")
    if f.tags is None:
        f.add_tags()
    f["genre"] = labels
    f.save()


def tag_action(removed_genre, keep_genre) -> str:
    """What to do with a duplicate's genre before removing it, so no dance label is lost:
      'move'     - keeper already has these labels (or the copy has none) -> just remove the copy
      'transfer' - keeper is untagged but the copy carries labels -> copy them to the keeper first
      'hold'     - both tagged and they DIFFER -> keep the copy (don't remove), flag for the human
    """
    removed, keep = set(removed_genre), set(keep_genre)
    if not removed or removed <= keep:
        return "move"
    if not keep:
        return "transfer"
    return "hold"


def _in_reference(path: str) -> bool:
    return os.path.abspath(path).startswith(os.path.abspath(REFERENCE_ROOT) + os.sep)


def _keep_rank(path: str):
    """Sort key for choosing which workshop copy to keep when there's no reference copy:
    FLAC first (best quality), then the shortest path (usually the tidiest location)."""
    return (0 if path.lower().endswith(".flac") else 1, len(path), path)


def analyze(clusters):
    """-> (ref_dupes, removable, workshop_keep). ref_dupes: clusters with >=2 reference copies.
    removable: workshop paths to delete. workshop_keep: {removable_path: kept_reference_path}."""
    ref_dupes, removable, kept_for = [], [], {}
    for cl in clusters:
        refs = [p for p in cl if _in_reference(p)]
        others = [p for p in cl if not _in_reference(p)]
        if len(refs) >= 2:
            ref_dupes.append(cl)
        if refs:                                   # reference copy exists -> drop all workshop copies
            keep = sorted(refs)[0]
            for p in others:
                removable.append(p); kept_for[p] = keep
        elif len(others) >= 2:                     # workshop-only dup -> keep one, drop the rest
            keep = min(others, key=_keep_rank)
            for p in others:
                if p != keep:
                    removable.append(p); kept_for[p] = keep
    return ref_dupes, removable, kept_for


def _self_check() -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2**32, size=400, dtype=np.uint64).astype(np.uint32)
    assert best_ber(a, a) == 0.0                                   # identical
    assert best_ber(a[5:], a[:-5].copy()) < 0.01                   # shifted identical -> aligns
    b = rng.integers(0, 2**32, size=400, dtype=np.uint64).astype(np.uint32)
    assert best_ber(a, b) > 0.40                                   # unrelated -> ~0.5

    # policy: reference copy present -> workshop copies removable, reference kept
    R = REFERENCE_ROOT + "/artist/album/03 Tune.mp3"
    W = DEDUP_ROOTS[0] + "/Artist/Tune (scottish)-Artist.flac"
    W2 = DEDUP_ROOTS[0] + "/Comp/03 Tune.mp3"
    ref_dupes, removable, kept = analyze([[R, W]])
    assert removable == [W] and kept[W] == R and ref_dupes == []
    # workshop-only cluster -> keep the FLAC, drop the mp3
    _, rem2, kept2 = analyze([[W, W2]])
    assert rem2 == [W2] and kept2[W2] == W
    # two reference copies -> flagged as within-reference duplicate
    rd, _, _ = analyze([[R, REFERENCE_ROOT + "/other/01 Tune.mp3"]])
    assert len(rd) == 1

    # tag transfer: don't lose a label when removing a duplicate
    assert tag_action(["Mazurka"], ["Mazurka"]) == "move"        # keeper already has it
    assert tag_action([], ["Mazurka"]) == "move"                 # copy has nothing to give
    assert tag_action(["Mazurka"], ["Mazurka", "Wals"]) == "move"  # keeper superset
    assert tag_action(["Mazurka"], []) == "transfer"             # keeper untagged -> copy label over
    assert tag_action(["Reel"], ["Scottish"]) == "hold"          # genuine disagreement -> keep both
    print("self-check OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fingerprint-based duplicate finder (balfolk = reference).")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--delete", action="store_true",
                    help=f"move the removable workshop copies to {TRASH_DIR} (reversible)")
    args = ap.parse_args()
    if args.self_check:
        _self_check()
        return

    files = _files([REFERENCE_ROOT] + DEDUP_ROOTS)
    print(f"{len(files)} audio files across reference + workshop")
    fps, durs = cached_fingerprints(files)
    print(f"{len(fps)} fingerprinted; clustering...")
    clusters, gray = cluster(files, fps, durs)
    ref_dupes, removable, kept_for = analyze(clusters)

    import json
    with open(DUP_MANIFEST, "w", encoding="utf-8") as f:
        json.dump({"groups": clusters}, f)
    print(f"wrote {len(clusters)} acoustic-dup groups to {os.path.relpath(DUP_MANIFEST)} "
          f"(training keeps one copy per group via data.collapse_duplicates)")

    def rel(p):
        return p.replace(os.path.expanduser("~/Music/"), "")

    print(f"\n=== {len(clusters)} duplicate clusters ===")
    print(f"within-balfolk duplicates : {len(ref_dupes)}  (expected: 0)")
    print(f"workshop copies removable : {len(removable)}")
    print(f"borderline pairs to review: {len(gray)}\n")

    if ref_dupes:
        print("--- DUPLICATES INSIDE balfolk-source-data (reference should be unique) ---")
        for cl in ref_dupes:
            for p in [x for x in cl if _in_reference(x)]:
                print(f"    {rel(p)}")
            print()

    with open(REMOVE_LIST, "w", encoding="utf-8") as f:
        for p in removable:
            f.write(p + "\n")
    print(f"workshop removal list written to {os.path.relpath(REMOVE_LIST)} ({len(removable)} files)")

    if gray:
        print("\n--- BORDERLINE (review; not in removal list) ---")
        for p, q, b in sorted(gray, key=lambda t: t[2])[:20]:
            print(f"  BER {b:.2f}  {rel(p)}  <>  {rel(q)}")

    if args.delete:
        os.makedirs(TRASH_DIR, exist_ok=True)
        moved = transferred = held = 0
        conflicts = []
        for p in removable:
            keep = kept_for[p]
            action = tag_action(read_genre(p), read_genre(keep))
            if action == "transfer":
                write_genre(keep, read_genre(p))
                transferred += 1
            elif action == "hold":
                conflicts.append((keep, read_genre(keep), p, read_genre(p)))
                held += 1
                continue                    # keep the copy so its differing label isn't lost
            dest = os.path.join(TRASH_DIR, rel(p).replace(os.sep, "__"))
            shutil.move(p, dest)
            moved += 1
        print(f"\nmoved {moved} copies to {TRASH_DIR}; transferred {transferred} tags to keepers; "
              f"held {held} conflicts (kept in place)")
        if conflicts:
            with open(TAG_CONFLICTS, "w", encoding="utf-8") as f:
                for keep, gk, p, gp in conflicts:
                    f.write(f"KEEP {rel(keep)}\n    tags: {'; '.join(gk)}\n"
                            f"HELD {rel(p)}\n    tags: {'; '.join(gp)}\n\n")
            print(f"conflicts written to {os.path.relpath(TAG_CONFLICTS)} — resolve by hand")
    else:
        print("\n(dry run — nothing deleted. Re-run with --delete to transfer tags + move copies.)")


if __name__ == "__main__":
    main()
