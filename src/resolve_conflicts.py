"""Interactive resolver for duplicate label conflicts: same recording, two different dance tags.

    python src/resolve_conflicts.py data/conflicts.csv

Input CSV (from find_dupes.py's conflict report): columns balfolk_path, balfolk_tag,
workshop_path, workshop_tag. Plays the track (they're the same audio) and shows both labels.
Sibling of verify.py — reuses its mpv playback, keypress and label-prompt. Keys:

    space  play/pause          1  keep the BALFOLK label
    f / →  seek +N seconds      2  keep the WORKSHOP label
    b / ←  seek -N seconds      3  set a label myself (Tab-completes vocab)
    p      previous item        4  clear BOTH labels (untag; neither is right)
    s      skip (no record)     q  quit

A chosen label is written to BOTH copies' genre tag (kept consistent); 'clear' removes the genre
tag from both files (they stay on disk, just untagged). Decisions are logged to
data/conflict_resolutions.csv (upsert by balfolk path) and resolved items are skipped next run.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import termios
import time
import tty

from data import expand_labels
# reuse the verify tool's building blocks verbatim
from verify import Mpv, _abs, ask_label, copy_to_clipboard, getch, load_vocab, track_meta

LEDGER_COLS = ["balfolk_path", "workshop_path", "action", "label", "ts"]


# --- pure logic (self-checkable without audio/mpv) ---------------------------

def split_tag(tag: str) -> list[str]:
    """A stored genre value -> list of labels (files may carry several, ';'-joined)."""
    return [t.strip() for t in (tag or "").split(";") if t.strip()]


def decide(key: str, balfolk_tag: str, workshop_tag: str, custom: str | None = None):
    """Key -> (action, labels) to apply. labels is the genre value list to write (empty for
    remove). Returns (None, None) when the key doesn't resolve (e.g. custom with no text)."""
    if key == "1":
        return "balfolk", split_tag(balfolk_tag)
    if key == "2":
        return "workshop", split_tag(workshop_tag)
    if key == "3":
        return ("custom", expand_labels(custom)) if custom else (None, None)
    if key == "4":
        return "clear", []
    return None, None


def load_ledger(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {_abs(r["balfolk_path"]): r for r in csv.DictReader(f)}


def save_ledger(path: str, ledger: dict[str, dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLS)
        w.writeheader()
        w.writerows(ledger.values())


def load_conflicts(csv_path: str, resolved: set[str]) -> list[dict]:
    """Rows from the conflicts CSV, dropping ones already in the ledger (by balfolk path)."""
    with open(csv_path, newline="") as f:
        return [r for r in csv.DictReader(f) if _abs(r["balfolk_path"]) not in resolved]


# --- effects -----------------------------------------------------------------

def set_genre(path: str, labels: list[str]) -> None:
    """Write the genre tag (labels=[] clears it, leaving the file untagged)."""
    import mutagen
    f = mutagen.File(path, easy=True)
    if f is None:
        raise ValueError(f"mutagen can't read {path}")
    if f.tags is None:
        f.add_tags()
    if labels:
        f["genre"] = labels
    elif "genre" in f:
        del f["genre"]
    f.save()


# --- rendering ---------------------------------------------------------------

def render(console, row, i, total, n_done, pos, dur, paused, prior, artist="", flash=""):
    from rich.panel import Panel
    from rich.text import Text

    t = Text()
    t.append(f"{os.path.basename(row['balfolk_path'])}\n", style="bold")
    if artist:
        t.append(f"  {artist}\n", style="bold blue")
    clock = f"{int(pos)//60}:{int(pos)%60:02d}" + (f" / {int(dur)//60}:{int(dur)%60:02d}" if dur else "")
    t.append(f"  {'❚❚' if paused else '▶'} {clock}   (same audio, two different tags)\n\n", style="cyan")

    t.append("  [1] balfolk: ", style="bold cyan")
    t.append(f"{row['balfolk_tag'] or '(none)'}\n", style="bold yellow")
    t.append("  [2] workshop: ", style="bold cyan")
    t.append(f"{row['workshop_tag'] or '(none)'}\n", style="bold yellow")
    t.append("  [3] set a label myself     [4] clear BOTH labels (untag)\n", style="dim")
    if prior:
        act = prior["action"]
        detail = f" -> {prior['label']}" if prior.get("label") else ""
        t.append(f"\n  already resolved: {act}{detail} ({prior['ts']})\n", style="magenta")
    if flash:
        t.append(f"\n  {flash}\n", style="bold green")
    t.append("\n  [space] play/pause  [f/→ b/←] seek  [1] balfolk  [2] workshop  [3] relabel  "
             "[4] clear both  [y] copy  [p] prev  [s] skip  [q] quit", style="dim")
    console.clear()
    console.print(Panel(t, title=f"resolve conflicts  {i+1}/{total}   done: {n_done}",
                        border_style="cyan"))


# --- main loop ---------------------------------------------------------------

def run(args):
    from rich.console import Console
    console = Console()

    ledger = load_ledger(args.ledger)
    queue = load_conflicts(args.conflicts, set(ledger))
    if not queue:
        print("No unresolved conflicts. Nothing to do.")
        return
    vocab = load_vocab(args.index)
    sock_path = f"/tmp/resolve-mpv-{os.getpid()}.sock"

    meta_cache: dict[int, tuple] = {}
    i = 0
    flash = ""
    mpv = None

    def open_track(idx):
        nonlocal mpv
        if mpv:
            mpv.close()
        mpv = Mpv(queue[idx]["balfolk_path"], sock_path)

    def apply(row, action, labels):
        # 'clear' -> labels is [] -> set_genre removes the tag; otherwise write the chosen label(s)
        for p in (row["balfolk_path"], row["workshop_path"]):
            if os.path.exists(p):
                set_genre(p, labels)

    old_term = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        open_track(i)
        while 0 <= i < len(queue):
            row = queue[i]
            if i not in meta_cache:
                meta_cache[i] = track_meta(row["balfolk_path"])
            _, artist = meta_cache[i]
            prior = ledger.get(_abs(row["balfolk_path"]))
            paused = bool(mpv.get("pause"))
            render(console, row, i, len(queue), len(ledger),
                   mpv.get("time-pos") or 0, mpv.get("duration") or 0, paused, prior, artist, flash)

            key = getch(timeout=0.5)
            if key is None:
                continue
            flash = ""
            if key == " ":
                mpv.cmd("cycle", "pause")
            elif key in ("f", "RIGHT"):
                mpv.cmd("seek", args.seek, "relative")
            elif key in ("b", "LEFT"):
                mpv.cmd("seek", -args.seek, "relative")
            elif key == "y":
                _, art = meta_cache[i]
                text = os.path.basename(row["balfolk_path"])
                flash = f"copied: {text}" if copy_to_clipboard(text) else "no clipboard tool"
            elif key in ("1", "2", "3", "4"):
                custom = None
                if key == "3":
                    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
                    custom = ask_label(vocab, row["balfolk_tag"])
                    tty.setcbreak(sys.stdin.fileno())
                action, labels = decide(key, row["balfolk_tag"], row["workshop_tag"], custom)
                if action is None:
                    continue
                try:
                    apply(row, action, labels)
                except Exception as e:
                    console.print(f"[red]failed: {e}[/red]"); time.sleep(1.5); continue
                ledger[_abs(row["balfolk_path"])] = {
                    "balfolk_path": row["balfolk_path"], "workshop_path": row["workshop_path"],
                    "action": action, "label": "; ".join(labels), "ts": time.strftime("%Y-%m-%d")}
                save_ledger(args.ledger, ledger)
                i += 1
                if i < len(queue):
                    open_track(i)
            elif key == "s":
                i += 1
                if i < len(queue):
                    open_track(i)
            elif key == "p":
                if i > 0:
                    i -= 1
                    open_track(i)
            elif key == "q":
                break
    finally:
        if mpv:
            mpv.close()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
    print(f"Done. {len(ledger)} resolutions in {args.ledger}.")


def _selfcheck():
    assert split_tag("Wals") == ["Wals"]
    assert split_tag("Rondeau en couple;Rondeau") == ["Rondeau en couple", "Rondeau"]
    assert split_tag("") == []
    assert decide("1", "Reel", "Scottish") == ("balfolk", ["Reel"])
    assert decide("2", "Reel", "Scottish") == ("workshop", ["Scottish"])
    assert decide("4", "Reel", "Scottish") == ("clear", [])
    assert decide("3", "Reel", "Scottish", custom=None) == (None, None)
    act, labs = decide("3", "Reel", "Scottish", custom="Mazurka")
    assert act == "custom" and "Mazurka" in labs
    # ledger skip: a resolved balfolk path is dropped from the queue
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "conflicts.csv")
        with open(c, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["balfolk_path", "balfolk_tag", "workshop_path", "workshop_tag"])
            w.writeheader()
            w.writerow({"balfolk_path": "/m/a.mp3", "balfolk_tag": "Reel", "workshop_path": "/w/a.mp3", "workshop_tag": "Scottish"})
            w.writerow({"balfolk_path": "/m/b.mp3", "balfolk_tag": "Jig", "workshop_path": "/w/b.mp3", "workshop_tag": "Polka"})
        led = os.path.join(d, "led.csv")
        save_ledger(led, {_abs("/m/a.mp3"): {"balfolk_path": "/m/a.mp3", "workshop_path": "/w/a.mp3",
                                             "action": "balfolk", "label": "Reel", "ts": "2026-07-23"}})
        kept = load_conflicts(c, set(load_ledger(led)))
        assert [r["balfolk_path"] for r in kept] == ["/m/b.mp3"], kept
    print("resolve_conflicts.py self-check OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conflicts", nargs="?", default="data/conflicts.csv",
                    help="conflicts CSV (balfolk_path, balfolk_tag, workshop_path, workshop_tag)")
    ap.add_argument("--ledger", default="data/conflict_resolutions.csv")
    ap.add_argument("--index", nargs="+", default=["data/tracks.csv", "data/combos.csv"],
                    help="index CSV(s) for relabel tab-completion vocabulary")
    ap.add_argument("--seek", type=float, default=10.0, help="seek step in seconds")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        _selfcheck()
        return
    run(args)


if __name__ == "__main__":
    main()
