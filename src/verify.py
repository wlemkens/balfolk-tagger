"""Interactive track-label verifier: listen, confirm, relabel, skip.

    python src/verify.py data/queue.csv

Consumes a queue CSV (from src/build_queue.py): columns path, tag_label, pred,
pred_conf, top3, source. Plays each track with mpv (controlled over its IPC socket)
and shows the assigned label + how confident the network is. Keys:

    space  play/pause          l  relabel (existing name or a new one)
    f / →  seek +N seconds     c  confirm (assign label if unset; write tag + ledger)
    b / ←  seek -N seconds     p  previous track (revise its decision)
    s      skip (no record)    q  quit

Confirmed decisions go to data/verified.csv (upsert by path) AND, unless --no-tags,
into the file's genre tag in place via mutagen. Confirmed tracks are hidden from
future queues. Startup loads no model — confidence is precomputed in the queue.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import termios
import time
import tty

from data import track_key

VERIFIED_COLS = ["path", "label", "confirmed", "ts"]


def _abs(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


# --- pure logic (self-checkable without audio/mpv) ---------------------------

def conf_bar(conf, width: int = 8) -> str:
    """A textual confidence meter, e.g. '0.82 ██████░░'. None/blank -> 'n/a'."""
    if conf in (None, ""):
        return "n/a"
    c = max(0.0, min(1.0, float(conf)))
    n = int(round(c * width))
    return f"{c:.2f} " + "█" * n + "░" * (width - n)


def parse_suggestions(top3: str) -> list[tuple[str, str]]:
    """'Wals:0.88; Mazurka:0.1' -> [('Wals','0.88'), ('Mazurka','0.1')].

    Tolerant: entries that aren't 'name:prob' (e.g. a medley sequence) are skipped, so
    number-key selection is simply unavailable for them rather than erroring.
    """
    out = []
    for part in (top3 or "").split(";"):
        part = part.strip()
        if ":" not in part:
            continue
        name, _, prob = part.rpartition(":")
        name, prob = name.strip(), prob.strip()
        try:
            float(prob)
        except ValueError:
            continue
        if name:
            out.append((name, prob))
    return out


def load_verified(path: str) -> dict[str, dict]:
    """Ledger as {abs_path: row}. Missing file -> empty."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {_abs(r["path"]): r for r in csv.DictReader(f)}


def upsert(ledger: dict[str, dict], path: str, label: str, ts: str) -> dict[str, dict]:
    """Insert/overwrite a confirmed decision keyed by absolute path."""
    ledger[_abs(path)] = {"path": path, "label": label, "confirmed": "1", "ts": ts}
    return ledger


def save_verified(path: str, ledger: dict[str, dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=VERIFIED_COLS)
        w.writeheader()
        w.writerows(ledger.values())


def load_queue(queue_csv: str, confirmed: set[str]) -> list[dict]:
    """Drop rows already confirmed. `confirmed` holds track_key()s (root-insensitive), so a
    track confirmed as one copy is skipped even if the queue lists its twin under another root."""
    with open(queue_csv, newline="") as f:
        return [r for r in csv.DictReader(f) if track_key(r["path"]) not in confirmed]


def load_vocab(index_csvs: list[str]) -> list[str]:
    """Distinct dance labels (sorted) for relabel tab-completion."""
    vocab = set()
    for idx in index_csvs:
        if os.path.exists(idx):
            with open(idx, newline="") as f:
                vocab |= {r["dance"] for r in csv.DictReader(f) if r.get("dance")}
    return sorted(vocab)


def track_meta(path: str) -> tuple[str, str]:
    """(title, artist) from the file's tags; falls back to the filename stem / '' if untagged
    or unreadable — so the constant-refresh UI never has to be selected with the mouse."""
    title = os.path.splitext(os.path.basename(path))[0]
    artist = ""
    try:
        import mutagen
        f = mutagen.File(path, easy=True)
        if f:
            title = (f.get("title") or [title])[0]
            artist = (f.get("artist") or [""])[0]
    except Exception:
        pass
    return title, artist


def _clip_cmd():
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


def copy_to_clipboard(text: str) -> bool:
    """Pipe text to whatever clipboard tool exists. False if none installed / it failed."""
    cmd = _clip_cmd()
    if not cmd:
        return False
    try:
        subprocess.run(cmd, input=text.encode(), timeout=2, check=True)
        return True
    except Exception:
        return False


def write_genre(path: str, label: str) -> None:
    """Set the genre tag in place (mutagen; only the tag block changes)."""
    import mutagen
    f = mutagen.File(path, easy=True)
    if f is None:
        raise ValueError(f"mutagen can't read {path}")
    f["genre"] = [label]
    f.save()


# --- mpv over its JSON IPC socket --------------------------------------------

class Mpv:
    def __init__(self, path: str, sock_path: str, extra=()):
        self.sock_path = sock_path
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        self.proc = subprocess.Popen(
            ["mpv", "--no-video", "--no-terminal", "--keep-open=yes",
             f"--input-ipc-server={sock_path}", *extra, path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.sock = self._connect()

    def _connect(self, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(self.sock_path)
                s.setblocking(False)
                return s
            except OSError:
                time.sleep(0.05)
        return None  # control unavailable; playback still runs

    def cmd(self, *args):
        if not self.sock:
            return
        try:
            self.sock.sendall((json.dumps({"command": list(args)}) + "\n").encode())
        except OSError:
            pass

    def get(self, prop):
        """Best-effort property read; returns value or None."""
        if not self.sock:
            return None
        rid = 1
        try:
            self.sock.sendall((json.dumps({"command": ["get_property", prop], "request_id": rid}) + "\n").encode())
        except OSError:
            return None
        deadline = time.time() + 0.2
        buf = b""
        while time.time() < deadline:
            r, _, _ = select.select([self.sock], [], [], 0.05)
            if not r:
                continue
            try:
                buf += self.sock.recv(65536)
            except OSError:
                break
            for line in buf.split(b"\n"):
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("request_id") == rid:
                    return msg.get("data") if msg.get("error") == "success" else None
        return None

    def close(self):
        try:
            if self.sock:
                self.sock.close()
        finally:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            if os.path.exists(self.sock_path):
                try:
                    os.unlink(self.sock_path)
                except OSError:
                    pass


# --- terminal input ----------------------------------------------------------

def getch(timeout: float | None):
    """One keypress (raw). Arrow keys -> 'LEFT'/'RIGHT'. None on timeout."""
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    if not r:
        return None
    ch = sys.stdin.read(1)
    if ch == "\x1b":  # escape sequence (arrow keys)
        r2, _, _ = select.select([sys.stdin], [], [], 0.01)
        seq = sys.stdin.read(2) if r2 else ""
        return {"[C": "RIGHT", "[D": "LEFT"}.get(seq, "ESC")
    return ch


def ask_label(vocab: list[str], current: str) -> str | None:
    """Cooked-mode prompt with tab-completion over vocab. Empty -> keep current."""
    import readline
    matches = []

    def completer(text, state):
        nonlocal matches
        if state == 0:
            matches = [v for v in vocab if v.lower().startswith(text.lower())]
        return matches[state] if state < len(matches) else None

    readline.set_completer(completer)
    readline.parse_and_bind("tab: complete")
    readline.set_completer_delims("")  # complete whole label, spaces included
    try:
        ans = input(f"  new label [{current}] (Tab completes, Enter keeps): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return ans or current


# --- rendering ---------------------------------------------------------------

def render(console, row, i, total, n_confirmed, cur_label, pos, dur, paused, prior,
           show_path=False, artist="", flash=""):
    from rich.panel import Panel
    from rich.text import Text

    fname = os.path.basename(row["path"])
    pred, tag = row.get("pred", ""), row.get("tag_label", "")
    t = Text()
    t.append(f"{fname}\n", style="bold")
    if artist:
        t.append(f"  {artist}\n", style="bold blue")
    if show_path:
        t.append(f"  {_abs(row['path'])}\n", style="dim")
    t.append(f"  source: {row.get('source','?')}    ", style="dim")
    clock = f"{int(pos)//60}:{int(pos)%60:02d}" + (f" / {int(dur)//60}:{int(dur)%60:02d}" if dur else "")
    t.append(f"{'❚❚' if paused else '▶'} {clock}\n\n", style="cyan")

    t.append("  assigned label: ", style="dim")
    t.append(f"{cur_label or '(none)'}\n", style="bold yellow")
    t.append("  network sees:    ", style="dim")
    mism = pred and tag and pred != tag
    t.append(f"{pred or '?'}  ", style="bold red" if mism else "bold green")
    t.append(f"conf {conf_bar(row.get('pred_conf'))}", style="")
    if mism:
        t.append("   ⚠ disagrees with tag", style="bold red")
    t.append("\n")
    sugg = parse_suggestions(row.get("top3", ""))
    if sugg:
        t.append("  suggestions:     ", style="dim")
        for n, (name, prob) in enumerate(sugg, 1):
            picked = name == cur_label
            t.append(f"[{n}] ", style="bold cyan")
            t.append(f"{name} ", style="bold yellow" if picked else "")
            t.append(f"{prob}   ", style="dim")
        t.append("\n")
    elif row.get("top3"):
        t.append(f"  top-3:           {row['top3']}\n", style="dim")
    if prior:
        t.append(f"\n  already confirmed as: {prior['label']} ({prior['ts']})\n", style="magenta")

    if flash:
        t.append(f"\n  {flash}\n", style="bold green")
    t.append("\n  [space] play/pause  [f/→ b/←] seek  [1-3] pick suggestion  [l] relabel  "
             "[c] confirm  [i] path  [t/a] copy title/band  [p] prev  [s] skip  [q] quit", style="dim")
    console.clear()
    console.print(Panel(t, title=f"verify  {i+1}/{total}   confirmed: {n_confirmed}",
                        border_style="cyan"))


# --- main loop ---------------------------------------------------------------

def run(args):
    from rich.console import Console
    console = Console()

    ledger = load_verified(args.verified)
    confirmed = {track_key(r["path"]) for r in ledger.values() if r.get("confirmed") in ("1", "True", "true")}
    queue = load_queue(args.queue, confirmed)
    if not queue:
        print("Queue empty (all tracks already confirmed?). Nothing to verify.")
        return
    vocab = load_vocab(args.index)
    sock_path = f"/tmp/verify-mpv-{os.getpid()}.sock"

    chosen: dict[int, str] = {}      # per-track working label (relabel overrides tag)
    meta_cache: dict[int, tuple] = {}  # per-track (title, artist), read once from tags
    i = 0
    show_path = False                # [i] toggles full-path display
    flash = ""                       # transient status line (e.g. "copied ...")
    mpv = None

    def open_track(idx):
        nonlocal mpv
        if mpv:
            mpv.close()
        mpv = Mpv(queue[idx]["path"], sock_path)

    old_term = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        open_track(i)
        while 0 <= i < len(queue):
            row = queue[i]
            if i not in meta_cache:
                meta_cache[i] = track_meta(row["path"])
            title, artist = meta_cache[i]
            cur = chosen.get(i, row.get("tag_label", ""))
            prior = ledger.get(_abs(row["path"]))
            paused = bool(mpv.get("pause"))
            render(console, row, i, len(queue),
                   sum(1 for r in ledger.values() if r.get("confirmed") == "1"),
                   cur, mpv.get("time-pos") or 0, mpv.get("duration") or 0, paused, prior,
                   show_path, artist, flash)

            key = getch(timeout=0.5)
            if key is None:
                continue  # refresh clock
            flash = ""    # any real keypress clears the previous status
            if key == "i":
                show_path = not show_path
            elif key == "t":
                flash = f"copied title: {title}" if copy_to_clipboard(title) \
                    else "no clipboard tool (install xclip / wl-clipboard)"
            elif key == "a":
                if not artist:
                    flash = "no artist tag on this file"
                elif copy_to_clipboard(artist):
                    flash = f"copied band: {artist}"
                else:
                    flash = "no clipboard tool (install xclip / wl-clipboard)"
            elif key == " ":
                mpv.cmd("cycle", "pause")
            elif key in ("f", "RIGHT"):
                mpv.cmd("seek", args.seek, "relative")
            elif key in ("b", "LEFT"):
                mpv.cmd("seek", -args.seek, "relative")
            elif key in ("1", "2", "3"):
                sugg = parse_suggestions(row.get("top3", ""))
                k = int(key) - 1
                if k < len(sugg):
                    chosen[i] = sugg[k][0]
            elif key == "l":
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
                new = ask_label(vocab, cur)
                tty.setcbreak(sys.stdin.fileno())
                if new:
                    chosen[i] = new
            elif key == "c":
                label = chosen.get(i) or row.get("tag_label") or row.get("pred") or ""
                if not label:
                    continue  # nothing to assign
                if not args.no_tags:
                    try:
                        write_genre(row["path"], label)
                    except Exception as e:
                        console.print(f"[red]tag write failed: {e}[/red]"); time.sleep(1.5)
                upsert(ledger, row["path"], label, time.strftime("%Y-%m-%d"))
                save_verified(args.verified, ledger)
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
    print(f"Done. {sum(1 for r in ledger.values() if r.get('confirmed') == '1')} confirmed "
          f"in {args.verified}.")


def _selfcheck():
    import tempfile
    assert conf_bar(None) == "n/a"
    assert conf_bar("") == "n/a"
    assert conf_bar(1.0) == "1.00 " + "█" * 8
    assert conf_bar(0.5).endswith("█" * 4 + "░" * 4)
    assert conf_bar(1.5).startswith("1.00")  # clamped

    assert parse_suggestions("Wals:0.88; Mazurka:0.1; Polka:0.05") == \
        [("Wals", "0.88"), ("Mazurka", "0.1"), ("Polka", "0.05")]
    assert parse_suggestions("Mazurka in 5/11:0.4") == [("Mazurka in 5/11", "0.4")]  # name has no colon
    assert parse_suggestions("") == []
    assert parse_suggestions("Ton Simpl -> Bal") == []  # medley_seq: not name:prob, skipped safely

    # unreadable path -> filename-stem fallback, empty artist (no crash)
    assert track_meta("/x/My Great Song.mp3") == ("My Great Song", "")

    with tempfile.TemporaryDirectory() as d:
        v = os.path.join(d, "verified.csv")
        led = {}
        upsert(led, "/m/a.mp3", "Polka", "2026-07-15")
        upsert(led, "/m/a.mp3", "Wals", "2026-07-15")   # overwrite, no dup
        upsert(led, "/m/b.mp3", "Jig", "2026-07-15")
        assert len(led) == 2 and led[_abs("/m/a.mp3")]["label"] == "Wals"
        save_verified(v, led)
        assert load_verified(v)[_abs("/m/b.mp3")]["label"] == "Jig"

        q = os.path.join(d, "queue.csv")
        with open(q, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["path", "tag_label", "pred", "pred_conf", "top3", "source"])
            w.writeheader()
            w.writerow({"path": "/m/a.mp3", "tag_label": "x", "pred": "", "pred_conf": "", "top3": "", "source": "s"})
            w.writerow({"path": "/m/c.mp3", "tag_label": "y", "pred": "", "pred_conf": "", "top3": "", "source": "s"})
        confirmed = {p for p, r in led.items() if r["confirmed"] == "1"}
        kept = load_queue(q, confirmed)
        assert [r["path"] for r in kept] == ["/m/c.mp3"], kept  # /m/a already confirmed -> excluded
    print("verify.py self-check OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queue", nargs="?", help="queue CSV from build_queue.py")
    ap.add_argument("--verified", default="data/verified.csv")
    ap.add_argument("--index", nargs="+", default=["data/tracks.csv", "data/combos.csv"],
                    help="index CSV(s) for relabel tab-completion vocabulary")
    ap.add_argument("--seek", type=float, default=10.0, help="seek step in seconds")
    ap.add_argument("--no-tags", action="store_true", help="do not write genre tags, only the ledger")
    ap.add_argument("--selfcheck", action="store_true", help="run pure-logic self-check and exit")
    args = ap.parse_args()
    if args.selfcheck:
        _selfcheck()
        return
    if not args.queue:
        ap.error("queue CSV required (or pass --selfcheck)")
    run(args)


if __name__ == "__main__":
    main()
