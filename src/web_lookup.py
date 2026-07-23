#!/usr/bin/env python3
"""Suggest dances for UNTAGGED tracks via a cascade, into a verify queue.

The pipeline keys off each file's genre tag; files with no genre tag are dropped
(counted as `untagged` in data.scan_genre_tags) and never reviewed. This tool resolves
a dance for those tracks through a fallback cascade, cheapest level first:

  1. genre tag on the file            -> data.scan_genre_tags (already failed for this set)
  2. dance in brackets in the title   -> dance_from_title.resolve_title  (deterministic)
  3. dance embedded in the title      -> dance_from_title.resolve_title  (deterministic)
  4. web lookup                       -> Claude API + server-side web_search (needs a key)

Levels 2-3 are free and run first; only what they miss reaches the paid level 4. The
web search runs on Anthropic's infrastructure, so it isn't affected by local IP
throttling. Each guess (with its source level) goes into a queue CSV that src/verify.py
plays and you confirm/relabel — nothing is auto-tagged.

    # levels 2-3 only, no key — free, resolves ~15% of untagged tracks from the title:
    python src/web_lookup.py --roots ~/Music/workshop-source-data --no-web --out data/web_queue.csv

    # full cascade (level 4 for the rest):
    export ANTHROPIC_API_KEY=sk-ant-...        # or: ant auth login
    python src/web_lookup.py --roots ~/Music/workshop-source-data --out data/web_queue.csv --limit 20
    python src/verify.py data/web_queue.csv    # then confirm/relabel

Level-4 cost: one Claude API call (+ up to --max-searches web searches) per unresolved
track. Defaults to claude-opus-4-8; pass --model claude-haiku-4-5 to cut cost on a sweep.

Run with no args for the pure-logic self-check (no API key needed).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import _AUDIO_EXT, _ffprobe_genre, track_key
from dances import EXTRA_DANCES
from build_queue import confirmed_paths, write_queue
from verify import load_vocab, track_meta
from dance_from_title import resolve_title

CACHE_COLS = ["track_key", "artist", "title", "pred", "pred_conf", "top3", "source"]
DEFAULT_MODEL = "claude-haiku-4-5"
_UNKNOWN = "unknown"


# --- pure logic (self-checkable without network/audio/API key) ---------------

def answer_schema(vocab: list[str]) -> dict:
    """JSON-schema forcing the model's answer to a known dance (or 'unknown') + confidence."""
    return {
        "type": "object",
        "properties": {
            "dance": {"type": "string", "enum": list(dict.fromkeys(vocab)) + [_UNKNOWN]},
            "confidence": {"type": "number"},
        },
        "required": ["dance", "confidence"],
        "additionalProperties": False,
    }


def parse_answer(text: str, allowed: set[str]) -> tuple[str, float]:
    """Model's JSON answer -> (dance, confidence). Off-vocab or unparseable -> ('unknown', 0)."""
    try:
        data = json.loads(text)
        dance = str(data["dance"]).strip()
        conf = max(0.0, min(1.0, float(data["confidence"])))
    except (ValueError, KeyError, TypeError):
        return _UNKNOWN, 0.0
    return (dance, conf) if dance in allowed else (_UNKNOWN, 0.0)


def top3_field(dance: str, conf: float) -> str:
    """Single guess -> 'Name:0.60' for verify.py's [1-3] suggestion keys."""
    return f"{dance}:{conf:.2f}"


def build_prompt(artist: str, title: str) -> str:
    who = f"artist {artist!r}, title {title!r}" if artist else f"title {title!r} (artist unknown)"
    return (
        f"A balfolk music track: {who}. Balfolk pieces are each danced as a specific "
        "dance (e.g. Mazurka, Scottish, Bourrée, Wals, Polka, An Dro...). Use web search "
        "to find what dance this recording is played for — check the band's Bandcamp/site, "
        "reviews, setlists, or dance databases. Then answer with the single best-matching "
        "dance from the allowed list, or 'unknown' if you can't determine it or it's a "
        "listening piece rather than a dance. Set confidence 0-1 for how sure you are."
    )


# --- untagged discovery ------------------------------------------------------

def untagged_files(roots, workers: int = 8) -> list[str]:
    """Paths under `roots` whose genre tag is empty (same read path as the scanner)."""
    roots = [roots] if isinstance(roots, str) else list(roots)
    files = [os.path.join(dp, f)
             for r in roots for dp, _, fs in os.walk(os.path.expanduser(r)) for f in fs
             if os.path.splitext(f)[1].lower() in _AUDIO_EXT]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        genres = list(ex.map(_ffprobe_genre, files))
    return [p for p, g in zip(files, genres) if not (g or "").strip()]


# --- Claude lookup -----------------------------------------------------------

def _web_search_tool(model: str, max_searches: int) -> dict:
    """Pick the web_search variant the model supports. The dynamic-filtering _20260209 needs
    Opus 4.6+/Sonnet 5/4.6/Fable; Haiku 4.5 and older use the basic _20250305."""
    dyn = any(k in model for k in ("opus-4-6", "opus-4-7", "opus-4-8",
                                    "sonnet-5", "sonnet-4-6", "fable-5", "mythos-5"))
    typ = "web_search_20260209" if dyn else "web_search_20250305"
    return {"type": typ, "name": "web_search", "max_uses": max_searches}


def make_classifier(client, vocab: list[str], model: str, max_searches: int = 5):
    """Return classify(artist, title) -> (dance, confidence) using Claude + web_search.

    dance is always a member of `vocab` or 'unknown'. Raises on API failure so the
    caller can skip (and not cache) that track.
    """
    schema = answer_schema(vocab)
    allowed = set(schema["properties"]["dance"]["enum"])
    web_search = _web_search_tool(model, max_searches)

    def classify(artist: str, title: str) -> tuple[str, float]:
        messages = [{"role": "user", "content": build_prompt(artist, title)}]
        resp = None
        for _ in range(4):  # server-tool loop can pause_turn; resume until it settles
            resp = client.messages.create(
                model=model, max_tokens=1024,
                tools=[web_search],
                output_config={"format": {"type": "json_schema", "schema": schema}},
                messages=messages,
            )
            if resp.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": resp.content})
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return parse_answer(text, allowed)

    return classify


# --- cache -------------------------------------------------------------------

def load_cache(path: str) -> dict[str, dict]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {r["track_key"]: r for r in csv.DictReader(f)}


def save_cache(path: str, cache: dict[str, dict]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CACHE_COLS)
        w.writeheader()
        w.writerows(cache.values())


# --- driver ------------------------------------------------------------------

def lookup(paths, vocab, cache, classify=None, sleep=0.0, log=print):
    """Resolve each uncached path via the cascade -> verify-queue rows. Mutates `cache`.

    Per track: levels 2-3 (dance_from_title.resolve_title, deterministic) run first; only
    if they miss and `classify` is given does level 4 (the Claude API) run. `classify=None`
    is title-only mode — no web/key — where an unresolved track is skipped and left
    UNCACHED so a later web run can still resolve it. Level-4 'unknown' is cached (empty
    pred) so it isn't re-queried. Auth errors abort; other level-4 errors skip (uncached).
    """
    rows = []
    for i, p in enumerate(paths):
        key = track_key(p)
        cached = cache.get(key)
        if cached is None:
            title, artist = track_meta(p)
            hit = resolve_title(title, vocab)                 # levels 2-3
            if hit:
                dance, conf, source = hit
            elif classify is not None:                        # level 4
                try:
                    dance, conf = classify(artist, title)
                except anthropic.AuthenticationError:
                    raise
                except Exception as e:
                    log(f"  web lookup failed ({os.path.basename(p)}): {e}")
                    continue                                  # don't cache a failed lookup
                source = "web"
                if sleep:
                    time.sleep(sleep)
            else:
                continue                                      # title-only mode, unresolved -> skip
            pred = "" if dance == _UNKNOWN else dance
            cached = cache[key] = {"track_key": key, "artist": artist, "title": title,
                                   "pred": pred,
                                   "pred_conf": f"{conf:.2f}" if pred else "",
                                   "top3": top3_field(dance, conf) if pred else "",
                                   "source": source}
        if cached["pred"]:  # a guess (fresh or cached) -> queue row
            rows.append({"path": p, "tag_label": "", "pred": cached["pred"],
                         "pred_conf": cached["pred_conf"], "top3": cached["top3"],
                         "source": cached.get("source") or "web"})
        if (i + 1) % 50 == 0:
            log(f"  {i + 1}/{len(paths)} processed, {len(rows)} with a guess", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, help="audio root(s) to scan for untagged tracks")
    ap.add_argument("--index", nargs="+", default=["data/tracks.csv", "data/combos.csv"],
                    help="index CSV(s) supplying the known-dance vocabulary")
    ap.add_argument("--verified", default="data/verified.csv", help="confirmed ledger to exclude")
    ap.add_argument("--out", default="data/web_queue.csv")
    ap.add_argument("--cache", default="data/web_cache.csv", help="reuse prior lookups ('' to disable)")
    ap.add_argument("--limit", type=int, help="only process the first N untagged tracks")
    ap.add_argument("--no-web", action="store_true",
                    help="levels 2-3 only (dance from the title); no API key needed")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Claude model (claude-haiku-4-5 is cheaper)")
    ap.add_argument("--max-searches", type=int, default=5, help="max web searches per track")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls")
    args = ap.parse_args()

    vocab = load_vocab(args.index)
    if not vocab:
        ap.error(f"no dance vocabulary loaded from {args.index} — build the index first (python src/data.py --scan ...)")
    vocab += [d for d in EXTRA_DANCES if d not in vocab]  # recognize dances not yet in the data
    paths = untagged_files(args.roots)
    print(f"{len(paths)} untagged tracks found; vocabulary has {len(vocab)} dances")
    if args.limit:
        paths = paths[:args.limit]

    classify = None
    if not args.no_web:  # level 4 needs the API; --no-web stops at levels 2-3
        client = anthropic.Anthropic()  # key from ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / ant profile
        if client.api_key is None and client.auth_token is None:
            ap.error("No Claude API credentials — set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN), "
                     "or pass --no-web for the title-only levels.")
        classify = make_classifier(client, vocab, args.model, args.max_searches)

    cache = load_cache(args.cache)
    try:
        rows = lookup(paths, vocab, cache, classify=classify, sleep=args.sleep)
    except anthropic.AuthenticationError:
        save_cache(args.cache, cache)  # keep whatever completed before the failure
        ap.error("Claude API auth failed — set ANTHROPIC_API_KEY (or run `ant auth login`).")
    save_cache(args.cache, cache)

    n = write_queue(rows, args.out, confirmed_paths(args.verified))
    from collections import Counter
    by_src = Counter(r["source"] for r in rows)
    print(f"wrote {n} tracks to {args.out} (from {len(rows)} guessed of {len(paths)} processed, "
          f"already-confirmed excluded)")
    print(f"  by level: {dict(by_src)}")
    print(f"Next: python src/verify.py {args.out}")


def _selfcheck():
    vocab = ["Mazurka", "Scottish", "Bourrée", "Bourrée in 3", "Wals"]

    # schema: dance constrained to vocab + 'unknown', dedup preserved
    sch = answer_schema(["Wals", "Wals", "Mazurka"])
    assert sch["properties"]["dance"]["enum"] == ["Wals", "Mazurka", "unknown"], sch
    assert sch["additionalProperties"] is False

    allowed = {"Mazurka", "Scottish", _UNKNOWN}
    assert parse_answer('{"dance": "Mazurka", "confidence": 0.8}', allowed) == ("Mazurka", 0.8)
    assert parse_answer('{"dance": "Mazurka", "confidence": 1.7}', allowed) == ("Mazurka", 1.0)  # clamped
    assert parse_answer('{"dance": "Polka", "confidence": 0.9}', allowed) == (_UNKNOWN, 0.0)  # off-vocab
    assert parse_answer("not json", allowed) == (_UNKNOWN, 0.0)
    assert parse_answer('{"dance": "unknown", "confidence": 0.1}', allowed) == (_UNKNOWN, 0.1)

    assert top3_field("Mazurka", 0.6) == "Mazurka:0.60"

    # web_search variant is model-gated: dynamic-filtering for Opus/Sonnet, basic for Haiku
    assert _web_search_tool("claude-haiku-4-5", 5)["type"] == "web_search_20250305"
    assert _web_search_tool("claude-opus-4-8", 5)["type"] == "web_search_20260209"
    assert "artist 'Naragonia'" in build_prompt("Naragonia", "X") and "web search" in build_prompt("", "X")

    # cascade driver. vocab lets levels 2-3 resolve from the title (track_meta -> filename stem).
    voc = ["Mazurka", "Scottish", "Polska", "Wals"]
    quiet = lambda *a, **k: None

    # level 4: title has no dance -> classify (web) is called
    classify = lambda a, t: {"nothing here": ("Mazurka", 0.9), "also nothing": (_UNKNOWN, 0.0)}[t]
    cache: dict = {}
    rows = lookup(["/m/nothing here.mp3"], voc, cache, classify=classify, log=quiet)
    assert rows == [{"path": "/m/nothing here.mp3", "tag_label": "", "pred": "Mazurka",
                     "pred_conf": "0.90", "top3": "Mazurka:0.90", "source": "web"}], rows
    rows = lookup(["/m/also nothing.mp3"], voc, cache, classify=classify, log=quiet)
    assert rows == [] and cache[track_key("/m/also nothing.mp3")]["pred"] == "", cache  # web 'unknown' cached

    # levels 2-3 win before level 4: a title with a dance never calls classify
    boom = lambda a, t: (_ for _ in ()).throw(AssertionError("level 4 ran despite a title match"))
    rows = lookup(["/m/Polska efter Erik.mp3"], voc, {}, classify=boom, log=quiet)
    assert rows and rows[0]["pred"] == "Polska" and rows[0]["source"] == "title-embed", rows

    # title-only mode (classify=None): resolvable title -> row; unresolvable -> skipped, uncached
    c2: dict = {}
    rows = lookup(["/m/Scottish du coin.mp3", "/m/nothing here.mp3"], voc, c2, classify=None, log=quiet)
    assert [r["pred"] for r in rows] == ["Scottish"], rows
    assert track_key("/m/nothing here.mp3") not in c2, "unresolved title-only track must stay uncached"

    # cache hit skips resolution entirely (boom would fire if level 4 ran); returns cached row
    rows = lookup(["/m/nothing here.mp3"], voc, cache, classify=boom, log=quiet)
    assert rows and rows[0]["pred"] == "Mazurka", rows  # served from cache, no call

    # auth errors abort rather than being swallowed as a per-track skip
    def auth_boom(a, t):
        raise anthropic.AuthenticationError.__new__(anthropic.AuthenticationError)
    try:
        lookup(["/m/nothing at all.mp3"], voc, {}, classify=auth_boom, log=quiet)
        raise AssertionError("expected AuthenticationError to propagate")
    except anthropic.AuthenticationError:
        pass
    print("web_lookup.py self-check OK")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        _selfcheck()
