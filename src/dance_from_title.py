#!/usr/bin/env python3
"""Deterministic dance detection from a track TITLE — levels 2 & 3 of the lookup cascade.

The dance-resolution cascade (each level only runs if the previous found nothing):
  1. genre tag on the file            -> data.scan_genre_tags (this module doesn't touch it)
  2. dance name in brackets in title  -> resolve_title(...) 'title-bracket'
  3. dance name embedded in title     -> resolve_title(...) 'title-embed'
  4. web lookup                       -> web_lookup.py (only for what 2-3 miss)

Matching is token-based against the known vocabulary (tracks.csv/combos.csv) plus a small
synonym table for spellings that aren't verbatim (valse->Wals, gigue->Jig, ...):
  * the MOST SPECIFIC name wins — a title's tokens are matched against each vocab entry,
    and a longer entry subsumes a shorter one it contains ('Branles d'Ossau' over 'Branle',
    'Bourrée in 3' over 'Bourrée'). A light singular/plural fold catches 'branle d'Ossau'.
  * MEDLEYS — when a title names two+ distinct dances, they're combined into ONE medley
    tag joined with ' - ' (the vocab's medley separator, e.g. 'Scottish - Wals'), IN THE
    ORDER THEY APPEAR IN THE TITLE — order is meaningful (it's the play order in the track),
    so '(bourrée - wals)' stays 'Bourrée - Wals' and is never re-canonicalized to a vocab
    combo with a different order. Matching is against single-dance vocab entries only
    (existing combos are excluded so they can't impose their order). (';' is reserved for
    multiple-applicable dances, not medleys — see data.py — so this layer never emits it.)
Bracket matches score higher than embedded ones. None -> nothing found, drop to level 4.
"""
from __future__ import annotations

import re
import sys
import os
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import LABEL_ALIASES, MEDLEY_LABELS, is_combo, normalize_label
from dances import NON_DANCE_TITLE_TAGS

_NON_DANCE = {t.casefold() for t in NON_DANCE_TITLE_TAGS}


def _is_multi(tag: str) -> bool:
    """True if `tag` is a multi-DANCE combo (medley / 'A;B'), excluding single dances that
    is_combo also flags (the MEDLEY_LABELS names like 'Plinn'). Such combos are excluded from
    matching so they can't impose their dance order on a medley we build from the title."""
    return is_combo(tag) and tag not in MEDLEY_LABELS

# Spellings/language variants that aren't verbatim vocab entries -> canonical vocab dance.
SYNONYMS = {
    "Wals": ["wals", "valse", "vals", "valssi", "walzer", "walss"],  # 'wals' stems to 3 chars, below the single-token guard
    "Jig": ["gigue", "jig"],
    "Springlek": ["springdans"],
    "Schottis": ["reinländer", "reinlander", "rheinländer", "rheinlander"],
    "Scottish": ["scottisch", "schottisch", "schottische"],
    "Polska": ["polsk", "pols"],
    "Polka": ["polkett"],
    "Mars": ["marsch", "marske", "marche", "mars"],
}

# Small words carrying no dance identity — ignored when comparing token sets.
_STOP = {"de", "d", "du", "des", "la", "le", "les", "el", "en", "in", "et", "à", "a", "au",
         "aux", "of", "the", "und", "der", "die", "das", "van", "het", "een", "of"}

# Movement-qualifier tokens (Ton simpl/double, Bal, ...). Two dances whose token sets differ
# only by these are variants of the SAME dance, not distinct medley parts — so they collapse
# to the most specific single match rather than joining into a spurious 'A - B' medley.
_QUALIFIER_TOKS = {"ton", "simpl", "simple", "doubl", "double", "bal", "baleu"}

# Dance roots (already accent-folded/stemmed) that legitimately appear INSIDE a longer word —
# Nordic compound naming ('Orepolska', 'Kruspolskan'). Only these compound-match; matching every
# vocab name as a substring produces false positives ('Petricot' -> 'Tricot').
_COMPOUND_ROOTS = {"polska", "springlek", "schotti"}

_BRACKETS = re.compile(r"[(\[«\"“]([^)\]»\"”]+)[)\]»\"”]")
_TOKEN = re.compile(r"[0-9]+|[^\W\d_]+", re.UNICODE)


def brackets(title: str) -> list[str]:
    """Text inside (), [], «», or quotes — the deliberate 'this is the dance' tags."""
    return [m.strip() for m in _BRACKETS.findall(title) if m.strip()]


def _fold(w: str) -> str:
    """Lowercase + strip diacritics so 'Landler' matches 'Ländler', 'Rørospols'~'rorospols'."""
    w = unicodedata.normalize("NFKD", w.casefold())
    w = "".join(c for c in w if not unicodedata.combining(c))
    return w.replace("ø", "o").replace("æ", "ae").replace("ß", "ss")


def _stem(w: str) -> str:
    """Accent-fold + light singular/plural fold ('branles'->'branle', 'Ländler'->'landler')."""
    w = _fold(w)
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.isdigit() else w


def _tokens(s: str) -> list[tuple[str, int]]:
    """(stemmed_token, position) list, lowercased."""
    return [(_stem(m.group().lower()), m.start()) for m in _TOKEN.finditer(s)]


def _sig(tokens) -> set[str]:
    """Significant tokens: digits, or words >=3 chars, minus stop-words."""
    return {w for w in tokens if w not in _STOP and (w.isdigit() or len(w) >= 3)}


# Precomputed per-vocab significant-token sets are built lazily per call (vocab is small).

def find_dances(text: str, vocab: list[str]) -> tuple[list[str], str]:
    """All dances named in `text`, most-specific and de-subsumed, in order of appearance.

    Returns (dances, kind). kind is 'exact' (whole text is one vocab dance/alias), 'token'
    (matched by token overlap), 'synonym' (only via a spelling variant), or '' if empty.
    """
    t = normalize_label(text)
    singles = [v for v in vocab if not _is_multi(v)]   # match single dances; build medleys in title order
    vset = {v.casefold(): v for v in singles}
    canon = _ALIAS_CI.get(t.casefold(), t)
    if canon.casefold() in vset:
        return [vset[canon.casefold()]], "exact"
    if t.casefold() in vset:
        return [vset[t.casefold()]], "exact"

    toks = _tokens(t)
    tset = _sig(w for w, _ in toks)
    if not tset:
        return [], ""
    pos = {}
    for w, p in toks:
        pos.setdefault(w, p)

    vsigs = [(v, _sig(w for w, _ in _tokens(v))) for v in singles]
    single_toks = {next(iter(s)) for _, s in vsigs if len(s) == 1}  # tokens that ARE a whole dance name
    matches = []  # (dance, sig_set, position, kind)
    for v, vsig in vsigs:
        if not vsig:
            continue
        if len(vsig) >= 2:
            if vsig <= tset:  # every significant word of the (multi-word) dance is present
                matches.append((v, vsig, min(pos[w] for w in vsig), "token"))
        else:  # single significant token
            (only,) = tuple(vsig)
            if len(only) >= 4 and only in tset:                       # whole-word match
                matches.append((v, vsig, pos[only], "token"))
            elif only in _COMPOUND_ROOTS:                             # compound: root inside a longer word
                # (Orepolska, Kruspolskan) — but not inside a word that is itself a dance (Senpolska)
                host = next((w for w in tset if only in w and w != only and w not in single_toks), None)
                if host:
                    matches.append((v, vsig, pos[host], "token"))

    for dance, variants in SYNONYMS.items():
        if dance not in vocab:
            continue
        for var in variants:
            vs = _stem(var.lower())
            if vs in tset:
                matches.append((dance, {vs}, pos[vs], "synonym"))
                break

    # drop any match whose token-set is a proper subset of another's (keep the specific one)
    kept = [m for m in matches if not any(o is not m and m[1] < o[1] for o in matches)]
    # collapse movement-qualifier variants: matches with the same NON-qualifier 'base' are the
    # same dance (e.g. 'Gavotte des Montagnes - Ton simpl' vs '... Ton double') -> keep only the
    # most specific. Dances with different bases survive and may form a genuine medley.
    groups: dict[frozenset, tuple] = {}
    for m in kept:
        base = frozenset(m[1] - _QUALIFIER_TOKS)
        cur = groups.get(base)
        if cur is None or (len(m[1]), len(m[0])) > (len(cur[1]), len(cur[0])):
            groups[base] = m
    reps = sorted(groups.values(), key=lambda m: m[2])   # medley order = order of appearance
    if not reps:
        return [], ""
    dances = [m[0] for m in reps]
    kind = "synonym" if all(m[3] == "synonym" for m in reps) else "token"
    return dances, kind


_ALIAS_CI = {k.casefold(): v for k, v in LABEL_ALIASES.items()}


def _label_and_conf(dances: list[str], kind: str, base_single: float, base_medley: float) -> tuple[str, float]:
    medley = len(dances) > 1
    label = " - ".join(dances) if medley else dances[0]   # ' - ' = medley (one tag); ';' is not a medley
    conf = base_medley if medley else base_single
    if kind == "synonym":
        conf -= 0.05
    return label, round(conf, 2)


def resolve_title(title: str, vocab: list[str]) -> tuple[str, float, str] | None:
    """Run levels 2 then 3 on a title. Returns (label, confidence, source) or None.

    `label` is a single dance or a ';'-joined medley. source is 'title-bracket' or
    'title-embed'. Bracket content is checked first and scored higher. None -> level 4.
    """
    frags = brackets(title)
    for frag in frags:
        dances, kind = find_dances(frag, vocab)
        if dances:
            label, conf = _label_and_conf(dances, kind, 0.85, 0.72)
            return label, conf, "title-bracket"
    # a non-dance bracket tag ('(chanson)', '(a cappella)') marks a listening piece
    if "Geen dans" in vocab and any(f.strip().casefold() in _NON_DANCE for f in frags):
        return "Geen dans", 0.70, "title-bracket"
    dances, kind = find_dances(title, vocab)
    if dances:
        label, conf = _label_and_conf(dances, kind, 0.65, 0.55)
        return label, conf, "title-embed"
    return None


def _selfcheck() -> None:
    vocab = ["Mazurka", "Scottish", "Bourrée in 3", "Bourrée", "Wals", "Jig", "Polska",
             "Springlek", "Schottis", "Senpolska", "Gavotte de l'Aven", "Rond de Barbâtre",
             "Gavotte des montagnes", "Gavotte de Grenoble", "Mars", "Polka",
             "Branle", "Branles d'Ossau", "Mazurka - Wals", "Wals - Bourrée", "Ländler"]

    # accent-fold: 'Landler' (no umlaut) matches vocab 'Ländler'
    assert resolve_title("Landler 1702", vocab)[0] == "Ländler"
    # compound: a curated dance root inside a longer word matches ('Orepolska'/'Kruspolskan' -> Polska)
    assert resolve_title("Orepolska", vocab)[0] == "Polska"
    assert resolve_title("Kruspolskan efter Gotthard", vocab)[0] == "Polska"
    # but a non-root vocab name must NOT compound-match inside an unrelated word
    assert resolve_title("Petricot", vocab + ["Tricot"]) is None       # 'Tricot' not a compound root

    assert brackets("Amaris (gavotte de l'Aven - Slow)") == ["gavotte de l'Aven - Slow"]
    assert brackets('Bang "Rond De Barbâtre"') == ["Rond De Barbâtre"]

    # case-insensitive alias
    assert find_dances("Gavotte Caresse", vocab)[0] == ["Gavotte de Grenoble"]

    # SPECIFIC over generic, incl. singular/plural fold: 'branle d'Ossau' -> 'Branles d'Ossau'
    assert resolve_title("L'Aulhada (branle d'Ossau)", vocab) == ("Branles d'Ossau", 0.85, "title-bracket")
    # longest-first: 'Bourrée in 3' beats bare 'Bourrée'
    assert find_dances("a fine Bourrée in 3 here", vocab)[0] == ["Bourrée in 3"]

    # MEDLEY built from the components in TITLE ORDER (one ' - ' tag)
    assert resolve_title("Foo (Mazurka - Wals)", vocab)[0] == "Mazurka - Wals"
    assert resolve_title("Gastal (gavotte de l'Aven_wals 3t)", vocab)[0] == "Gavotte de l'Aven - Wals"
    assert resolve_title("La danse des cordes (polka, scottisch)", vocab)[0] == "Polka - Scottish"
    # ORDER is preserved from the title, NOT re-canonicalized to the vocab's 'Wals - Bourrée'
    assert resolve_title("La Marguetou (bourrée - wals)", vocab)[0] == "Bourrée - Wals"

    # QUALIFIER variants (Ton simpl/double, ...) collapse to one specific single, NOT a medley
    gv = ["Gavotte des montagnes", "Gavotte des Montagnes - Ton simpl",
          "Gavotte des montagnes Ton Simpl", "Gavotte des Montagnes - Ton double", "Wals"]
    r = resolve_title("BA.FNU (gavotte des montagnes ton simpl)", gv)
    assert r[0] in ("Gavotte des Montagnes - Ton simpl", "Gavotte des montagnes Ton Simpl"), r
    assert " - " not in r[0].replace(" - Ton", ""), r    # single dance, not a two-dance join
    # a real medley across DIFFERENT dances still joins
    assert resolve_title("(gavotte des montagnes ton simpl - wals)", gv)[0].endswith(" - Wals")

    # single embedded
    assert resolve_title("Polska efter Mjölnar Karl", vocab) == ("Polska", 0.65, "title-embed")
    assert resolve_title("Vals från Østerdalen", vocab)[0] == "Wals"          # synonym
    assert resolve_title("Senpolska fr.Gimdalen", vocab)[0] == "Senpolska"    # specific over 'Polska'

    # variant-fold alias into an existing class (spelling/spacing variant -> canonical vocab)
    assert find_dances("finskogpols", vocab + ["Finnskoggpols"])[0] == ["Finnskoggpols"]
    # non-dance bracket tag -> Geen dans (listening piece)
    assert resolve_title("Isabelle (chanson)", vocab + ["Geen dans"]) == ("Geen dans", 0.70, "title-bracket")
    assert resolve_title("Tune (a cappella)", vocab + ["Geen dans"])[0] == "Geen dans"

    # no dance -> None (drops to web lookup); short/noise words don't false-match
    assert resolve_title("Het noorden", vocab) is None
    assert resolve_title("Water", vocab) is None
    assert find_dances("a walse thing", vocab) == ([], "")   # 'walse' is not 'Wals'
    print("dance_from_title.py self-check OK")


if __name__ == "__main__":
    _selfcheck()
