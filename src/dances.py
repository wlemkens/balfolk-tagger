"""Domain dance-label configuration — loaded from dances.yaml (edit that file, not this one).

This module is a thin loader: it reads src/dances.yaml and exposes the config as the same
names other modules already import. data.py derives the lookups (_EQUIV_TO_CANON, expand_labels,
is_combo, ...) from these.

Three DISTINCT relationships (see dances.yaml for the details):
  * LABEL_ALIASES       same dance, different spelling — collapsed to the reference.
  * DANCE_EQUIVALENCE   different dances, identical music — collapsed to one class; at output the
                        canonical (first) is used (+ any existing non-first member).
  * DANCE_SUBSUMES      a specific that also counts as a general one — rare specifics fold into
                        the general for training; kept specifics also emit the general at output.
"""
from __future__ import annotations

import os

import yaml

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dances.yaml")
with open(_CFG_PATH, encoding="utf-8") as _f:
    _cfg = yaml.safe_load(_f) or {}

LABEL_ALIASES: dict[str, str] = dict(_cfg.get("aliases") or {})
DANCE_EQUIVALENCE: list[list[str]] = [list(g) for g in (_cfg.get("equivalence") or [])]
DANCE_SUBSUMES: dict[str, str] = dict(_cfg.get("subsumes") or {})
EXTRA_DANCES: list[str] = list(_cfg.get("extra_dances") or [])
NON_DANCE_TITLE_TAGS: set[str] = set(_cfg.get("non_dance_title_tags") or [])
DROP_LABELS: set[str] = set(_cfg.get("drop_labels") or [])          # moved here from data.py
MEDLEY_LABELS: set[str] = set(_cfg.get("medley_labels") or [])      # moved here from data.py
