"""Domain-expert-maintained dance label configuration — pure data, no logic.

Edit here as you learn the repertoire; data.py imports these and derives the lookups
(_EQUIV_TO_CANON, expand_labels, is_combo, ...) from them.

Three DISTINCT relationships — don't mix them up:
  * LABEL_ALIASES     same dance, different spelling. Collapsed to the reference; only the
                      reference is ever trained or written back. The variant never reappears.
  * DANCE_EQUIVALENCE different dances, identical music. Collapsed to one training class, but a
                      prediction EXPANDS back to every name (all are danceable). Symmetric.
  * DANCE_SUBSUMES    a specific dance that also counts as a more general one. The specific is
                      trained; the general is derived one-way at output. Asymmetric.
"""
from __future__ import annotations

# Canonical spelling / alias merges (applied before routing), from the domain expert.
# (Ridée trizek and the various Mazurka-in-N are NOT merged — confirmed distinct dances.)
LABEL_ALIASES = {
    "Kas Abarh": "Kas a-barh", "Kas a barh": "Kas a-barh",
    "Gavotte caresse": "Gavotte de Grenoble",       # same dance, different name
    "Ridée 6 temps": "Ridée", "Laridé 6 temps": "Ridée",  # note: Laridé 6 temps groups with Ridée
    "Laridé de Locminé": "Laridé",
    "Valse ecossaisse": "Wals écossaise", "Valse ecossaise": "Wals écossaise",
    "Gavotte des montagnes - Ton Simpl": "Gavotte de Montagnes Ton Simpl", "Gavotte des montagnes - Ton Simpl": "Gavotte de Montagnes Ton Simpl",
    "Gavotte des Montagnes - Ton double": "Gavotte de Montagnes Ton double", "Gavotte des montagnes - Ton double": "Gavotte de Montagnes Ton double",
}

# Musically indistinguishable dances: same structure, danceable as any name in the group.
# COLLAPSED to one training class (the first entry, the canonical); expand_labels() expands a
# prediction back to every name. Exact-match on the genre tag (case unified later by grouping);
# accents/apostrophes must match.
DANCE_EQUIVALENCE = [
    ("Branle de Noirmoutier", "Branle de l'épine", "Ronde de l'épine"),
    ("Contradans", "Tovercirkel"),
]

# Subsumption: a specific dance that ALSO counts as a more general one. The specific stays its
# own training class; the general is derived at output, never trained. specific -> general.
DANCE_SUBSUMES = {
    "Bourrée de la Grand Potterie": "Bourrée in 3",
    "Montagnarde": "Bourrée in 3",
    "La Gavre": "Jig",
    "Sbrando": "Tovercirkel",
}
