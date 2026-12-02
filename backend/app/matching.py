"""Whole-term matching for identifiers and names.

A plain substring test confuses identifiers that share a prefix: ``C-31`` occurs
inside ``C-3120``. A term matches here only when no letter or digit touches either
end of it, so punctuation, possessives and compounds ("C-31-based") still match,
as does the plural of a term ending in a digit ("the C-31s").
"""

from __future__ import annotations

import re


def contains_term(text: str, term: str) -> bool:
    """True when ``term`` occurs in ``text`` as a whole term.

    Case-sensitive: callers pass both arguments in the same case.
    """
    if not term:
        return False
    plural = "s?" if term[-1].isdigit() else ""
    pattern = rf"(?<![^\W_]){re.escape(term)}{plural}(?![^\W_])"
    return re.search(pattern, text) is not None
