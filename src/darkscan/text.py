"""Text normalization shared by training and inference.

The training data has a strong shortcut: none of the non-dark-pattern texts
contain a digit, while ~68% of the dark-pattern texts do. A model trained on
raw text partly learns "has a number -> dark pattern", which breaks on honest
copy like "Ships in 3-5 business days". Stripping numbers forces the model to
rely on the wording around them instead.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str, strip_digits: bool = True) -> str:
    """Normalize one UI text segment."""
    text = unicodedata.normalize("NFKC", str(text))
    if strip_digits:
        text = _NUMBER.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def normalize_many(texts: Iterable[str], strip_digits: bool = True) -> list[str]:
    """Vectorized version used inside the sklearn pipeline."""
    return [normalize(t, strip_digits=strip_digits) for t in texts]
