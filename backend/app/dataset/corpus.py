"""Corpus loading.

Both pipelines ingest exactly this list of documents — the shared substrate of
the comparison.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from ..config import settings


@dataclass
class Document:
    doc_id: str
    title: str
    path: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


_HEADER_RE = re.compile(r"^#\s+(.*)$", re.MULTILINE)
_META_RE = re.compile(r"^(Document ID|Classification|Owner):\s*(.+)$", re.MULTILINE)


class CorpusError(RuntimeError):
    """The document folder is missing, empty or holds an unreadable file."""


def _parse(path: Path) -> Document:
    try:
        # utf-8-sig: Windows editors may start a file with a byte order mark,
        # which would otherwise hide the title on the first line.
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CorpusError(f"{path.name} is not valid UTF-8 text: {exc.reason}") from exc
    except OSError as exc:
        raise CorpusError(f"{path.name} could not be read: {exc.strerror}") from exc
    if not text.strip():
        raise CorpusError(f"{path.name} is empty")

    title_match = _HEADER_RE.search(text)
    title = title_match.group(1).strip() if title_match else path.stem

    metadata = {key.lower().replace(" ", "_"): value.strip() for key, value in _META_RE.findall(text)}

    return Document(
        doc_id=path.stem,
        title=title,
        path=path.name,
        text=text,
        metadata=metadata,
    )


def read_corpus(directory: Optional[Path] = None) -> List[Document]:
    """Read every markdown document now, sorted by filename for determinism."""
    directory = Path(directory or settings.documents_dir)
    if not directory.is_dir():
        raise CorpusError(f"Document directory not found: {directory}")

    documents = [_parse(p) for p in sorted(directory.glob("*.md"))]
    if not documents:
        raise CorpusError(f"No markdown documents found in {directory}")
    return documents


@lru_cache(maxsize=1)
def load_corpus() -> List[Document]:
    """The corpus, read once. A rebuild clears the cache to pick up changes."""
    return read_corpus()


def corpus_index() -> Dict[str, Document]:
    return {doc.doc_id: doc for doc in load_corpus()}
