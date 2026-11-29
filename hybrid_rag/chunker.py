"""Recursive character chunking with overlap, done per page so every chunk keeps a page citation."""
import re
from dataclasses import dataclass, asdict

from .loader import Page

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    page: int

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(text: str) -> str:
    text = text.replace("­", "")                 # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    """Split text into pieces no longer than `size`, trying the coarsest separator first."""
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces, current = [], ""
    for part in parts:
        candidate = part if not current else current + sep + part
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if len(part) > size:
                pieces.extend(_split(part, size, rest))
                current = ""
            else:
                current = part
    if current:
        pieces.append(current)
    return pieces


def chunk_pages(pages: list[Page], chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Turn pages into overlapping chunks of roughly `chunk_size` characters."""
    chunks: list[Chunk] = []
    for page in pages:
        pieces = _split(_clean(page.text), chunk_size, SEPARATORS)
        for i, piece in enumerate(pieces):
            if i > 0 and overlap > 0:                  # prepend the tail of the previous piece
                tail = pieces[i - 1][-overlap:]
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                piece = tail + " " + piece
            piece = piece.strip()
            if len(piece) >= 40:                       # drop tiny fragments (page numbers, headers)
                chunks.append(Chunk(id=len(chunks), text=piece, source=page.source, page=page.page))
    return chunks
