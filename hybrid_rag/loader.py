"""Load PDF, TXT and Markdown files into page-level records."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    text: str
    source: str   # file name
    page: int     # 1-based page number (1 for text files)


def load_documents(folder: str) -> list[Page]:
    """Read every .pdf/.txt/.md file in `folder` (recursively)."""
    pages: list[Page] = []
    for path in sorted(Path(folder).rglob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            for i, pg in enumerate(reader.pages, start=1):
                text = pg.extract_text() or ""
                if text.strip():
                    pages.append(Page(text=text, source=path.name, page=i))
        elif suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                pages.append(Page(text=text, source=path.name, page=1))
    return pages
