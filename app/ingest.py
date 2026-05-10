"""PDF ingestion and chunking utilities for GroundTruth.

This version removes repeated Moodle export boilerplate and skips low-value
pages before chunking, which improves retrieval quality on course-content
queries.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

try:
    # pypdf is used for born-digital PDF text extraction.
    # The import is wrapped in a try/except so that the module can fail
    # gracefully with a clear runtime error message if the dependency is missing.
    from pypdf import PdfReader
except Exception:  # pragma: no cover - graceful import fallback
    PdfReader = None


# Type aliases used throughout this module.
# These improve readability by making it clearer what kind of dictionary each
# function is expected to return or consume.
Chunk = Dict[str, Any]
PageDoc = Dict[str, Any]

# Repeated Moodle-export / print boilerplate that should not dominate retrieval.
#
# These patterns target recurring LMS navigation text, printing metadata,
# and course-header content that appears across many pages but carries almost
# no semantic value for retrieval. If left in place, these repeated phrases
# tend to distort chunk embeddings and lexical retrieval scores.
BOILERPLATE_PATTERNS = [
    r"Home\s*/\s*My Courses\s*/.*?LSU Moodle(?:\s*4\.5)?",
    r"Site:\s*Welcome to LSU Moodle!?",
    r"Course:\s*20\d{2}\s*Spring\s*2\s*\(Online\)\s*CSC\s*7644/7644E\s*for\s*James\s*Ghawaly\s*Jr\.?",
    r"Book:\s*[^.]+",
    r"Printed by:\s*Avijit\s*Sarker",
    r"Date:\s*[A-Za-z]+,?\s*[A-Za-z]+\s*\d{1,2},\s*20\d{2}(?:,?\s*\d{1,2}:\d{2}\s*[AP]M)?",
    r"Welcome to LSU Moodle!?",
    r"LSU Moodle\s*4\.5",
    r"To do:\s*.*",
    r"Jump to\.\.\.",
    r"Module\s*\d+\s*Resources\s*Site:",
]

# Very generic page-level patterns that often indicate pages with low retrieval
# value even after cleaning. These tend to be navigation or structural pages
# rather than content pages.
LOW_VALUE_PATTERNS = [
    r"^table of contents$",
    r"^description$",
    r"^introduction$",
    r"^submission guidelines$",
]


def normalize_ws(text: str) -> str:
    """Collapse repeated whitespace into single spaces."""
    # PDF text extraction often introduces repeated spaces, hard line breaks,
    # and irregular tab/whitespace sequences. Normalizing all whitespace here
    # makes downstream cleaning, chunking, and retrieval more stable.
    return re.sub(r"\s+", " ", text).strip()


def clean_page_text(text: str) -> str:
    """Remove repeated boilerplate from extracted PDF text.

    Args:
        text: Raw extracted text from one page.

    Returns:
        Cleaned page text with recurring LMS/export noise removed.
    """
    # Start from the raw extracted page text.
    cleaned = text

    # Remove each known recurring boilerplate pattern. This reduces repeated
    # course/export metadata that otherwise appears on many pages.
    for pattern in BOILERPLATE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)

    # Remove repeated separators and figure-like navigation artifacts.
    #
    # These characters often come from PDF rendering artifacts, exported LMS
    # navigation symbols, or copied icon glyphs that do not help retrieval.
    cleaned = re.sub(r"[•·◄►]{1,}", " ", cleaned)

    # Remove explicit page-number strings if they appear in extracted text.
    cleaned = re.sub(r"\bPage\s*\d+\s*of\s*\d+\b", " ", cleaned, flags=re.IGNORECASE)

    # Remove repeated dash separators that are frequently used in exported pages
    # and can create noisy fragments.
    cleaned = re.sub(r"\s*[-–—]{2,}\s*", " ", cleaned)

    # Final whitespace normalization keeps the cleaned output compact and uniform.
    return normalize_ws(cleaned)


def is_low_value_page(text: str, page_num: int) -> bool:
    """Heuristic filter for pages that add little semantic value.

    Args:
        text: Cleaned page text.
        page_num: 1-indexed page number within the PDF.

    Returns:
        True if the page should be skipped.
    """
    # Empty pages after cleaning are always skipped.
    if not text:
        return True

    # Normalize for low-value checks.
    lowered = text.lower().strip()

    # Skip pages that are effectively just table-of-contents or navigation-like
    # pages after cleaning.
    if any(re.fullmatch(p, lowered) for p in LOW_VALUE_PATTERNS):
        return True

    words = lowered.split()
    unique_words = set(words)

    # Very short pages after cleaning are usually cover pages, navigation pages,
    # export headers, or other low-information content.
    if len(words) < 25:
        return True

    # The first page of many Moodle-exported PDFs is often a cover page. If it
    # has very low lexical variety, it is likely not useful for semantic search.
    if page_num == 1 and len(unique_words) < 20:
        return True

    # Pages with a very low unique-word ratio are usually dominated by repeated
    # headers, labels, or boilerplate rather than meaningful content.
    if len(words) >= 20 and (len(unique_words) / len(words)) < 0.35:
        return True

    # If none of the above heuristics fired, keep the page.
    return False


def chunk_words(text: str, chunk_size: int = 250, overlap: int = 40) -> List[str]:
    """Split text into overlapping word chunks.

    Args:
        text: Raw text to split.
        chunk_size: Number of words per chunk.
        overlap: Number of overlapping words between adjacent chunks.

    Returns:
        List of chunk strings.
    """
    # Normalize and tokenize at the word level. Word-based chunking keeps the
    # implementation simple and stable for course-document retrieval.
    words = normalize_ws(text).split()
    if not words:
        return []

    # Step size is chunk_size minus overlap so consecutive chunks share context.
    # The max(1, ...) guard prevents invalid zero or negative step sizes.
    step = max(1, chunk_size - overlap)
    chunks: List[str] = []

    # Slide over the token sequence and build overlapping chunks.
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if not piece:
            continue
        chunks.append(" ".join(piece))

        # Stop once the last full/partial chunk reaches the end of the page.
        if start + chunk_size >= len(words):
            break

    return chunks


def load_pdf_pages(pdf_path: Path) -> List[PageDoc]:
    """Extract cleaned, non-empty pages from a PDF.

    Args:
        pdf_path: Path to a born-digital PDF.

    Returns:
        A list of page dictionaries with page number and cleaned text.
    """
    # Explicit dependency check. This keeps the failure readable for a user
    # running the project on a fresh machine without all requirements installed.
    if PdfReader is None:
        raise RuntimeError("pypdf is not installed. Run: pip install pypdf")

    # Open the PDF once and iterate page by page.
    reader = PdfReader(str(pdf_path))
    pages: List[PageDoc] = []

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            # pypdf may occasionally fail to extract text cleanly from some pages,
            # so extraction is wrapped in a try/except and falls back to empty text.
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""

        # Clean the extracted page text before any filtering.
        cleaned = clean_page_text(raw_text)

        # Skip low-value pages so they do not pollute retrieval.
        if is_low_value_page(cleaned, page_num=page_num):
            continue

        # Keep only pages that pass the heuristic filters.
        pages.append({"page": page_num, "text": cleaned})

    return pages


def infer_module_name(pdf_path: Path) -> str:
    """Infer a short module label from the PDF file name."""
    # Try to recover a module number directly from the filename, e.g.
    # "Module 4 Resources ..." -> "Module 4". This helps with downstream
    # filtering, reporting, and evaluation grouping.
    match = re.search(r"module\s*(\d+)", pdf_path.stem, flags=re.IGNORECASE)
    if match:
        return f"Module {match.group(1)}"

    # Fall back to Unknown if the file name does not contain a recognizable
    # module pattern.
    return "Unknown"


def load_docs(folder: Path) -> List[PageDoc]:
    """Load all cleaned PDF pages under a folder recursively.

    Args:
        folder: Root folder containing course PDFs.

    Returns:
        Page-level documents with source metadata.
    """
    docs: List[PageDoc] = []

    # Search recursively so nested PDF folders still work.
    pdfs = sorted(folder.rglob("*.pdf"))

    # Fail loudly and clearly if no PDFs are found, since the rest of the
    # pipeline cannot proceed without source documents.
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found under: {folder}")

    # Process each PDF and attach file-level metadata to each retained page.
    for pdf in pdfs:
        module_name = infer_module_name(pdf)
        for page in load_pdf_pages(pdf):
            docs.append(
                {
                    "source": pdf.name,
                    "path": str(pdf),
                    "module": module_name,
                    "page": page["page"],
                    "text": page["text"],
                }
            )

    return docs


def build_chunks(docs: List[PageDoc], chunk_size: int, overlap: int) -> List[Chunk]:
    """Create overlapping chunks from page-level documents.

    Args:
        docs: Page-level documents.
        chunk_size: Number of words per chunk.
        overlap: Number of overlapping words.

    Returns:
        Chunk dictionaries with metadata.
    """
    chunks: List[Chunk] = []

    # Chunk each retained page independently so page citations remain accurate.
    for doc in docs:
        pieces = chunk_words(doc["text"], chunk_size=chunk_size, overlap=overlap)

        # Attach page/file/module metadata to each generated chunk so retrieval
        # results can be traced back to the original source precisely.
        for subchunk_num, piece in enumerate(pieces, start=1):
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "source": doc["source"],
                    "path": doc["path"],
                    "module": doc["module"],
                    "page": doc["page"],
                    "subchunk": subchunk_num,
                    "text": piece,
                }
            )

    return chunks
