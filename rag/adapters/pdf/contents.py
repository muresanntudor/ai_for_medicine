"""
Reads the book's own table of contents ("CUPRINS") into OutlineEntry objects.

A printed contents page is the author's exact structure: every title with its page.
It is far more reliable than guessing titles from font sizes, so when a book has one,
it decides the section path of every chunk.
"""

import re
from collections import Counter
from collections.abc import Callable

import pymupdf

from rag.adapters.pdf.diacritics import keep_text
from rag.domain.models import OutlineEntry

SEARCH_FIRST_PAGES = 15           # the contents page is near the start of the book
MIN_ENTRIES_ON_PAGE = 10          # a contents page has many "Title ..... 12" lines
MAX_PAGE_SHIFT = 10               # printed page number vs PDF page: at most this far apart

# "Măduva spinării . . . . . . 18"  ->  title="Măduva spinării", page="18"
ENTRY_LINE = re.compile(r"^(?P<title>.+?)\s*(?:(?:\.\s*){2,}|…+)\s*(?P<page>\d{1,4})$")
PART = re.compile(r"^[IVX]+\.\s")     # "II. FUNCȚIILE ..."      -> level 1
GROUP = re.compile(r"^[A-Z]\.\s")     # "A. Funcțiile de relație" -> level 2
CHAPTER = re.compile(r"^\d+\.\s")     # "1. Sistemul nervos"      -> level 3
                                      # anything else ("Măduva spinării") -> level 4


def read_contents(pdf: pymupdf.Document, fix_text: Callable[[str], str] = keep_text) -> list[OutlineEntry]:
    """The entries of the printed contents page, with their real PDF page, or [] if there is none."""
    page_texts = []
    for page in pdf:
        page_texts.append(fix_text(page.get_text()))

    printed_entries = []      # (level, title, printed page number)
    for index in _contents_pages(page_texts):
        printed_entries += _parse_entries(page_texts[index])
    if not printed_entries:
        return []

    shift = _page_shift(printed_entries, page_texts)
    entries = []
    for level, title, printed_page in printed_entries:
        page_index = printed_page + shift
        if 1 <= page_index <= len(page_texts):
            entries.append(OutlineEntry(level=level, title=title, page_index=page_index))
    return entries


def _contents_pages(page_texts: list[str]) -> list[int]:
    """Indexes (from 0) of the contents page and the contents pages right after it.

    The word "CUPRINS" is often a picture, so the page is recognised by its many
    "Title ..... 12" lines instead.
    """
    for index in range(min(SEARCH_FIRST_PAGES, len(page_texts))):
        if len(_parse_entries(page_texts[index])) < MIN_ENTRIES_ON_PAGE:
            continue
        pages = [index]
        next_index = index + 1
        while next_index < len(page_texts) and len(_parse_entries(page_texts[next_index])) >= MIN_ENTRIES_ON_PAGE:
            pages.append(next_index)
            next_index += 1
        return pages
    return []


def _parse_entries(text: str) -> list[tuple[int, str, int]]:
    """Every "Title ..... 12" line of one page as (level, title, printed page).

    A title that wraps onto two lines has no page number on its first line,
    so that line is kept and glued to the next one.
    """
    entries = []
    pending = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.isdigit() and not pending:
            continue                                   # empty line or the page's own number
        if pending.endswith("-"):
            line = pending[:-1] + line                 # "cores-" + "punzători"
        elif pending:
            line = pending + " " + line
        match = ENTRY_LINE.match(line)
        if match:
            title = " ".join(match.group("title").split()).rstrip(" .")
            entries.append((_level(title), title, int(match.group("page"))))
            pending = ""
        elif len(line) < 120:
            pending = line                             # first half of a wrapped title
        else:
            pending = ""                               # not a contents line at all
    return entries


def _level(title: str) -> int:
    """How deep a title sits: part (1), group (2), chapter (3) or section (4)."""
    if PART.match(title):
        return 1
    if GROUP.match(title):
        return 2
    if CHAPTER.match(title):
        return 3
    return 4


def _page_shift(entries: list[tuple[int, str, int]], page_texts: list[str]) -> int:
    """How many pages the PDF is ahead of the printed numbers (cover pages etc.).

    For each title, look for it on the pages just after its printed number,
    and keep the shift that most titles agree on.
    """
    normalised_pages = []
    for text in page_texts:
        normalised_pages.append(_normalise(text))

    votes: Counter[int] = Counter()
    for _, title, printed_page in entries:
        wanted = _normalise(title)
        if len(wanted) < 6:
            continue                                   # too short to recognise reliably
        for shift in range(0, MAX_PAGE_SHIFT + 1):
            index = printed_page + shift - 1           # page_index counts from 1, the list from 0
            if 0 <= index < len(normalised_pages) and wanted in normalised_pages[index]:
                votes[shift] += 1
                break
    if not votes:
        return 0
    return votes.most_common(1)[0][0]


def _normalise(text: str) -> str:
    """Lowercase letters and digits only, so line breaks and spacing do not matter."""
    kept = ""
    for char in text.lower():
        if char.isalnum():
            kept += char
    return kept
