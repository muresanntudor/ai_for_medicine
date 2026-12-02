import math
from dataclasses import dataclass, replace
from typing import Literal


from rag.domain.models import ChunkingConfig, ParsedDocument, Chunk, OutlineEntry



class StructureChunker:
    """Cuts a cleaned ParsedDocument into chunks that follow its headings.

        Implements the Chunker port.
    """
    def __init__(self, config: ChunkingConfig = ChunkingConfig()):
        self.config = config

    def split(self, doc: ParsedDocument) -> list[Chunk]:
        """ Walks the flat list of pieces once and packs them into chunks of about target_tokens, never crossing a heading."""
        pieces = _pieces(doc)
        current = []                    # list of pieces in the chunk being built
        current_tokens = 0
        chunks = []                     # the finished chunks
        chunk_paths = []                # the contents path of each finished chunk (for merging)
        path = ()                       # where in the book you are, from the contents page
        heading = ""
        subheading = ""

        for piece in pieces:
            # A new section of the contents closes the current chunk and starts clean
            if piece.path != path:
                _close_chunk(chunks, chunk_paths, doc.doc_id, current, path, heading, subheading)
                current = []
                current_tokens = 0
                path = piece.path
                heading = ""
                subheading = ""

            # A heading that only repeats the section title is already in the path
            if piece.kind != "paragraph" and path and _normalise(piece.text) == _normalise(path[-1]):
                continue

            # A heading closes the current chunk and becomes part of the section path
            if piece.kind == "heading":
                _close_chunk(chunks, chunk_paths, doc.doc_id, current, path, heading, subheading)
                current = []
                current_tokens = 0
                heading = piece.text
                subheading = ""
                continue

            # A subheading closes the current chunk too
            if piece.kind == "subheading":
                _close_chunk(chunks, chunk_paths, doc.doc_id, current, path, heading, subheading)
                current = []
                current_tokens = 0
                subheading = piece.text
                continue

            # If its a paragraph we turn it into units
            for unit in _units(piece, self.config):
                unit_tokens = _tokens(unit.text, self.config)
                if current and current_tokens + unit_tokens > self.config.target_tokens:
                    # flush WITH overlap: the chunk is full, the next one starts with its last sentences
                    _close_chunk(chunks, chunk_paths, doc.doc_id, current, path, heading, subheading)
                    current = _overlap(current, self.config)
                    current_tokens = 0
                    for kept in current:
                        current_tokens += _tokens(kept.text, self.config)
                current.append(unit)
                current_tokens += unit_tokens

        # The last chunk of the book
        _close_chunk(chunks, chunk_paths, doc.doc_id, current, path, heading, subheading)

        # Small chunks are glued onto the chunk before them
        return _merge_small(chunks, chunk_paths, self.config)


def _close_chunk(chunks: list[Chunk], chunk_paths: list[tuple[str, ...]], doc_id: str,
                 current: list["_Piece"], path: tuple[str, ...], heading: str, subheading: str) -> None:
    """Builds a Chunk from the current units and adds it to chunks. Does nothing if there are no units.

    Call it BEFORE changing path/heading/subheading: the chunk belongs to the old section.
    """
    if not current:
        return
    section_path = _section_path(path, heading, subheading)
    chunks.append(_build_chunk(doc_id, len(chunks), current, section_path))
    chunk_paths.append(path)


def _tokens(text: str, config: ChunkingConfig) -> int:
    """Estimated number of tokens in text; the only place that knows the chars-per-token rule."""
    return math.ceil(len(text) / config.char_per_token)

@dataclass(frozen=True)
class _Piece:
    kind: Literal["heading", "subheading", "paragraph"]
    text: str
    page_index: int
    page_label: str
    extraction: Literal["text", "ocr"]
    char_start: int
    char_end: int
    path: tuple[str, ...]           # the section titles from the contents page, top level first

def _pieces(doc: ParsedDocument) -> list[_Piece]:
    """ Flattens the document into one list of blocks, each with its position in the whole book
    and its section path.

    With a contents page (doc.outline), a section starts exactly at the block that carries its
    title; if its title is not found on its page, it starts at the top of that page.
    Pages before the first contents entry (cover, title page, the contents itself) are skipped.
    Without one, the running header of the page (page.section) is used as a one-level path.
    """
    pieces: list[_Piece] = []
    starts = _outline_by_page(doc.outline)
    chapters = _chapter_name(doc)
    stack: list[OutlineEntry] = []          # the open sections, top level first

    first_page = _first_outline_page(doc.outline)

    for page, page_start, chapter in zip(doc.pages, doc.page_offsets, chapters):
        if page.page_index < first_page:
            continue                        # cover, title page, contents: nothing to answer questions with
        waiting = _sections_found_on_page(starts.get(page.page_index, []), page, stack)
        title_rest = ""                     # the part of a title still expected in the next block
        position = page_start
        for block in page.blocks:
            words = []
            for line in block.lines:
                words.append(line.text)
            text = " ".join(words)

            # Does this block carry a contents title? Then that section starts here,
            # and a block that is only the title goes into the path, not into the text.
            normalised = _normalise(text)
            is_title = False
            if title_rest and normalised and title_rest.startswith(normalised):
                title_rest = title_rest[len(normalised):]       # second line of a title split in two blocks
                is_title = True
            else:
                title_rest = ""
                covered = ""
                for entry in list(waiting):
                    title = _normalise(entry.title)
                    at_start = normalised.startswith(title)
                    # a heading block may hold two titles, or only the first half of one
                    inside_heading = block.kind != "paragraph" and title in normalised
                    first_half = block.kind != "paragraph" and len(normalised) >= 6 and title.startswith(normalised)
                    if at_start or inside_heading or first_half:
                        _open_section(stack, entry)
                        waiting.remove(entry)
                        if first_half and not at_start:
                            title_rest = title[len(normalised):]
                            is_title = True
                        else:
                            covered += title
                if covered and covered == normalised:
                    is_title = True

            if doc.outline:
                path = _titles(stack)
            elif chapter:
                path = (chapter,)
            else:
                path = ()

            if block.kind == "table":
                kind = "paragraph"
            else:
                kind = block.kind
            if text.strip() and not is_title:
                pieces.append(
                    _Piece(
                        kind=kind,
                        text=text,
                        page_index=page.page_index,
                        page_label=page.page_label,
                        extraction=page.extraction,
                        char_start=position,
                        char_end=position + len(text),
                        path=path,
                    )
                )
            position += len(text) + 2
    return pieces


def _first_outline_page(outline: list[OutlineEntry]) -> int:
    """The page where the book's content starts: the first contents entry (1 if there is no outline)."""
    first_page = 1
    for index, entry in enumerate(outline):
        if index == 0 or entry.page_index < first_page:
            first_page = entry.page_index
    return first_page


def _outline_by_page(outline: list[OutlineEntry]) -> dict[int, list[OutlineEntry]]:
    """The contents entries grouped by the page they start on, in contents order."""
    starts = {}
    for entry in outline:
        starts.setdefault(entry.page_index, []).append(entry)
    return starts


def _sections_found_on_page(entries: list[OutlineEntry], page, stack: list[OutlineEntry]) -> list[OutlineEntry]:
    """Opens at the top of the page every section whose title is NOT on this page,
    and returns the ones that are, to be opened at their own block."""
    page_text = ""
    for block in page.blocks:
        for line in block.lines:
            page_text += line.text + " "
    page_text = _normalise(page_text)

    found = []
    for entry in entries:
        if _normalise(entry.title) in page_text:
            found.append(entry)
        else:
            _open_section(stack, entry)
    return found


def _open_section(stack: list[OutlineEntry], entry: OutlineEntry) -> None:
    """A new section replaces every open section at its level or deeper."""
    while stack and stack[-1].level >= entry.level:
        stack.pop()
    stack.append(entry)


def _titles(stack: list[OutlineEntry]) -> tuple[str, ...]:
    titles = []
    for entry in stack:
        titles.append(entry.title)
    return tuple(titles)


def _normalise(text: str) -> str:
    """Lowercase letters and digits only, so line breaks and spacing do not matter."""
    kept = ""
    for char in text.lower():
        if char.isalnum():
            kept += char
    return kept

def _chapter_name(doc: ParsedDocument) -> list[str]:
    """One chapter name per page, carried forward over pages without a real chapter."""
    counts = {}
    # Count in how many pages each section appears
    for page in doc.pages:
        if page.section:
            counts[page.section] = counts.get(page.section, 0) + 1
    ignored = set()
    for section, count in counts.items():
        if count > 0.4 * len(doc.pages):
            ignored.add(section)

    # Decide the chapter for each page
    chapters = []
    current_chapter = ""
    for page in doc.pages:
        if page.section and page.section not in ignored:
            current_chapter = page.section
        chapters.append(current_chapter)
    return chapters


def _units(piece: _Piece, config: ChunkingConfig) -> list[_Piece]:
    """A paragraph as one unit, or as sentence-units if it is longer than max_tokens."""
    if _tokens(piece.text, config) <= config.max_tokens:
        return [piece]
    return _sentence_units(piece)


def _sentence_units(piece: _Piece) -> list[_Piece]:
    """The piece cut into one small _Piece per sentence, each with its exact position."""
    units = []
    start = piece.char_start
    for sentence in _sentences(piece.text):
        text = sentence.rstrip()
        if text:
            units.append(replace(piece, text=text, char_start=start, char_end=start + len(text)))
        start += len(sentence)
    return units


SENTENCE_END = ".!?"
SENTENCE_OPENERS = "„\"(«"
ABBREVIATIONS = {
    "fig", "dr", "prof", "cca", "ș.a", "etc", "nr", "pag", "vol",
    "ex", "art", "cap", "tab", "aprox", "sec", "min", "max",
}


def _sentences(text: str) -> list[str]:
    """Splits text into sentences.

    Every sentence keeps the spaces that follow it, so "".join(result) == text.
    That way the chunker can still compute exact character positions.
    """
    sentences = []
    start = 0
    i = 0
    while i < len(text):
        if text[i] in SENTENCE_END and _is_sentence_end(text, i):
            end = i + 1
            while end < len(text) and text[end].isspace():
                end += 1
            sentences.append(text[start:end])
            start = end
            i = end
        else:
            i += 1
    if start < len(text):
        sentences.append(text[start:])
    return sentences


def _is_sentence_end(text: str, i: int) -> bool:
    """True if the punctuation mark at position i really ends a sentence."""
    next_index = i + 1
    # 1. It must be followed by a space: "3.5", "ș.a." and "..." are not ends here
    if next_index >= len(text) or not text[next_index].isspace():
        return False

    # 2. The next sentence must start with a capital letter, a digit or an opening quote
    while next_index < len(text) and text[next_index].isspace():
        next_index += 1
    if next_index >= len(text):
        return False
    next_char = text[next_index]
    if not (next_char.isupper() or next_char.isdigit() or next_char in SENTENCE_OPENERS):
        return False

    # 3. A dot after an abbreviation ("Fig.", "dr.") or an initial ("A.") is not an end
    if text[i] == ".":
        word_start = i
        while word_start > 0 and not text[word_start - 1].isspace():
            word_start -= 1
        word = text[word_start:i].lower().lstrip(SENTENCE_OPENERS)
        if word in ABBREVIATIONS:
            return False
        if len(word) == 1 and word.isalpha():
            return False
    return True

PATH_SEPARATOR = " › "


def _build_chunk(doc_id: str, chunk_index: int, units: list[_Piece], section_path: list[str]) -> Chunk:
    """Turns the units of one chunk into a finished Chunk."""
    first = units[0]
    last = units[-1]

    # Body: sentences of one paragraph joined by a space, different paragraphs by a blank line
    body = first.text
    previous = first
    for unit in units[1:]:
        if unit.char_start - previous.char_end < 2:
            body += " " + unit.text
        else:
            body += "\n\n" + unit.text
        previous = unit

    # Text that gets embedded: the section path as a header, then the body
    if section_path:
        text = PATH_SEPARATOR.join(section_path) + "\n\n" + body
    else:
        text = body

    if first.page_label == last.page_label:
        page_label = first.page_label
    else:
        page_label = first.page_label + "–" + last.page_label

    extraction = "text"
    for unit in units:
        if unit.extraction == "ocr":
            extraction = "ocr"

    return Chunk(
        doc_id=doc_id,
        chunk_index=chunk_index,
        text=text,
        body=body,
        section_path=section_path,
        page_start=first.page_index,
        page_end=last.page_index,
        page_label=page_label,
        char_start=first.char_start,
        char_end=last.char_end,
        extraction=extraction,
    )


def _section_path(path: tuple[str, ...], heading: str, subheading: str) -> list[str]:
    """Where in the book a chunk is: the contents path, then the headings found by font size."""
    section_path = list(path)
    for part in (heading, subheading):
        if part:
            section_path.append(part)
    return section_path


def _overlap(units: list[_Piece], config: ChunkingConfig) -> list[_Piece]:
    """The last sentences of a chunk, up to overlap_tokens, to repeat at the start of the next chunk."""
    sentences = _sentence_units(units[-1])
    kept = []
    total = 0
    index = len(sentences) - 1
    while index >= 0:
        sentence_tokens = _tokens(sentences[index].text, config)
        if total + sentence_tokens > config.overlap_tokens:
            break
        kept.insert(0, sentences[index])
        total += sentence_tokens
        index -= 1
    return kept


def _merge_small(chunks: list[Chunk], chunk_paths: list[tuple[str, ...]], config: ChunkingConfig) -> list[Chunk]:
    """Glues every chunk smaller than min_tokens onto the chunk before it, then renumbers.

    Merges only inside the same section of the contents (so no contents title is ever lost)
    and only if the result still fits in max_tokens.
    """
    merged = []
    merged_paths = []
    for chunk, path in zip(chunks, chunk_paths):
        if merged and _tokens(chunk.body, config) < config.min_tokens:
            previous = merged[-1]
            same_section = merged_paths[-1] == path
            body = previous.body + "\n\n" + _without_repeated_start(previous.body, chunk.body)
            if same_section and _tokens(body, config) <= config.max_tokens:
                merged[-1] = _glue(previous, chunk, body)
                continue
        merged.append(chunk)
        merged_paths.append(path)

    # Renumber: 0, 1, 2, ... without gaps
    renumbered = []
    for index, chunk in enumerate(merged):
        renumbered.append(chunk.model_copy(update={"chunk_index": index}))
    return renumbered


def _without_repeated_start(previous_body: str, body: str) -> str:
    """Removes the overlap sentences: the start of body that previous_body already ends with."""
    cut = len(body)
    while cut > 0:
        start = body[:cut]
        ends_a_sentence = start[-1] in SENTENCE_END and (cut == len(body) or body[cut].isspace())
        if ends_a_sentence and previous_body.endswith(start):
            return body[cut:].lstrip()
        cut -= 1
    return body


def _glue(previous: Chunk, small: Chunk, body: str) -> Chunk:
    """The previous chunk extended with the small one that follows it."""
    if previous.section_path:
        text = PATH_SEPARATOR.join(previous.section_path) + "\n\n" + body
    else:
        text = body

    first_label = previous.page_label.split("–")[0]
    last_label = small.page_label.split("–")[-1]
    if first_label == last_label:
        page_label = first_label
    else:
        page_label = first_label + "–" + last_label

    if previous.extraction == "ocr" or small.extraction == "ocr":
        extraction = "ocr"
    else:
        extraction = "text"

    return previous.model_copy(update={
        "body": body.rstrip(),
        "text": text.rstrip(),
        "page_end": small.page_end,
        "page_label": page_label,
        "char_end": small.char_end,
        "extraction": extraction,
    })
