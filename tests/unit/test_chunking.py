from rag.domain.models import Block, ChunkingConfig, Line, OutlineEntry, PageText, ParsedDocument, compute_page_offsets
from rag.indexing.chunking import StructureChunker, _sentences

CONFIG = ChunkingConfig(target_tokens=40, max_tokens=60, overlap_tokens=10, min_tokens=5)


def block(kind: str, text: str) -> Block:
    return Block(kind=kind, lines=[Line(text=text, y_top=0, y_bottom=1)])


def page(index: int, *blocks: Block) -> PageText:
    return PageText(page_index=index, page_label=str(index), extraction="text", blocks=list(blocks))


def document(pages: list[PageText], outline: list[OutlineEntry]) -> ParsedDocument:
    return ParsedDocument(doc_id="d", title="t", file_name="f.pdf", outline=outline,
                          pages=pages, page_offsets=compute_page_offsets(pages))


def test_section_path_comes_from_the_contents_and_switches_at_the_title_block():
    pages = [
        page(1, block("paragraph", "Cuprins.")),
        page(2, block("heading", "1. Sistemul nervos"), block("paragraph", "Neuronul transmite impulsuri."),
             block("heading", "Măduva spinării"), block("paragraph", "Măduva se află în canalul vertebral.")),
    ]
    outline = [OutlineEntry(level=3, title="1. Sistemul nervos", page_index=2),
               OutlineEntry(level=4, title="Măduva spinării", page_index=2)]

    chunks = StructureChunker(CONFIG).split(document(pages, outline))

    assert [c.section_path for c in chunks] == [["1. Sistemul nervos"], ["1. Sistemul nervos", "Măduva spinării"]]
    assert chunks[0].body == "Neuronul transmite impulsuri."      # titles are in the path, not in the text
    assert chunks[1].text.startswith("1. Sistemul nervos › Măduva spinării\n\n")


def test_pages_before_the_first_contents_entry_are_skipped():
    pages = [page(1, block("paragraph", "Copertă și cuprins.")), page(2, block("paragraph", "Text util."))]
    outline = [OutlineEntry(level=3, title="1. Capitol", page_index=2)]

    chunks = StructureChunker(CONFIG).split(document(pages, outline))

    assert [c.body for c in chunks] == ["Text util."]


def test_a_title_split_over_two_blocks_is_recognised():
    pages = [page(1, block("heading", "C. FUNCȚIA"), block("heading", "DE REPRODUCERE"),
                  block("paragraph", "Reproducerea asigură perpetuarea speciei."))]
    outline = [OutlineEntry(level=2, title="C. Funcția de reproducere", page_index=1)]

    chunks = StructureChunker(CONFIG).split(document(pages, outline))

    assert [c.section_path for c in chunks] == [["C. Funcția de reproducere"]]


def test_small_chunks_are_not_merged_across_contents_sections():
    long_text = " ".join(["Propoziția despre neuroni este lungă."] * 4)
    pages = [page(1, block("heading", "Hipofiza"), block("paragraph", long_text),
                  block("heading", "Epifiza"), block("paragraph", "Scurt."))]
    outline = [OutlineEntry(level=4, title="Hipofiza", page_index=1), OutlineEntry(level=4, title="Epifiza", page_index=1)]
    config = ChunkingConfig(target_tokens=60, max_tokens=80, overlap_tokens=10, min_tokens=20)

    chunks = StructureChunker(config).split(document(pages, outline))

    assert [c.section_path for c in chunks] == [["Hipofiza"], ["Epifiza"]]
    assert [c.chunk_index for c in chunks] == [0, 1]


def test_sentences_join_back_to_the_exact_text():
    text = "Vezi Fig. 3 aici. Apoi ș.a. bine. Gata!"
    assert _sentences(text) == ["Vezi Fig. 3 aici. ", "Apoi ș.a. bine. ", "Gata!"]
    assert "".join(_sentences(text)) == text
