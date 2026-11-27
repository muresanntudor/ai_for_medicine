from rag.domain.models import Block, Chunk, Line, PageText, ParsedDocument, compute_page_offsets
from rag.ports.chunker import Chunker


class OneChunkPerPage:
    """Tiny chunker used only to show that any class with split() fits the port."""

    def split(self, doc: ParsedDocument) -> list[Chunk]:
        chunks = []
        for page, start in zip(doc.pages, doc.page_offsets):
            body = page.plain_text()
            if body:
                chunks.append(Chunk(
                    doc_id=doc.doc_id, chunk_index=len(chunks), text=body, body=body,
                    section_path=[], page_start=page.page_index, page_end=page.page_index,
                    page_label=page.page_label, char_start=start, char_end=start + len(body),
                    extraction=page.extraction,
                ))
        return chunks


def make_doc(*texts: str) -> ParsedDocument:
    pages = [
        PageText(page_index=i, page_label=str(i), extraction="text",
                 blocks=[Block(kind="paragraph", lines=[Line(text=t, y_top=0, y_bottom=10)])])
        for i, t in enumerate(texts, start=1)
    ]
    return ParsedDocument(doc_id="id", title="Carte", file_name="carte.pdf", outline=[],
                          pages=pages, page_offsets=compute_page_offsets(pages))


def test_any_class_with_split_is_a_chunker():
    chunker: Chunker = OneChunkPerPage()
    chunks = chunker.split(make_doc("Pagina unu.", "Pagina doi."))
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert chunks[1].page_start == 2
