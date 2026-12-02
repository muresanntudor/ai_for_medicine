from rag.adapters.pdf.pymupdf_parser import _looks_like_heading, _split_glued_title

BODY = 9.7


def span(text: str, size: float = BODY, bold: bool = False) -> dict:
    return {"text": text, "size": size, "flags": 16 if bold else 0, "font": "Times"}


def line(*spans: dict) -> dict:
    return {"spans": list(spans), "bbox": (0, 0, 100, 10)}


def test_real_titles_look_like_headings():
    assert _looks_like_heading("Măduva spinării")
    assert _looks_like_heading("Centrii nervoși vegetativi și legătura lor cu efectorii")
    assert _looks_like_heading("x Calea sensibilității kinestezice")


def test_sentences_formulas_and_fragments_are_not_headings():
    assert not _looks_like_heading("Al III-lea neuron se află în talamus. Axonul lui se proiectează pe scoarță")
    assert not _looks_like_heading("Descrieți dinamica procesului de coagulare a sângelui.")
    assert not _looks_like_heading("ADP+Pi ∼")
    assert not _looks_like_heading("utoevaluare")
    assert not _looks_like_heading("42")


def test_a_bold_title_glued_on_its_paragraph_is_split_off():
    block = {"type": 0, "lines": [line(span("1. Digestia și absorbția", size=14, bold=True)),
                                  line(span("Sistemul digestiv este alcătuit din organe")),
                                  line(span("la nivelul cărora se realizează digestia."))]}
    title, rest = _split_glued_title(block, BODY)
    assert len(title["lines"]) == 1
    assert len(rest["lines"]) == 2


def test_a_normal_paragraph_is_left_alone():
    block = {"type": 0, "lines": [line(span("Sistemul digestiv este alcătuit din organe")),
                                  line(span("la nivelul cărora se realizează digestia."))]}
    assert _split_glued_title(block, BODY) == [block]
