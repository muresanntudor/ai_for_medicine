from rag.adapters.pdf.contents import _level, _parse_entries, _page_shift


CONTENTS_PAGE = """3
I. ALCĂTUIREA CORPULUI UMAN. . . . . . . . . 4
Celule, țesuturi, organe, sisteme de organe,
organism . . . . . . . . . . . . . . . . 5
A. Funcțiile de relație . . . . . . . . 13
1. Sistemul nervos . . . . . . . . . . . 13
Măduva spinării . . . . . . . . . . . . 18
"""


def test_parse_entries_reads_titles_levels_and_printed_pages():
    assert _parse_entries(CONTENTS_PAGE) == [
        (1, "I. ALCĂTUIREA CORPULUI UMAN", 4),
        (4, "Celule, țesuturi, organe, sisteme de organe, organism", 5),
        (2, "A. Funcțiile de relație", 13),
        (3, "1. Sistemul nervos", 13),
        (4, "Măduva spinării", 18),
    ]


def test_parse_entries_ignores_normal_text():
    assert _parse_entries("Neuronul este celula de bază.\nAre dendrite și un axon.") == []


def test_level_of_each_kind_of_title():
    assert _level("II. FUNCȚIILE FUNDAMENTALE") == 1
    assert _level("B. Funcțiile de nutriție") == 2
    assert _level("2. Circulația") == 3
    assert _level("Măduva spinării") == 4


def test_page_shift_is_found_from_the_titles_on_real_pages():
    entries = [(4, "Măduva spinării", 2), (4, "Encefalul complet", 3)]
    page_texts = ["cover", "title page", "intro", "Măduva spinării\ntext", "Encefalul complet\ntext"]
    # printed page 2 is PDF page 4 -> the PDF is 2 pages ahead
    assert _page_shift(entries, page_texts) == 2
