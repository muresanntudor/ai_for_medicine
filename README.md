# 🩺 AI for Medicine: a RAG system over Romanian medical textbooks

A **Retrieval-Augmented Generation (RAG)** system that answers questions about 2–3 large
Romanian medical and biology textbooks (PDF). Every answer cites the exact passage,
file and page it came from.

> **Status:** the **indexing side** is being built. PDF extraction ✅, cleaning ✅ and
> chunking ✅ are done. Embedding, the vector store and the question-answering side
> (LangGraph) come next.

---

## 📍 Where we are

```mermaid
flowchart LR
    A[📄 PDF files] --> B[🔎 Extract]
    B --> C[🧹 Clean]
    C --> D[✂️ Chunk]
    D --> E[🔢 Embed]
    E --> F[(🗄️ Vector DB)]

    Q[❓ Question] --> R[✏️ Rewrite]
    R --> S[🔢 Embed]
    S --> T[🎯 Retrieve kNN]
    F -.-> T
    T --> U[📊 Rerank]
    U --> V[🤖 LLM]
    V --> W[💬 Answer + sources]

    classDef done fill:#2e7d32,color:#fff,stroke:#1b5e20
    classDef todo fill:#eeeeee,color:#555,stroke:#999,stroke-dasharray: 4 3
    class A,B,C,D done
    class E,F,Q,R,S,T,U,V,W todo
```

| Stage | What it does | Status |
|---|---|---|
| **Extract** | PDF bytes → pages, blocks, lines, headings, contents | ✅ done |
| **Clean** | removes running headers/footers, figure labels, joins hyphenated words | ✅ done |
| **Chunk** | cuts the book into ~300-token passages that follow its structure | ✅ done |
| **Embed** | turns each chunk into a vector (Romanian-capable model) | ⏳ next |
| **Vector DB** | stores vectors + metadata for search (Chroma suggested) | ⏳ |
| **Query side** | rewrite → retrieve → rerank → answer with `[n]` citations (LangGraph) | ⏳ |
| **Evaluation** | 20–30 real questions, measure hit@5 to tune chunk size | ⏳ |

---

## 🏛️ Architecture: Ports & Adapters (Hexagonal)

The core of the app never knows that PDFs or PyMuPDF exist. It only talks to **ports**
(interfaces). **Adapters** plug real technology into those ports.

```mermaid
flowchart TB
    subgraph CORE["🧠 Core (pure Python, no libraries)"]
        direction TB
        DOM["<b>domain/</b><br/>models · ids · errors"]
        IDX["<b>indexing/</b><br/>cleaning · chunking"]
        IDX --> DOM
    end

    subgraph PORTS["🔌 Ports (Protocols)"]
        P1[DocumentSource]
        P2[PdfParser]
        P3[Chunker]
    end

    subgraph ADAPTERS["🔧 Adapters (real technology)"]
        A1["LocalFolderSource<br/><i>reads data/</i>"]
        A2["PyMuPdfParser<br/><i>+ contents · diacritics · page_strategy</i>"]
        A3["StructureChunker<br/><i>indexing/chunking.py</i>"]
        A4["FakeSource · FakeParser<br/><i>for tests</i>"]
    end

    A1 -. implements .-> P1
    A4 -. implements .-> P1
    A2 -. implements .-> P2
    A4 -. implements .-> P2
    A3 -. implements .-> P3
    PORTS --> DOM
```

**Why:** swapping PyMuPDF for another parser, or a local folder for cloud storage, means writing
one new adapter. Nothing else changes, and tests run on fakes in milliseconds.

---

## 🗂️ Project layout

```
ai_for_medicine/
├── data/                         📄 the PDFs (git-ignored), e.g. A367.pdf
├── rag/
│   ├── domain/                   🧠 the language of the app, no dependencies
│   │   ├── models.py             SourceRef · Line · Block · PageText · OutlineEntry ·
│   │   │                         ParsedDocument · ChunkingConfig · Chunk
│   │   ├── ids.py                doc_id (uuid5) · content_hash (sha256) · index_signature
│   │   └── errors.py             ExtractionFailed → CorruptPdf
│   ├── ports/                    🔌 what the core needs (Protocols)
│   │   ├── document_source.py    list() · read(ref) -> bytes
│   │   ├── pdf_parser.py         parse(data, doc_id, file_name) -> ParsedDocument
│   │   └── chunker.py            split(doc) -> list[Chunk]
│   ├── adapters/                 🔧 the only code that touches real technology
│   │   ├── sources/local_folder.py   finds PDFs in a folder
│   │   ├── pdf/pymupdf_parser.py     PDF → ParsedDocument (the only PyMuPDF user)
│   │   ├── pdf/contents.py           reads the printed table of contents (CUPRINS)
│   │   ├── pdf/diacritics.py         repairs old Romanian font encodings
│   │   ├── pdf/page_strategy.py      decides "text" vs "ocr" per page
│   │   └── fakes/                    in-memory doubles for tests
│   └── indexing/                 ⚙️ processing steps
│       ├── cleaning.py           Pipes & Filters: headers, figure labels, hyphens
│       └── chunking.py           StructureChunker
├── tests/unit/                   ✅ 160 tests (pytest)
├── requirements.txt
└── pytest.ini
```

---

## 🔄 The indexing flow, step by step

```mermaid
sequenceDiagram
    autonumber
    participant S as LocalFolderSource
    participant P as PyMuPdfParser
    participant C as clean()
    participant K as StructureChunker
    S->>S: list() → [SourceRef A367.pdf]
    S->>P: read(ref) → bytes
    P->>P: pages · blocks · headings · contents
    P->>C: ParsedDocument
    C->>C: drop headers/footers, figure labels, join hy-phens
    C->>K: cleaned ParsedDocument
    K->>K: pieces → sections → fill & flush → merge small
    K-->>K: list[Chunk] (405 for A367)
```

### 1️⃣ Extract: `PyMuPdfParser`

Turns raw PDF bytes into a `ParsedDocument`. This is the **anti-corruption layer**:
PyMuPDF's messy dictionaries never leave this file.

```mermaid
flowchart LR
    B[PDF bytes] --> O{open}
    O -- broken --> E1[❌ CorruptPdf]
    O -- ok --> F[body font size<br/>most common size]
    F --> PG[for each page]
    PG --> RO[reading order<br/>left column, then right]
    RO --> SG[split glued titles]
    SG --> KD[block kind<br/>heading / subheading / paragraph]
    KD --> DI["fix diacritics<br/>Func]iile → Funcțiile"]
    DI --> ST[text or OCR?]
    ST --> PT[PageText]
    PG --> TOC[read CUPRINS<br/>→ outline]
    PT --> PD[ParsedDocument]
    TOC --> PD
```

| Problem in the real PDF | Solution |
|---|---|
| Old "Rom" fonts: `Func]iile`, `ºi`, `þesut` | `diacritics.py` translation table → `Funcțiile`, `și`, `țesut` |
| Two-column pages read across both columns | `_reading_order`: whole left column, then right column |
| Headings are only bigger or bold | `_block_kind`: ≥1.3× body size = heading, ≥1.1× or bold = subheading |
| Bold sentences/formulas taken as titles | `_looks_like_heading`: ≤ 8 words, no final ".", a capital, a 4+ letter word |
| Title printed on top of its paragraph in one block | `_split_glued_title` cuts it off |
| Section structure | `contents.py` reads the printed **CUPRINS** (63 entries, 4 levels) |
| Any unexpected crash | wrapped into one `ExtractionFailed`, so one bad PDF never stops the others |

### 2️⃣ Clean: `cleaning.py` (Pipes & Filters)

```mermaid
flowchart LR
    D[ParsedDocument] --> F1[remove_headers_footers<br/><i>repeated top/bottom lines on ≥3 pages<br/>saved as page.section</i>]
    F1 --> F2[drop_figure_labels<br/><i>tiny callouts: 1, 2, a, b</i>]
    F2 --> F3[join_hyphenated_lines<br/><i>struc- + tura → structura</i>]
    F3 --> R[recompute page_offsets]
    R --> D2[clean ParsedDocument]
```

Each filter is a **pure function** `ParsedDocument → ParsedDocument`. Models are frozen,
so a filter builds a new copy (`model_copy`) and never edits in place.

### 3️⃣ Chunk: `StructureChunker`

Cuts the book into passages of about **350 tokens** that **never cross a section**.
Each chunk carries a **contextual header** (its section path) because that is what gets embedded.

```mermaid
flowchart TD
    D[clean ParsedDocument] --> PC[_pieces<br/>one record per block<br/>+ exact char position<br/>+ section path from CUPRINS]
    PC --> L{for each piece}
    L -- new contents section --> F0[flush, start clean]
    L -- heading / subheading --> F1[flush, update path]
    L -- paragraph --> U[_units<br/>whole, or split into sentences<br/>if > 512 tokens]
    U --> FULL{chunk + unit<br/>> 350 tokens?}
    FULL -- yes --> F2[flush WITH overlap<br/>last sentences ≤ 50 tokens]
    FULL -- no --> ADD[add unit]
    F0 --> L
    F1 --> L
    F2 --> ADD
    ADD --> L
    L -- end --> LAST[final flush]
    LAST --> M[_merge_small<br/>chunks < 100 tokens glued to the previous one<br/>same section only]
    M --> OUT[list of Chunk, numbered 0..n]
```

**Settings** (`ChunkingConfig`): `target 350` · `max 512` · `overlap 50` · `min 100` tokens,
tokens estimated as `characters / 4` until the embedding model is chosen.

**How the section path is built:** the printed table of contents gives the main levels.
A section starts exactly at the block that carries its title, so several sections on one page work.
Headings found by font size are added underneath:

```
II. FUNCȚILE FUNDAMENTALE…  ›  A. Funcțiile de relație  ›  1. Sistemul nervos  ›  Măduva spinării  ›  Meningele spinale
└──── level 1 (part) ─────┘     └──── level 2 ─────┘       └── level 3 ──┘      └─ level 4 ─┘      └ font heading ┘
```

**A real chunk from A367 (pages 20–21):**

```text
II. FUNCȚILE FUNDAMENTALE ALE ORGANISMULUI UMAN › A. Funcțiile de relație › 1. Sistemul nervos › Măduva spinării

Se găsește situată în canalul vertebral, format din suprapunerea orificiilor vertebrale,
pe care însă nu îl ocupă în întregime. Limita superioară a măduvei corespunde găurii
occipitale sau emergenței primului nerv spinal (C1), iar limita inferioară se află în
dreptul vertebrei L2 (fig. 17).

Fig. 17. Creierul și măduva spinării (secțiune sagitală): 1. gaura occipitală; …
```

| Field | Meaning |
|---|---|
| `text` | section path + body: **what gets embedded** |
| `body` | the passage itself: **what is shown to the user** |
| `section_path` | `["II. …", "A. …", "1. Sistemul nervos", "Măduva spinării"]` |
| `page_start` / `page_end` / `page_label` | `20` / `21` / `"20–21"`, for the source popup |
| `char_start` / `char_end` | exact position in the whole book |
| `extraction` | `"text"` or `"ocr"` |

---

## 🧩 The domain models

```mermaid
classDiagram
    class ParsedDocument {
        doc_id: str
        title: str
        file_name: str
        outline: list~OutlineEntry~
        pages: list~PageText~
        page_offsets: list~int~
    }
    class OutlineEntry {
        level: int
        title: str
        page_index: int
    }
    class PageText {
        page_index: int
        page_label: str
        extraction: text|ocr
        section: str
        blocks: list~Block~
        plain_text() str
    }
    class Block {
        kind: paragraph|heading|subheading|table
        lines: list~Line~
    }
    class Line {
        text: str
        y_top: float
        y_bottom: float
    }
    class Chunk {
        doc_id · chunk_index
        text · body
        section_path: list~str~
        page_start · page_end · page_label
        char_start · char_end
        extraction
    }
    ParsedDocument "1" *-- "many" PageText
    ParsedDocument "1" *-- "many" OutlineEntry
    PageText "1" *-- "many" Block
    Block "1" *-- "many" Line
    ParsedDocument ..> Chunk : StructureChunker.split()
```

All models are **frozen Pydantic** value objects with validators (e.g. `page_offsets` must
match the pages, `min < target ≤ max` in `ChunkingConfig`, a chunk's body can't be empty).

---

## 🧠 Design patterns used

| Pattern | Where | Why |
|---|---|---|
| **Ports & Adapters** | `ports/` + `adapters/` | core is independent of PDF libraries and storage |
| **Protocol (structural typing)** | every port | an adapter fits by shape, no inheritance needed |
| **Anti-corruption layer** | `pymupdf_parser.py` | PyMuPDF data never leaks into the core |
| **Strategy** | `page_strategy.py`, `fix_text`, `Chunker` | swap one behaviour without touching the rest |
| **Pipes & Filters** | `cleaning.py` | each cleaning step small, testable, reorderable |
| **Value Objects** | frozen Pydantic models | safe to pass around, never changed by surprise |
| **Exception translation** | parser → `ExtractionFailed` | the pipeline catches one error type per PDF |
| **Greedy fill & flush** | `StructureChunker.split` | simple, predictable chunk sizes |
| **Test doubles** | `adapters/fakes/` | fast tests with no files or PDFs |

---

## 📊 Results on the real book (`A367.pdf`)

| | |
|---|---|
| Book | Romanian biology textbook, 131 pages, two columns, 14.6 MB |
| Parse + clean + chunk | **~4.5 s** |
| Text | ~425,000 characters after cleaning |
| Contents entries read | **63** (4 levels), PDF is 2 pages ahead of the printed numbers |
| Chunks | **405**, median **293** tokens, none over 512 |
| Contents titles present in chunk paths | **60 / 63** (the other 3 have no text of their own) |
| Tests | **160 passing** |

**Known leftovers:** a few figure labels drawn in a scrambled font stay as noise,
some bold inline terms stay inside paragraphs, and images are not read yet.

---

## 🔑 Key decisions

- **Simple over clever.** Only 2–3 PDFs, so everything is **synchronous** (no async), one PDF after another.
- **No OCR engine.** In A367 only the covers have no text layer, so OCR isn't needed yet. `page_strategy` already flags such pages.
- **The book's own contents page decides the structure.** It's exact and free; font sizes only add the small sub-titles.
- **Positions are exact.** `page_offsets` + `char_start/char_end` let the app show the precise passage and page.
- **Images later.** A possible future step: describe figures with a vision model and store them as a `figure` block.

---

## 🚀 How to run

```bash
# 1. environment (Python 3.12, per-project venv)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. tests
pytest -q

# 3. chunk the real book
python - <<'PY'
from pathlib import Path
from rag.adapters.pdf.pymupdf_parser import PyMuPdfParser
from rag.indexing.cleaning import clean
from rag.indexing.chunking import StructureChunker

data = Path("data/A367.pdf").read_bytes()
doc = clean(PyMuPdfParser().parse(data, doc_id="a367", file_name="A367.pdf"))
chunks = StructureChunker().split(doc)

print(len(chunks), "chunks")
print(chunks[41].text[:500])
PY
```

---

## 🗺️ Roadmap

```mermaid
flowchart LR
    S1[✅ Domain + ports] --> S2[✅ Adapters + parser]
    S2 --> S3[✅ Cleaning]
    S3 --> S4[✅ Chunking + contents titles]
    S4 --> S5[⏳ Chunker tests]
    S5 --> S6[⏳ Embedder port + adapter<br/><i>Romanian-capable model</i>]
    S6 --> S7[⏳ Vector store<br/><i>Chroma</i>]
    S7 --> S8[⏳ Indexing pipeline script]
    S8 --> S9[⏳ LangGraph query side<br/><i>rewrite · retrieve · rerank · answer</i>]
    S9 --> S10[⏳ Evaluation<br/><i>20–30 questions, hit@5</i>]
```
