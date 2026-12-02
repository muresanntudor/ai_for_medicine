"""Cuts a cleaned ParsedDocument into Chunks, without the pipeline knowing
which chunking method (structure-aware, semantic, parent-child, ...) is used."""

from typing import Protocol
from rag.domain.models import Chunk, ParsedDocument


class Chunker(Protocol):
    """Anything that can split a document into chunks for embedding and search.

    Adapters implement split(); the pipeline only talks to this contract,
    so another chunking method can be swapped in without touching it.
    """

    def split(self, doc: ParsedDocument) -> list[Chunk]:
        """Return the chunks of `doc`.

        Promises:
        - chunks come back in reading order, with chunk_index 0, 1, 2, ...
        - a heading or subheading always starts a new chunk
        - no chunk is ever empty
        - `doc` is only read, never changed (it is frozen anyway)

        Returns an empty list for a document without any text.
        """
        ...
