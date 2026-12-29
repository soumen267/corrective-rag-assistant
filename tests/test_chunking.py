"""Documents with repeated text must still index."""

from langchain_core.documents import Document

import knowledge_base
from chunk_documents import chunk_documents


class StrictVectorStore:
    """Rejects repeated IDs in one call, as Chroma does."""

    def __init__(self) -> None:
        self.ids: list[str] = []

    def add_documents(self, documents, ids):
        assert len(ids) == len(set(ids)), "duplicate chunk IDs"
        assert len(documents) == len(ids)
        self.ids = list(ids)

    def get(self, where, include):
        return {"ids": self.ids}


def test_repeated_chunks_are_kept_once():
    repeated = Document(page_content="Same footer.", metadata={"source": "a.pdf", "page": 0})

    chunks = chunk_documents([repeated, repeated.model_copy(deep=True)])

    assert [chunk.page_content for chunk in chunks] == ["Same footer."]


def test_the_same_text_on_another_page_is_kept():
    pages = [
        Document(page_content="Same footer.", metadata={"source": "a.pdf", "page": page})
        for page in (0, 1)
    ]

    assert [chunk.metadata["page"] for chunk in chunk_documents(pages)] == [0, 1]


def test_index_file_accepts_a_document_with_identical_chunks(tmp_path, monkeypatch):
    paragraph = "Invoices are paid on the first working day of the month. " * 7
    path = tmp_path / "repeated.txt"
    path.write_text(f"{paragraph.strip()}\n\n" * 3, encoding="utf-8")
    store = StrictVectorStore()
    monkeypatch.setattr(knowledge_base, "get_vector_store", lambda: store)

    indexed = knowledge_base.index_file(path, owner_id="alice")

    assert indexed == len(store.ids) == 1
