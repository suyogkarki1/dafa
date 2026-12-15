"""Vector store module: plain FAISS similarity search followed by a reranker"""

from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from src.config.config import Config
from src.vectorstore.reranker import Reranker


class VectorStore:
    """FAISS store: fetch FETCH_K candidates, rerank, return the best TOP_K"""

    def __init__(self, embedding_model: Optional[Embeddings] = None, use_reranker: bool = True, llm=None):
        self.embedding = embedding_model or Config.get_embeddings()
        self.vectorstore: Optional[FAISS] = None
        self.use_reranker = use_reranker
        self.llm = llm
        self._reranker: Optional[Reranker] = None

    # ---------- build / save / load ----------

    def create_vectorstore(self, documents: List[Document]):
        """Create the FAISS index from chunks"""
        self.vectorstore = FAISS.from_documents(documents, self.embedding)

    # Bump when chunking or metadata changes so old indexes are rebuilt.
    INDEX_VERSION = "structured-v6"

    def save(self, path: str = Config.INDEX_PATH):
        if self.vectorstore is None:
            raise ValueError("Nothing to save.")
        self.vectorstore.save_local(path)
        (Path(path) / "version.txt").write_text(self.INDEX_VERSION)

    @classmethod
    def index_is_current(cls, path: str = Config.INDEX_PATH) -> bool:
        stamp = Path(path) / "version.txt"
        return stamp.exists() and stamp.read_text().strip() == cls.INDEX_VERSION

    def load(self, path: str = Config.INDEX_PATH):
        self.vectorstore = FAISS.load_local(
            path, self.embedding, allow_dangerous_deserialization=True
        )

    # ---------- retrieval ----------

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker(self.llm)
        return self._reranker

    def search(self, query: str, k: int = Config.TOP_K, fetch: int = Config.FETCH_K,
               rerank_query: Optional[str] = None) -> List[Document]:
        """FAISS top-`fetch` for `query`, then rerank down to `k` against `rerank_query` (default: query)"""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        candidates = self.vectorstore.similarity_search(query, k=fetch)
        if self.use_reranker:
            return self.reranker.rerank(rerank_query or query, candidates, top_k=k)
        return candidates[:k]

    def get_retriever(self):
        """Retriever object with .invoke(query)"""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")

        def run(x):
            # str: plain query; dict: {"query": search text, "question": text to rerank against}
            if isinstance(x, dict):
                return self.search(x["query"], rerank_query=x.get("question"))
            return self.search(x)

        return RunnableLambda(run)

    def retrieve(self, query: str, k: int = Config.TOP_K, rerank_query: Optional[str] = None) -> List[Document]:
        return self.search(query, k=k, rerank_query=rerank_query)
