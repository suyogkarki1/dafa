"""RAG state definition for LangGraph"""

from typing import Dict, List
from pydantic import BaseModel
from langchain_core.documents import Document


class RAGState(BaseModel):
    """State object for RAG workflow"""

    question: str
    history: List[Dict[str, str]] = []   # [{"role": "user"|"assistant", "content": ...}]
    search_query: str = ""               # standalone, legal-terms query actually used
    retrieved_docs: List[Document] = []
    answer: str = ""
