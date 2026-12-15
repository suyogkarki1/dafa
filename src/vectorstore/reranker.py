"""LLM reranker: the LLM ranks the candidate chunks, then penalty chunks are moved above administrative ones"""

import re
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from src.config.config import Config

RERANK_TEMPLATE = '''You are a helpful assistant. Your task is to rank the following documents from most to least relevant to the users question.

Question:'{question}'
Documents:
{documents}

Instructions:
- Think about the relevance of each document to the user's question. The section title in square brackets is the strongest hint of what a document is about.
- If the question is about an offence, documents that state the punishment or penalty are more relevant than administrative provisions.
- Return a list of document indices in ranked order, starting from the most relevant.

output format: comma-separated document indices(eg.,2,1,3,0,....)
Output only the indices.
'''

# Question is about an offence / punishment / what happens to the wrongdoer
_PUNISH_Q = re.compile(
    r"punish|penalt|jail|prison|imprison|fine\b|sentence|"
    r"hurt|injur|assault|theft|steal|murder|kill|rape|fraud|cheat|"
    r"broke|broken|hit |beat|attack|abuse|harass|drug|narcotic|smuggl|bribe|corrupt",
    re.I,
)


class Reranker:
    """Asks the LLM for a ranked list of chunk indices, then applies the legal-intent boost"""

    DOC_CHARS = 800  # per-chunk text sent to the LLM

    def __init__(self, llm=None):
        self.llm = llm
        self.prompt = PromptTemplate.from_template(RERANK_TEMPLATE)

    def _format(self, i: int, d: Document) -> str:
        """'3. [Penal Code, Section 14: Act of a person of unsound mind not to be offence] text...'"""
        m = d.metadata
        if m.get("section_no"):
            label = f"{m.get('act', '')}, Section {m['section_no']}: {m.get('section_title', '')}"
        else:
            label = m.get("act", "")
        if m.get("part", 1) > 1:
            label += " (continued)"
        body = d.page_content.split("\n", 1)[-1]  # header line is already in the label
        return f"{i + 1}. [{label}]\n{body[:self.DOC_CHARS]}"

    def _llm_order(self, query: str, docs: List[Document]) -> List[int]:
        """0-based indices in LLM order; unranked or invalid ones are appended in FAISS order"""
        if self.llm is None:
            self.llm = Config.get_llm()
        lines = [self._format(i, d) for i, d in enumerate(docs)]
        try:
            chain = self.prompt | self.llm
            out = chain.invoke({"question": query, "documents": "\n".join(lines)})
            text = getattr(out, "content", out)
            text = text if isinstance(text, str) else ""
        except Exception as e:  # never let reranking break the app
            print(f"[reranker] LLM rerank failed ({e}); keeping FAISS order")
            text = ""
        order: List[int] = []
        for x in text.split(","):
            if x.strip().isdigit():
                i = int(x.strip()) - 1
                if 0 <= i < len(docs) and i not in order:
                    order.append(i)
        return order + [i for i in range(len(docs)) if i not in order]

    def rerank(self, query: str, docs: List[Document], top_k: int = 5) -> List[Document]:
        if not docs:
            return []
        order = self._llm_order(query, docs)
        n = len(order)
        punish = bool(_PUNISH_Q.search(query))
        scored = []
        for rank, i in enumerate(order):
            d = docs[i]
            score, kind = 1.0 - rank / n, d.metadata.get("chunk_type")
            if punish and kind == "penalty":
                score *= Config.PENALTY_BOOST
            elif punish and kind == "administrative":
                score *= Config.ADMIN_PENALTY
            d.metadata["rerank_score"] = round(score, 4)
            scored.append((score, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_k]]
