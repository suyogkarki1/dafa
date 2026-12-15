"""LangGraph nodes for the RAG workflow: query rewriting, retrieval, answering"""

import re
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.config.config import Config
from src.state.rag_state import RAGState


class RAGNodes:
    """Contains node functions for RAG workflow"""

    REWRITE_PROMPT = (
        "Rewrite the question as a short search query for Nepali statutes. "
        "Use the legal terms the law would use (for example: hurt, grievous hurt, "
        "negligence, compensation, punishment, offence), keep the key facts, "
        "and output only the query. Do not add the country name or the name of the code. If the conversation so far is given, resolve "
        "pronouns and follow-ups ('what about the fine?') so the query stands alone.\n\n"
        "{history}Question: {question}"
    )

    SYSTEM_PROMPT = (
        "You are a helpful assistant for Nepali law. "
        "Answer using only the law text given below the question. "
        "The text may be only a part of the law. "
        "Write in simple, plain words that a person with no legal training can understand. "
        "Always say the name of the Act and the section number when the text shows them. "
        "If the question is about a crime, tell what the punishment is, using the section that states it. "
        "If the law text does not answer the question, say so clearly and do not guess. "
        "Do not use the law of any other country. "
        "End with one short line: this is general information from the given laws, not legal advice."
    )

    def __init__(self, retriever, llm, fast_llm=None):
        self.retriever = retriever
        self.llm = llm                    # writes the answer
        self.fast_llm = fast_llm or llm   # rewrites the query

    @staticmethod
    def _text(response) -> Optional[str]:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            return None
        return re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", content).strip()  # invisible characters

    @staticmethod
    def _history_text(history, turns: int = Config.MEMORY_TURNS, limit: int = 500) -> str:
        """Last few turns as plain text (answers are truncated)"""
        recent = (history or [])[-2 * turns:]
        return "\n".join(f"{m['role'].title()}: {m['content'][:limit]}" for m in recent)

    def _rewrite_query(self, question: str, history=None) -> str:
        """Turn a plain-language situation into legal search terms"""
        hist = self._history_text(history)
        try:
            rewritten = self._text(
                self.fast_llm.invoke(self.REWRITE_PROMPT.format(
                    question=question,
                    history=f"Conversation so far:\n{hist}\n\n" if hist else "",
                ))
            )
            return rewritten or question
        except Exception:
            return question  # never let rewriting break the app

    def retrieve_docs(self, state: RAGState) -> RAGState:
        """Retrieve with the original question plus its legal-terms rewrite"""
        rewritten = self._rewrite_query(state.question, state.history)
        print("[rewrite]", rewritten.encode("ascii", "replace").decode())
        query = f"{state.question}\n{rewritten}" if not state.history else rewritten
        # FAISS searches with the rewrite; the reranker judges against the standalone question
        docs = self.retriever.invoke({"query": query, "question": rewritten if state.history else state.question})
        return RAGState(
            question=state.question, history=state.history,
            search_query=rewritten, retrieved_docs=docs,
        )

    def generate_answer(self, state: RAGState) -> RAGState:
        """Answer from the retrieved Nepal law text with a single LLM call"""
        docs = state.retrieved_docs or []
        # reading order (Act, section, part) is easier to follow than rerank order
        ordered = sorted(docs, key=lambda d: (
            d.metadata.get("act", ""), d.metadata.get("section_no", "").zfill(5), d.metadata.get("part", 1)))
        context = "\n\n---\n\n".join(d.page_content for d in ordered)

        messages = [SystemMessage(content=self.SYSTEM_PROMPT)]
        for m in (state.history or [])[-2 * Config.MEMORY_TURNS:]:
            cls = HumanMessage if m["role"] == "user" else AIMessage
            messages.append(cls(content=m["content"]))
        messages += [
            HumanMessage(
                content=f"Question: {state.question}\n\n"
                        f"Law text from Nepal:\n{context}"
            ),
        ]
        answer = self._text(self.llm.invoke(messages))

        return RAGState(
            question=state.question,
            history=state.history,
            search_query=state.search_query,
            retrieved_docs=state.retrieved_docs,
            answer=answer or "Could not generate answer.",
        )