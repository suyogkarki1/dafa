"""Streamlit chat UI for Kanun Sathi: conversational memory + inspectable source chunks"""

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.graph_builder.graph_builder import GraphBuilder
from src.vectorstore.vectorstore import VectorStore

st.set_page_config(page_title="Kanun Sathi", page_icon="⚖️", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 900px; padding-top: 2rem;}
.chunk-meta {font-size: 0.8rem; color: #666;}
.tag {display:inline-block; padding:1px 8px; margin-right:6px; border-radius:10px;
      font-size:0.72rem; background:#eef1f6; color:#334;}
.tag.penalty {background:#fde8e8; color:#9b1c1c;}
.tag.amended {background:#fff4d6; color:#8a5a00;}
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    "Someone hit another person with a bike and broke their leg. What offence is this?",
    "What is the punishment for possessing cannabis?",
    "What are the rights of a child under Nepali law?",
]


@st.cache_resource(show_spinner="Loading laws and models (first run builds the index)...")
def load_system():
    fast_llm = Config.get_fast_llm()
    vs = VectorStore(llm=fast_llm)
    if VectorStore.index_is_current():
        vs.load()
    else:
        processor = DocumentProcessor(Config.CHUNK_SIZE, Config.CHUNK_OVERLAP)
        vs.create_vectorstore(processor.process_urls([Config.DATA_DIR]))
        vs.save()
    graph = GraphBuilder(retriever=vs.get_retriever(), llm=Config.get_llm(), fast_llm=fast_llm)
    graph.build()
    return graph, len(vs.vectorstore.docstore._dict)


def show_chunks(docs):
    """Expandable list of the chunks the answer was based on"""
    with st.expander(f"📚 Relevant chunks ({len(docs)})"):
        for i, d in enumerate(docs, 1):
            m = d.metadata
            tags = f'<span class="tag {m.get("chunk_type")}">{m.get("chunk_type")}</span>'
            if m.get("amended"):
                tags += '<span class="tag amended">amended</span>'
            st.markdown(
                f"**{i}. {m.get('act', '')} — Section {m.get('section_no') or '—'}**"
                f"  \n<span class='chunk-meta'>{m.get('section_title', '')} · {m.get('chapter', '')} · "
                f"pages {m.get('page_start')}–{m.get('page_end')} · "
                f"score {m.get('rerank_score', '—')}</span>  \n{tags}",
                unsafe_allow_html=True,
            )
            st.text(d.page_content)
            st.divider()


def main():
    if "messages" not in st.session_state:
        st.session_state.messages = []  # {"role", "content", "docs"?, "query"?, "time"?}

    graph, n_chunks = load_system()

    with st.sidebar:
        st.title("⚖️ Kanun Sathi")
        st.caption(f"{n_chunks} chunks indexed · top {Config.TOP_K} sent to the LLM")
        st.markdown(f"Memory: last **{Config.MEMORY_TURNS}** turns")
        if st.button("🗑️ New conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.markdown("**Try:**")
        for ex in EXAMPLES:
            if st.button(ex, use_container_width=True):
                st.session_state.pending = ex
        st.caption("General information from the provided texts, not legal advice.")

    st.title("Ask about Nepali law")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("query"):
                    st.caption(f"🔎 Searched: {m['query']} · ⏱️ {m['time']:.1f}s")
                show_chunks(m["docs"])

    question = st.chat_input("Describe a situation or ask about a law...") \
        or st.session_state.pop("pending", None)
    if not question:
        return

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the laws..."):
            t0 = time.time()
            try:
                result = graph.run(question, history=history)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                return
            elapsed = time.time() - t0
        st.markdown(result["answer"])
        st.caption(f"🔎 Searched: {result['search_query']} · ⏱️ {elapsed:.1f}s")
        show_chunks(result["retrieved_docs"])

    st.session_state.messages.append({
        "role": "assistant", "content": result["answer"],
        "docs": result["retrieved_docs"], "query": result["search_query"], "time": elapsed,
    })


main()
