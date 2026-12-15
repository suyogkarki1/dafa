"""Main application entry point for Agentic RAG system"""

import random
import sys
from collections import Counter
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder


def inspect_chunks(samples: int = 5):
    """Load and split the PDFs, then print what the chunks look like (no LLM, no embeddings)."""
    processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    raw_docs = processor.load_documents([Config.DATA_DIR])
    chunks = processor.split_documents(raw_docs)

    print(f"\nPages loaded:   {len(raw_docs)}")
    print(f"Chunks created: {len(chunks)}")

    sizes = [len(c.page_content) for c in chunks]
    print(f"Chunk size (chars): min {min(sizes)}, avg {sum(sizes)//len(sizes)}, max {max(sizes)}")

    print("\nChunks per file:")
    per_file = Counter(c.metadata.get("source", "?") for c in chunks)
    for src, n in per_file.most_common():
        print(f"{n:5d}  {src}")

    print(f"\n{samples} random chunks:")
    for c in random.sample(chunks, min(samples, len(chunks))):
        print("=" * 70)
        print("source:", c.metadata.get("source"), "| page:", c.metadata.get("page"))
        print("-" * 70)
        print(c.page_content)

def test_retrieval(question: str, show: int = Config.TOP_K):
    """Rewrite the question, retrieve, and list the top results compactly."""
    from src.node.reactnode import RAGNodes

    processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    llm = Config.get_fast_llm()
    vs = VectorStore(llm=llm)
    if VectorStore.index_is_current():
        print("Loading saved index...")
        vs.load()
    else:
        print("Building index (first time only)...")
        vs.create_vectorstore(processor.process_urls([Config.DATA_DIR]))
        vs.save()

    nodes = RAGNodes(retriever=None, llm=llm)
    rewritten = nodes._rewrite_query(question)
    print(f"\nQuestion:  {question}")
    print(f"Rewritten: {rewritten}\n")

    results = vs.retrieve(f"{question}\n{rewritten}", k=show, rerank_query=question)
    for i, d in enumerate(results, 1):
        m = d.metadata
        body = d.page_content.split("\n", 1)[-1].replace("\n", " ")
        print(f"[{i}] {m.get('act','')[:30]} s.{m.get('section_no')} [{m.get('chunk_type')}] "
              f"score={m.get('rerank_score')} p{m.get('page_start')}: {body[:100]}")


class AgenticRAG:
    """Main Agentic RAG application"""

    def __init__(self, urls=None):
        """
        Initialize Agentic RAG system

        Args:
            urls: List of sources to process (uses the data folder if None)
        """
        print("🚀 Initializing Agentic RAG System...")

        self.urls = urls or [Config.DATA_DIR]

        # Initialize components
        self.llm = Config.get_llm()
        self.fast_llm = Config.get_fast_llm()
        self.doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        self.vector_store = VectorStore(llm=self.fast_llm)

        # Process documents and create vector store
        self._setup_vectorstore()

        # Build graph
        self.graph_builder = GraphBuilder(
            retriever=self.vector_store.get_retriever(),
            llm=self.llm,
            fast_llm=self.fast_llm,
        )
        self.graph_builder.build()
        self.history = []  # conversational memory

        print("✅ System initialized successfully!\n")

    def _setup_vectorstore(self):
        """Setup vector store with processed documents"""
        if VectorStore.index_is_current():
            print("🔍 Loading saved index...")
            self.vector_store.load()
            return
        print(f"📄 Processing {len(self.urls)} sources...")
        documents = self.doc_processor.process_urls(self.urls)
        print(f"📊 Created {len(documents)} document chunks")

        print("🔍 Creating vector store...")
        self.vector_store.create_vectorstore(documents)
        self.vector_store.save()

    def ask(self, question: str) -> str:
        """
        Ask a question to the RAG system

        Args:
            question: User question

        Returns:
            Generated answer
        """
        print(f"❓ Question: {question}\n")
        print("🤔 Processing...")

        result = self.graph_builder.run(question, history=self.history)
        answer = result['answer']
        self.history += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}]

        print(f"✅ Answer: {answer}\n")
        return answer

    def interactive_mode(self):
        """Run in interactive mode"""
        print("💬 Interactive Mode - Type 'quit' to exit\n")

        while True:
            question = input("Enter your question: ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break

            if question:
                self.ask(question)
                print("-" * 80 + "\n")


def main():
    """Main function"""
    print(">>> main started, args:", sys.argv[1:])

    if "--chunks" in sys.argv:
        inspect_chunks()
        return

    if "--retrieve" in sys.argv:
        args = [a for a in sys.argv[1:] if a != "--retrieve"]
        question = " ".join(args) or (
            "Someone hit another person with a bike and broke their leg. "
            "What offence is this?"
        )
        test_retrieval(question)
        return

    rag = AgenticRAG()
    rag.interactive_mode()

if __name__ == "__main__":
    main()