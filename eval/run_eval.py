"""Retrieval evaluation: does a gold section appear in the top-k chunks?

Usage:  python eval/run_eval.py            (uses cached rewrites if present)
        python eval/run_eval.py --fresh    (re-run the LLM rewrite)

Reports, over eval/questions.json:
  FAISS@5, FAISS@10   embeddings only (no rerank)
  Rerank@5            full pipeline (rewrite + FAISS 10 + LLM rerank -> 5)
A question is a HIT when any retrieved chunk belongs to any gold (Act, section).
Per-question detail goes to eval/results.json.
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.node.reactnode import RAGNodes
from src.vectorstore.vectorstore import VectorStore

EVAL = Path(__file__).parent
CACHE = EVAL / "rewrites.json"


def is_hit(docs, gold):
    return any(any(key in d.metadata["act"] and d.metadata["section_no"] == sec for key, sec in gold)
               for d in docs)


def main():
    fresh = "--fresh" in sys.argv
    questions = json.loads((EVAL / "questions.json").read_text(encoding="utf-8"))
    cache = {} if fresh or not CACHE.exists() else json.loads(CACHE.read_text(encoding="utf-8"))

    fast = Config.get_fast_llm()
    vs = VectorStore(llm=fast)
    if VectorStore.index_is_current():
        vs.load()
    else:
        vs.create_vectorstore(DocumentProcessor(Config.CHUNK_SIZE, Config.CHUNK_OVERLAP)
                              .process_urls([Config.DATA_DIR]))
        vs.save()
    nodes = RAGNodes(retriever=None, llm=fast)

    rows = []
    for item in questions:
        q = item["q"]
        if q not in cache:
            cache[q] = nodes._rewrite_query(q)
            CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
            time.sleep(1)
        rewritten = cache[q]
        cands = vs.vectorstore.similarity_search(f"{q}\n{rewritten}", k=Config.FETCH_K)
        faiss5, faiss10 = is_hit(cands[:5], item["gold"]), is_hit(cands, item["gold"])
        final = vs.reranker.rerank(q, list(cands), top_k=Config.TOP_K)
        rerank5 = is_hit(final, item["gold"])
        rows.append({**item, "rewrite": rewritten, "faiss5": faiss5, "faiss10": faiss10,
                     "rerank5": rerank5,
                     "retrieved": [f'{d.metadata["act"][:14]} s.{d.metadata["section_no"]}' for d in final]})
        print(f'{item["id"]:>2} F5={int(faiss5)} F10={int(faiss10)} R5={int(rerank5)}  {q[:60]}')
        time.sleep(1)

    def rate(key, subset=None):
        s = [r for r in rows if subset is None or r["kind"] == subset]
        return f'{sum(r[key] for r in s)}/{len(s)} = {100*sum(r[key] for r in s)/len(s):.0f}%'

    print("\n               FAISS@5     FAISS@10    Rerank@5")
    for label, sub in [("all", None), ("story", "story"), ("direct", "direct")]:
        print(f"{label:<8} {rate('faiss5', sub):>12} {rate('faiss10', sub):>12} {rate('rerank5', sub):>12}")
    print("\nMissed at Rerank@5:")
    for r in rows:
        if not r["rerank5"]:
            print(f'  {r["id"]}. {r["q"]}\n     gold={r["gold"]} got={r["retrieved"]}')
    (EVAL / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
