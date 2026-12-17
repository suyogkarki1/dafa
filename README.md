# Kanun Sathi ⚖️

A conversational RAG assistant for Nepali law. Describe a situation or ask about a statute, and it finds the relevant sections, answers in plain language, and shows the exact text it used.

> General information from the provided legal texts, **not legal advice**.

## Features

- **Section-aware chunking.** PDFs are cut by section and chapter, not at arbitrary lengths. Every chunk starts with a header such as `Narcotic Drugs (Control) Act, 2033, Section 14 (continued): Penalties`.
- **Context lines.** A continuation chunk records the clause it sits under (for example `[Context: (d) Anyone who produces, sells ... shall be punished as follows:-]`), so a penalty tier is never read against the wrong offence.
- **Rich metadata.** Act, chapter, section number and title, page range, part, chunk type (penalty, definition, procedure, administrative, general) and an `amended` flag.
- **Clean text.** Amendment symbols and footnotes are stripped from the text, and the information is kept in metadata.
- **Retrieve, then rerank.** FAISS fetches 10 candidates, an LLM reranks them (with the section title visible), and only the top 5 reach the answer model.
- **Conversational memory.** Follow-ups such as "what is the punishment for it?" are rewritten into standalone queries using the last few turns.
- **Transparent answers.** The chat UI shows the rewritten search query, response time and the original text, metadata and rerank score of every chunk used.

## How it works

```
PDF -> clean -> split by section/chapter -> header + context + metadata
    -> MiniLM embeddings -> FAISS index (saved to disk)

question (+ recent chat)
    -> rewrite into legal search terms          (gpt-oss-20b)
    -> FAISS top 10
    -> LLM rerank against the original question (gpt-oss-20b)
    -> top 5 chunks, in document order
    -> answer in plain words, citing Act + section (gpt-oss-120b)
```

The workflow is a two-node LangGraph graph (`retriever` -> `responder`).

## Data

Seven Acts from the Nepal Law Commission (`data/`): the National Penal Code, Civil Code and Criminal Procedure Code (2017), the Constitution of Nepal, the Act Relating to Children, the Criminal Offences (Sentencing and Administration) Act, and the Narcotic Drugs (Control) Act. About 2,500 chunks in total.

## Setup

Requires Python 3.13 and a free [Groq](https://console.groq.com) API key.

```bash
git clone https://github.com/suyogkarki1/kanun-sathi.git
cd kanun-sathi
pip install -r requirements.txt        # or: uv sync
echo GROQ_API_KEY=your_key_here > .env
```

## Run

```bash
streamlit run streamlit_app.py         # chat UI
python main.py                         # terminal chat
python main.py --chunks                # inspect the chunks
python main.py --retrieve "your question"   # inspect retrieval only
```

The first start builds the FAISS index (a few minutes, on CPU) and saves it to `faiss_index/`. Later starts load it in seconds. It is rebuilt automatically when `INDEX_VERSION` in `src/vectorstore/vectorstore.py` changes. Delete the folder to force a rebuild.

## Configuration

`src/config/config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `openai/gpt-oss-120b` | writes the answer |
| `FAST_LLM_MODEL` | `openai/gpt-oss-20b` | query rewrite and rerank (separate Groq quota) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 200 | used inside long sections |
| `FETCH_K` | 10 | candidates taken from FAISS |
| `TOP_K` | 5 | chunks sent to the answer model |
| `MEMORY_TURNS` | 4 | past turns used for follow-ups |

## Project layout

```
data/                    source PDFs
src/config/              settings
src/document_ingestion/  loading, cleaning, section-aware chunking, metadata
src/vectorstore/         FAISS store and LLM reranker
src/node/                rewrite, retrieve and answer steps
src/graph_builder/       LangGraph workflow
src/state/               workflow state
streamlit_app.py         chat UI
main.py                  command-line entry point
eval/                    retrieval test set and runner
```

## Evaluation

A small retrieval test set lives in `eval/`: 35 hand-labelled questions (24 everyday situations, 11 direct legal questions), each with the Act and section(s) that should be found. A question is a hit when any of the 5 chunks sent to the answer model comes from a labelled section.

| | Top 5 | Top 10 |
|---|---|---|
| FAISS only (embeddings) | 80% (28/35) | 86% (30/35) |
| Full pipeline (rewrite + rerank to 5) | **86% (30/35)** | n/a |

The reranker's gain comes from pulling relevant chunks from ranks 6-10 into the top 5. Of the 5 misses, 2 are real (fake goods / cheating, abortion) and 3 are near misses where the pipeline found neighbouring sections of the same topic (partition share, adoption, bail).

```bash
python eval/run_eval.py            # uses cached query rewrites
python eval/run_eval.py --fresh    # re-run the LLM rewrite too
```

Caveats: 35 questions is small (one question moves the score about 3 points), the labels were written by the author and are not reviewed by a lawyer, and only retrieval is measured, not answer quality.

## Limitations

- Answers are only as good as the retrieved text. Always check the cited section in the chunk panel.
- Chunk types are rule-based and sometimes wrong. They are used only for a small tie-break and for UI labels.
- A few sections (about 6 across the Constitution, Sentencing Act and Civil Code) are not detected, some because they are deleted in the source.
- Groq's free tier limits requests per day per model. Each question uses one call to the answer model and two to the small model.
- Only the supplied Acts are covered. Rules, regulations and case law are not included.
