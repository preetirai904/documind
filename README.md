# DocuMind — RAG-based Document Q&A Assistant

DocuMind lets you ask natural-language questions over your own PDF documents
and get accurate, source-grounded answers — instead of relying on an LLM's
general knowledge (which can be outdated or simply wrong for your data).

## How it works

1. **Ingest** — PDFs are loaded, split into overlapping text chunks, and
   converted into vector embeddings.
2. **Store** — Embeddings are persisted in a local FAISS vector index for
   fast similarity search.
3. **Retrieve** — At query time, the top-k most relevant chunks are fetched
   for the user's question.
4. **Generate** — Retrieved chunks are passed as context to an LLM, which
   produces an answer grounded in the source documents (with page-level
   citations) instead of hallucinating.

```
PDFs → chunk → embed → FAISS index
                              ↓
User question → retrieve top-k chunks → LLM (context + question) → grounded answer
```

## Tech stack

- **Python**, **LangChain** (orchestration)
- **OpenAI API** — `text-embedding-3-small` for embeddings, `gpt-4o-mini` for generation
- **FAISS** — local vector similarity search
- **PyPDF** — PDF parsing

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your OPENAI_API_KEY
```

## Usage

```bash
# 1. Drop your PDFs into data/, then build the index
python src/ingest.py --data_dir data/ --index_dir index/

# 2. Ask a one-off question
python src/query.py --index_dir index/ --question "What is the notice period mentioned in the policy?"

# 3. Or start an interactive chat session
python src/query.py --index_dir index/
```

## Project structure

```
documind/
├── data/           # source PDFs (not committed)
├── index/          # generated FAISS index (not committed)
├── src/
│   ├── ingest.py   # chunking + embedding + indexing pipeline
│   └── query.py    # retrieval + grounded answer generation
├── requirements.txt
└── .env.example
```

## Possible extensions

- Swap the CLI for a Streamlit or FastAPI front end
- Add re-ranking for higher retrieval precision
- Support additional file types (docx, txt, HTML)
- Add conversational memory for multi-turn follow-up questions
