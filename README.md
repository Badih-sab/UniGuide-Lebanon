# UniGuide Lebanon

AI-powered university information assistant for Lebanese universities. Ask about tuition, programs, admission, and scholarships using natural language.

## Supported Universities

- BAU — Beirut Arab University
- BOU — University of Balamand
- LAU — Lebanese American University
- LIU — Lebanese International University
- USJ — Universite Saint-Joseph

## Setup

### 1. Clone & install

```bash
git clone <repo-url>
cd AiUniversity
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set your LLM provider:

- **Ollama** (local, free): Install [Ollama](https://ollama.com), then pull models:
  ```bash
  ollama pull qwen3:4b
  ollama pull nomic-embed-text
  ```
- **Groq** (cloud, fast): Get a free API key at [console.groq.com](https://console.groq.com/keys)

### 3. Ingest documents

Place university PDFs in `University-details/<CODE>/` folders, then run:

```bash
python ingest.py
```

### 4. Run

```bash
streamlit run app.py
```

## Project Structure

```
app.py              Streamlit UI
config.py           Configuration & settings
rag.py              RAG pipeline (retrieval + generation)
ingest.py           Document ingestion & chunking
build_db.py         Build ChromaDB vector store
embed_db.py         Embed documents into ChromaDB
llm_factory.py      LLM provider factory (Ollama / Groq)
eval.py             Evaluation runner
eval_dataset.py     Evaluation dataset
components/         Streamlit page components
data/               Raw data files
docs/               Processed documents
```
