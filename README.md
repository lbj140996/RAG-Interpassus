# RAG assistant for German occupational therapy regulations

A retrieval-augmented question answering system for occupational therapy practices in Germany.
Staff ask everyday questions ("The doctor marked the prescription as urgent – how soon do I have to
start?") and get a short answer in German, with a citation for each source passage it relies on.

The rules are spread across several long legal documents that partly override each other. The system
covers three of them:

| Document | Scope | Chunks |
|---|---|---|
| Framework contract (*Rahmenvertrag*, § 125 (1) SGB V), version of 16 March 2026 | Contract, Annex 1 (services), Annex 3 (prescriptions and billing) | 218 |
| Therapeutic products directive (*Heilmittel-Richtlinie*, HeilM-RL), in force since 5 August 2025 | Excerpts: prescription rules, occupational therapy, diagnosis groups EN and PS, Annexes 1 and 2 | 84 |
| "Blanko" contract (*Blankoverordnung*, § 125a SGB V), version of 1 April 2024 | Excerpts: contract, Annex 1 (indications, traffic-light system), Annex 3 (prescriptions) | 37 |

Remuneration annexes (prices) are not included.

The user interface, prompts, documents and code comments are in German, because the users and the
source texts are.

> This is a prototype. Its answers can be wrong and are not legal advice.

## How it works

```
PDFs ──> chunkers ──> chunks (JSONL) ──> Gemini embeddings ──> index (.npz)
                                                                  │
question ──> local PII check ──> query embedding ──> top-10 cosine search ──> Gemini ──> answer + citations
```

- **Structure-aware chunking.** Each document type has its own chunker that splits along sections,
  paragraphs, annex items and prescription fields instead of fixed token windows. Chunks have stable,
  readable IDs such as `rv_ergo_p6_a3` (framework contract, § 6 (3)), which are used for citations
  and for evaluation.
- **Simple vector search.** With 339 chunks, a NumPy dot product over normalised vectors is enough,
  so there is no vector database.
- **Grounded answers.** The system prompt restricts the model to the retrieved excerpts, requires a
  chunk ID after each claim, defines a fixed refusal sentence, and explains how the documents relate
  (the directive ranks higher; Blanko rules apply only to Blanko prescriptions).
- **PII check before anything leaves the machine.** Regular expressions and a local spaCy model flag
  names, dates, addresses, phone and insurance numbers. The user confirms each finding, and confirmed
  ones are replaced by placeholders such as `[NAME]`.
- **Feedback loop.** Questions as sent, answers and ratings are stored in a local SQLite database and
  can be exported in the format used by the evaluation.

**Stack:** Python, Gemini API (`gemini-embedding-2` with 1536 dimensions, `gemini-3.5-flash-lite`),
NumPy, PyMuPDF / PyMuPDF4LLM, spaCy, Streamlit.

## Evaluation

The test set has 118 unique questions: 112 answerable ones labelled with the expected chunk IDs, and
6 that the documents cannot answer. The table shows how the last change, moving from local `bge-m3`
embeddings to Gemini embeddings, affected the results (both runs with k = 10):

| Metric | `bge-m3` | `gemini-embedding-2` |
|---|---|---|
| At least one expected chunk retrieved | 105/112 (94%) | **111/112 (99%)** |
| All expected chunks retrieved | 98/112 (88%) | **108/112 (96%)** |
| At least one expected chunk cited | 104/112 (93%) | **111/112 (99%)** |
| Answerable question fully or partly refused | 6/112 | **1/112** |
| Answers citing only retrieved chunks | 117/118 | **118/118** |
| Unanswerable question refused with exactly the fixed sentence | 4/6 | 3/6 |

How to read these numbers:

- The checks are automatic and compare chunk IDs. They do not measure whether the wording of an
  answer is correct.
- The test set was also used during development and there is no separate held-out set, so results on
  new questions may be lower.
- The refusal metric is strict. In the current run, all three misses do refuse, but add a source or a
  short explanation to the fixed sentence.
- The one retrieval miss is "Was regelt § 6 Absatz 3?" ("What does § 6 (3) say?"), which does not name
  a document. The system answered from § 6 of the directive instead of the contract.

The answers of all five runs are stored in `evaluation/runs/`.

## Setup

Developed with Python 3.11 on Windows. You need a [Gemini API key](https://aistudio.google.com/apikey).

```powershell
git clone https://github.com/lbj140996/RAG-Interpassus.git
cd RAG-Interpassus
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt            # or requirements-lock.txt for exact versions
python -m spacy download de_core_news_lg   # German model for the PII check
$env:GEMINI_API_KEY = "your-key"
```

The search index is included in the repository, so it does not have to be built first.

## Usage

Run all commands from the project root.

```powershell
# Web app at http://localhost:8501
streamlit run app.py --server.address localhost

# Ask a single question on the command line (without the PII check)
python -m rag.answer "Wie lange ist eine Verordnung gültig?"

# Evaluate the stored answers (no API calls)
python -m evaluation.eval

# Generate new answers, here for one document only (uses the API)
python -m evaluation.eval --doc anlage1 --regenerate

# Compare two runs
python -m evaluation.compare_runs evaluation/runs/2026-11-20_4_mit_blanko_k10.jsonl

# Try the PII check, export rated answers
python -m frontend.pii "Frau Müller, Tel. 0221 1234567"
python -m frontend.export --rated
```

Without `--server.address localhost`, the app is reachable from the whole local network. That is the
setting in `.streamlit/config.toml`, meant for test users in the same office and also used by
`start_testbetrieb.bat`. The app has no login, so do not expose it to the internet.

### Rebuilding the index

Needed after changes to the documents, the chunkers or the embedding model:

```powershell
python -m chunking.chunk_rahmenvertrag
python -m chunking.chunk_heilmrl
python -m chunking.chunk_blanko
python -m rag.embeddings                   # about 340 API calls
python -m evaluation.eval --regenerate     # check for regressions
```

## Project structure

```
app.py         Streamlit app
rag/           Core: configuration, embeddings, search, prompt and answer generation
chunking/      One chunker per document
frontend/      PII check, interaction log, feedback export
evaluation/    Test questions, stored answers and runs, evaluation scripts
assets/        Source PDFs
data/          Generated chunks and embedding index
logs/          Local interaction log (created at runtime, not in the repository)
```

Models, embedding dimension and the number of retrieved chunks are set in `rag/config.py`.

## Privacy and limitations

- Questions are sent to the Google Gemini API. The PII check lowers the risk of sending patient data
  but cannot catch everything, and users can choose to send a flagged passage unchanged.
- Feedback comments are stored locally without a PII check.
- The documents are snapshots. Later amendments are not picked up automatically.
- Each question is answered on its own; the chat does not use earlier messages as context.

## Source documents

The PDFs in `assets/` were published by the GKV-Spitzenverband (contracts) and the Gemeinsamer
Bundesausschuss (directive). They are not my work; the official publications are authoritative.
