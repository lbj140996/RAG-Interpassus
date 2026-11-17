from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Quelldokumente (PDFs)
ASSETS_DIR = ROOT / "assets"

# Erzeugte Daten: Chunks (vom Chunker) und Embeddings (von rag.embeddings)
DATA_DIR = ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
PARAGRAPHS_PATH = DATA_DIR / "paragraphs.json"
EMB_PATH = DATA_DIR / "embeddings.npy"

# Evaluation
EVAL_DIR = ROOT / "evaluation"
QUESTIONS_PATH = EVAL_DIR / "test_questions.jsonl"
ANSWERS_PATH = EVAL_DIR / "test_answers.jsonl"

# Modelle und Retrieval
EMBEDDING_MODEL = "BAAI/bge-m3"
GEMINI_MODEL = "gemini-3.5-flash-lite"
K_RETRIEVALS = 7
