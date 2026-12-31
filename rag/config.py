from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ASSETS_DIR = ROOT / "assets"

DATA_DIR = ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"                    # Rahmenvertrag (chunk_rahmenvertrag)
PARAGRAPHS_PATH = DATA_DIR / "paragraphs.json"
HEILMRL_CHUNKS_PATH = DATA_DIR / "chunks_heilmrl.jsonl"    # Heilmittel-Richtlinie (chunk_heilmrl)
HEILMRL_PARAGRAPHS_PATH = DATA_DIR / "paragraphs_heilmrl.json"
BLANKO_CHUNKS_PATH = DATA_DIR / "chunks_blanko.jsonl"      # Blanko-Vertrag § 125a (chunk_blanko)
BLANKO_PARAGRAPHS_PATH = DATA_DIR / "paragraphs_blanko.json"
CHUNKS_PATHS = [CHUNKS_PATH, HEILMRL_CHUNKS_PATH, BLANKO_CHUNKS_PATH]

REFUSAL = "Dazu enthalten die vorliegenden Auszüge aus Heilmittel-Richtlinie und Verträgen keine Angaben."

EVAL_DIR = ROOT / "evaluation"
QUESTIONS_PATH = EVAL_DIR / "test_questions.jsonl"
ANSWERS_PATH = EVAL_DIR / "test_answers.jsonl"


EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 1536
EMB_PATH = DATA_DIR / f"embeddings_{EMBEDDING_MODEL}.npz"
QUESTION_EMB_PATH = EVAL_DIR / f"question_embeddings_{EMBEDDING_MODEL}.npz"
GEMINI_MODEL = "gemini-3.5-flash-lite"
K_RETRIEVALS = 10
