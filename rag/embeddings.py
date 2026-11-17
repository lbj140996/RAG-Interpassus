import json

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import CHUNKS_PATH, EMB_PATH, EMBEDDING_MODEL

MODEL_NAME = EMBEDDING_MODEL


def load_chunks(path):
    chunks_list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            chunks_list.append(json.loads(line))
    return chunks_list


def embed(texts, model):
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
    return embeddings


def load_index():
    if not EMB_PATH.exists():
        raise FileNotFoundError(f"{EMB_PATH} fehlt. Erst erzeugen mit: python -m rag.embeddings")
    vectors = np.load(EMB_PATH)
    chunks = load_chunks(CHUNKS_PATH)
    if len(vectors) != len(chunks):
        raise ValueError(f"{len(vectors)} vectors, but {len(chunks)} chunks. "
                         "Embeddings neu erzeugen mit: python -m rag.embeddings")
    return vectors, chunks


if __name__ == "__main__":
    chunks_list = load_chunks(CHUNKS_PATH)
    embed_texts = [c["embed_text"] for c in chunks_list]

    model = SentenceTransformer(MODEL_NAME)
    embeddings = embed(embed_texts, model)
    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, embeddings)
    print(f"{len(embeddings)} Embeddings gespeichert in {EMB_PATH}")
