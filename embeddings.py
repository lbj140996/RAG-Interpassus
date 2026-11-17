from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import json


CHUNKS_PATH = Path("C:/Users/interpassus/RAG/chunks.jsonl")
PAR_PATH = Path("C:/Users/interpassus/RAG/paragraphs.json")
MODEL_NAME = "BAAI/bge-m3"
EMB_PATH = Path("C:/Users/interpassus/RAG/data/embeddings.npy")


def load_chunks(path):
    chunks_list = []
    with open(path, "r",encoding="utf-8") as f:
        for line in f:
            chunks_list.append(json.loads(line))
    return chunks_list    

def embed(texts, model):    
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=16,show_progress_bar=False)
    return embeddings

def load_index():
    vectors = np.load(EMB_PATH)
    chunks = load_chunks(CHUNKS_PATH)
    if len(vectors) != len(chunks):
        raise ValueError(f"{len(vectors)} vectors, but {len(chunks)} chunks.")
    return vectors, chunks
    

if __name__ == "__main__":
    chunks_list = load_chunks(CHUNKS_PATH)

    chunks_ids=[]
    embed_texts=[]

    for c in chunks_list:
        chunks_ids.append(c["chunk_id"])
        embed_texts.append(c["embed_text"])
    
    model = SentenceTransformer(MODEL_NAME)


    embeddings = embed(embed_texts, model)
    np.save(EMB_PATH, embeddings)




