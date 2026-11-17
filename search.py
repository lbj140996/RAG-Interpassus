import json
import numpy as np 
from sentence_transformers import SentenceTransformer
from embeddings import load_index, embed
from embeddings import EMB_PATH, MODEL_NAME

class Searcher:
    def __init__(self):
        self.vectors, self.chunks = load_index()
        self.model = SentenceTransformer(MODEL_NAME)
        
    def search(self,query, k):
        query_emb = embed(query, self.model)
        s = self.vectors @ query_emb
        top_s_reverse = np.argsort(s)[-k:]
        top_s = top_s_reverse[::-1]
        chunks = []
        k_scores = []
        for i in top_s:
            chunks.append(self.chunks[i])
            k_scores.append(s[i])
        return  list(zip(chunks,k_scores))
    


def unpack(x):
    return [tup[0] for tup in x]
    
if __name__ == "__main__":
    searcher = Searcher()
    query = "Darf ich mit Ärzten zusammenarbeiten, damit sie mir Patienten schicken?"
    answers = searcher.search(query,30)
    for result, k_score in answers:
        print(f"Chunk: {result['chunk_id']}, score: {k_score}, pages: {result['pages']}")
    