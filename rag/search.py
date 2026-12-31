import sys

import numpy as np

from .embeddings import embed_query, embed_questions, load_index


class Searcher:
    def __init__(self):
        self.vectors, self.chunks = load_index()
        self.query_cache = {}

    def preload_questions(self, questions):
        """Testfragen aus dem Cache in evaluation/ laden, damit die Evaluation keine Embedding-Aufrufe braucht."""
        questions = list(dict.fromkeys(questions))
        self.query_cache.update(zip(questions, embed_questions(questions)))

    def search(self, query, k):
        query_emb = self.query_cache.get(query)
        if query_emb is None:
            query_emb = embed_query(query)
        s = self.vectors @ query_emb
        top_s = np.argsort(s)[::-1][:k]
        return [(self.chunks[i], s[i]) for i in top_s]


def unpack(x):
    return [tup[0] for tup in x]


if __name__ == "__main__":
    searcher = Searcher()
    query = " ".join(sys.argv[1:]) or "Darf ich mit Ärzten zusammenarbeiten, damit sie mir Patienten schicken?"
    for result, score in searcher.search(query, 30):
        print(f"Chunk: {result['chunk_id']}, score: {score:.3f}, pages: {result['pages']}")
