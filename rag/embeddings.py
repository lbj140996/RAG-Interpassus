import json
import time

import numpy as np

from .config import CHUNKS_PATHS, EMB_PATH, EMBEDDING_DIM, EMBEDDING_MODEL, QUESTION_EMB_PATH

MODELS = {
    "gemini-embedding-001": dict(batch=50, task_type=True,
                                 doc=lambda t: t, query=lambda t: t),
    "gemini-embedding-2": dict(batch=1, task_type=False,
                               doc=lambda t: f"title: none | text: {t}",
                               query=lambda t: f"task: search result | query: {t}"),
}

_client = None


def client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client()
    return _client



def load_chunks(path):
    chunks_list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            chunks_list.append(json.loads(line))
    return chunks_list


def load_all_chunks(paths=CHUNKS_PATHS):
    """Chunks aller Dokumente in fester Reihenfolge (passend zu den Zeilen des Index)."""
    chunks_list = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{path} fehlt. Erst den passenden Chunker ausführen "
                                    "(siehe README, Abschnitt 'Nach Änderungen').")
        chunks_list += load_chunks(path)
    ids = [c["chunk_id"] for c in chunks_list]
    if len(ids) != len(set(ids)):
        raise ValueError("Doppelte chunk_ids über die Chunk-Dateien hinweg")
    return chunks_list



def normalize(m, dim=None):
    m = np.asarray(m, dtype=np.float32)
    if dim:
        m = m[..., :dim]
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def _call(model, texts, task_type, retries):
    from google.genai import types
    cfg = types.EmbedContentConfig(task_type=task_type) if task_type else None
    for attempt in range(retries + 1):
        try:
            r = client().models.embed_content(model=model, contents=texts, config=cfg)
            if len(r.embeddings) != len(texts):
                raise ValueError(f"{len(texts)} Texte, aber {len(r.embeddings)} Vektoren")
            return [e.values for e in r.embeddings]
        except ValueError:
            raise
        except Exception as e:  
            if attempt == retries:
                raise
            time.sleep(30 * (attempt + 1) if "429" in str(e) else 2 ** attempt)


def embed_texts(texts, kind, model=EMBEDDING_MODEL, retries=7):
    """kind: 'doc' (Chunks) oder 'query' (Fragen). -> normierte Vektoren in voller Dimension."""
    spec = MODELS[model]
    texts = [spec[kind](t) for t in texts]
    task_type = ("RETRIEVAL_DOCUMENT" if kind == "doc" else "RETRIEVAL_QUERY") if spec["task_type"] else None
    vecs = []
    for i in range(0, len(texts), spec["batch"]):
        vecs += _call(model, texts[i:i + spec["batch"]], task_type, retries)
    return normalize(vecs)


def embed_query(question, dim=EMBEDDING_DIM):
    """Eine Nutzerfrage einbetten. Wenige Wiederholungen, damit die App nicht minutenlang hängt."""
    return normalize(embed_texts([question], "query", retries=2), dim)[0]



def build_index():
    chunks = load_all_chunks()
    print(f"Berechne {len(chunks)} Embeddings mit {EMBEDDING_MODEL} ...")
    vectors = embed_texts([c["embed_text"] for c in chunks], "doc")
    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EMB_PATH, vectors=vectors, chunk_ids=np.array([c["chunk_id"] for c in chunks]),
             model=EMBEDDING_MODEL)
    print(f"{len(vectors)} Embeddings gespeichert in {EMB_PATH}")


def load_index(dim=EMBEDDING_DIM):
    """-> (Vektoren, Chunks). Bricht ab, wenn der Index nicht zu Modell oder Chunks passt."""
    if not EMB_PATH.exists():
        raise FileNotFoundError(f"{EMB_PATH} fehlt. Erst erzeugen mit: python -m rag.embeddings")
    data = np.load(EMB_PATH)
    chunks = load_all_chunks()
    if str(data["model"]) != EMBEDDING_MODEL:
        raise ValueError(f"{EMB_PATH} enthält Vektoren von {data['model']}, konfiguriert ist {EMBEDDING_MODEL}")
    if list(data["chunk_ids"]) != [c["chunk_id"] for c in chunks]:
        raise ValueError(f"{EMB_PATH} passt nicht zu den aktuellen Chunks. "
                         "Embeddings neu erzeugen mit: python -m rag.embeddings")
    return normalize(data["vectors"], dim), chunks


def embed_questions(questions, dim=EMBEDDING_DIM):
    """Fragen-Vektoren für die Evaluation, mit Cache (nur fehlende Fragen gehen an die API)."""
    cache = {}
    if QUESTION_EMB_PATH.exists():
        data = np.load(QUESTION_EMB_PATH)
        cache = dict(zip(data["questions"].tolist(), data["vectors"]))
    missing = [q for q in dict.fromkeys(questions) if q not in cache]
    if missing:
        print(f"Bette {len(missing)} neue Testfrage(n) ein ...")
        cache.update(zip(missing, embed_texts(missing, "query")))
        keys = list(cache)
        np.savez(QUESTION_EMB_PATH, questions=np.array(keys),
                 vectors=np.array([cache[k] for k in keys]), model=EMBEDDING_MODEL)
    return normalize([cache[q] for q in questions], dim)


if __name__ == "__main__":
    build_index()
