# RAG Rahmenvertrag Ergotherapie

Beantwortet Fragen zum Rahmenvertrag Ergotherapie nach § 125 Abs. 1 SGB V
(Lesefassung 16.03.2026, inkl. Anlage 1 und Anlage 3) mit Quellenangaben.

## Ordnerstruktur

```
assets/        Quelldokumente (PDFs)
chunking/      Chunker: zerlegt die PDFs in Abschnitte (Chunks)
data/          Erzeugte Daten: chunks.jsonl, paragraphs.json, embeddings.npy
rag/           Kernlogik
  config.py      Pfade, Modelle, Anzahl abgerufener Chunks (K_RETRIEVALS)
  embeddings.py  Embeddings berechnen und laden
  search.py      Vektorsuche
  answer.py      Systemprompt und Antwort mit Gemini
evaluation/    Testfragen, gespeicherte Antworten, Auswertung
```

## Einrichtung

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m rag.embeddings          # erzeugt data/embeddings.npy (lädt beim ersten Mal bge-m3)
```

Für Antworten wird ein Gemini-API-Key in der Umgebungsvariable `GEMINI_API_KEY` benötigt.

## Benutzung

Alle Befehle aus dem Projektordner und mit `python -m` ausführen:

```powershell
python -m rag.answer "Wie lange ist eine Verordnung gültig?"   # eine Frage stellen
python -m evaluation.eval                                      # Testfragen auswerten
python -m evaluation.eval --doc anlage1 --regenerate           # Antworten neu erzeugen (API-Kosten)
```

## Nach Änderungen an Dokumenten oder Chunker

```powershell
python -m chunking.chunk_rahmenvertrag   # schreibt data/chunks.jsonl und data/paragraphs.json
python -m rag.embeddings                 # Embeddings neu berechnen (sonst passen sie nicht zu den Chunks)
python -m evaluation.eval --regenerate   # prüfen, ob sich die Antworten verschlechtert haben
```
