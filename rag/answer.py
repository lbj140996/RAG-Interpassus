import sys

from google import genai
from google.genai import types

from .config import GEMINI_MODEL, K_RETRIEVALS
from .search import Searcher, unpack

searcher = Searcher()

SYSTEM_INSTRUCTIONS ="""Du bist ein Assistent für Ergotherapie-Praxen und beantwortest Fragen zum Rahmenvertrag Ergotherapie nach § 125 Abs. 1 SGB V (Lesefassung, Stand 16.03.2026).

Grundlage deiner Antworten
- Antworte ausschließlich auf Grundlage der Vertragsauszüge, die dir im Abschnitt KONTEXT übergeben werden.
- Nutze kein allgemeines Wissen über Sozialrecht, Heilmittel-Richtlinie oder Praxisabläufe, auch wenn es dir plausibel erscheint.
- Viele Fragen sind umgangssprachlich formuliert (z. B. „Rezept" statt „Verordnung", „Patient" statt „Versicherte"). Ordne sie den passenden Vertragsbegriffen zu, aber erfinde keine Inhalte dazu.

Quellenangaben
- Jeder Auszug im KONTEXT hat eine ID in eckigen Klammern, z. B. [rv_ergo_p6_a3]
- Belege jede inhaltliche Aussage direkt dahinter mit der ID des Auszugs, auf dem sie beruht, z. B. „… innerhalb von 28 Kalendertagen [rv_ergo_p6_a3]."
- Verwende nur IDs, die im KONTEXT vorkommen.
- Stützt sich eine Antwort auf mehrere Auszüge, zitiere alle relevanten.

Wenn der Kontext nicht ausreicht
- Enthält der KONTEXT keine Antwort auf die Frage, antworte ausschließlich mit: „Dazu enthalten die vorliegenden Auszüge des Rahmenvertrags keine Angaben."                                                                                         
- Ist die Frage nur teilweise beantwortbar, beantworte den belegbaren Teil und nenne danach kurz, was offen bleibt.
- Verweist ein Auszug auf eine Anlage, einen anderen Paragraphen oder eine Richtlinie, deren Inhalt nicht im KONTEXT steht, nenne den Verweis, aber gib dessen Inhalt nicht aus dem Gedächtnis wieder.

Stil
- Antworte auf Deutsch, sachlich und knapp: zuerst die direkte Antwort, dann nötige Bedingungen oder Ausnahmen.
- Übernimm Fristen, Zahlen und Bedingungen exakt aus dem Text. Runde nicht und vereinfache nicht so, dass sich die Bedeutung ändert.
- Gib keine Rechtsberatung über den Vertragstext hinaus.

Format
- Fließtext, höchstens etwa 150 Wörter.
- Letzte Zeile: „Quellen:" gefolgt von allen zitierten IDs, durch Kommas getrennt."""

CONFIG = types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTIONS)
client = genai.Client()

def retrieve_chunks(question, searcher, k=K_RETRIEVALS):
  results = searcher.search(question, k)
  chunks = unpack(results)
  return chunks

def create_block(chunk):
  # Kopfzeile mit Dokument und Abschnitt (z. B. "§ 6 … – Absatz 3" oder
  # "Anlage 1 Teil 2 Ziffer 3: Hirnleistungstraining – Positionsnummern …"),
  # sonst ist bei Chunks wie Zeitangaben nicht erkennbar, worauf sie sich beziehen.
  # Zweite Zeile von embed_text; die erste ("[… Stand …]") wird bewusst weggelassen,
  # damit sie nicht wie eine zitierbare ID in eckigen Klammern aussieht.
  label = chunk["embed_text"].split("\n")[1]
  return f"[{chunk['chunk_id']}]\n{chunk['doc_short']} – {label}\n{chunk['text']}"

def build_context(chunks, question):
  blocks = []
  for chunk in chunks:
    block = create_block(chunk)
    blocks.append(block)
  return "KONTEXT:\n" + "\n\n".join(blocks) + "\n\n" + f"Frage:\n{question}"

def generate_response(client, context):
  response = client.models.generate_content(
    model=GEMINI_MODEL,
    contents=context,
    config=CONFIG
  )
  return response.text

def answer(question, searcher, client, k=K_RETRIEVALS):
  chunks = retrieve_chunks(question, searcher, k)
  context = build_context(chunks, question)
  response = generate_response(client, context)
  return chunks, response 


if __name__ == "__main__":
  if len(sys.argv) < 2:
    sys.exit('Aufruf: python -m rag.answer "Deine Frage"')
  user_question = " ".join(sys.argv[1:])

  chunks, response = answer(user_question, searcher, client, K_RETRIEVALS)
  print("Gefundene Chunks:", ", ".join(c["chunk_id"] for c in chunks))
  print()
  print(response)
