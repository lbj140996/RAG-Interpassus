"""End-to-end-Evaluation des RAG-Prototyps.

Ablauf:
1. Antworten erzeugen und in ANSWERS_PATH speichern - nur für Fragen, zu denen
   noch keine Antwort gespeichert ist (oder alle mit --regenerate) -> spart API-Aufrufe.
2. Automatische Prüfungen, getrennt nach Dokument (Feld "doc" in den Testfragen:
   "vertrag" = Rahmenvertrag, "anlage1" = Anlage 1 Leistungsbeschreibung,
   "anlage3" = Anlage 3 Verordnungsangaben und Abrechnung; siehe DOCS).
   Typ und erwartete IDs kommen immer aus QUESTIONS_PATH, nicht aus den
   gespeicherten Antworten - geänderte Labels wirken also ohne Neugenerierung.
   - Retrieval: Ist mindestens eine erwartete ID unter den gefundenen Chunks? (Recall@k)
   - Gültige Zitate: Sind alle zitierten IDs unter den gefundenen? Sonst erfunden.
   - Format: Endet die Antwort mit einer Zeile "Quellen: ..."?
   - Ablehnung: Lehnt das Modell unbeantwortbare Fragen ab - und nur diese?
   - Richtige Quelle: Zitiert das Modell die erwarteten IDs?
3. Auffällige Fragen ausgeben -> diese von Hand lesen (Fristen, Zahlen, Bedingungen).

Aufruf:
    python eval.py               # nutzt gespeicherte Antworten, falls vorhanden
    python eval.py --regenerate  # erzeugt alle Antworten neu (API-Aufrufe!)
    python eval.py --doc anlage1 # nur Fragen zu Anlage 1 auswerten
"""

import argparse
import json
import re
import time
from pathlib import Path

ANSWERS_PATH = Path("C:/Users/interpassus/RAG/test_answers.jsonl")
QUESTIONS_PATH = Path("C:/Users/interpassus/RAG/test_questions.jsonl")
SOURCES_PATTERN = re.compile(r"rv_ergo_[a-z0-9_]+")
REFUSAL = "Dazu enthalten die vorliegenden Auszüge des Rahmenvertrags keine Angaben."
UNANSWERABLE = "nicht_beantwortbar"
MAX_RETRIES = 3
DOCS = {
    "vertrag": "Rahmenvertrag",
    "anlage1": "Anlage 1 – Leistungsbeschreibung",
    "anlage3": "Anlage 3 – Verordnungsangaben und Abrechnung",
}
ANLAGE_ID_PATTERN = re.compile(r"rv_ergo_anl(\d+)_")


# ---------------------------------------------------------------------------
# 1. Antworten erzeugen und speichern
# ---------------------------------------------------------------------------

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def answer_with_retry(question, answer_fn, searcher, client, k):
    """Ein fehlgeschlagener API-Aufruf soll nicht den ganzen Lauf abbrechen."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            chunks, response = answer_fn(question, searcher, client, k)
            return chunks, response or "", None
        except Exception as e:  # Rate-Limit, Netzwerk, ...
            if attempt == MAX_RETRIES:
                return [], "", f"{type(e).__name__}: {e}"
            # 429 = Kontingent pro Minute erschöpft -> deutlich länger warten
            time.sleep(30 * attempt if "429" in str(e) else 2 ** attempt)


def doc_of(q):
    """Dokument einer Frage; ohne Feld "doc" aus den erwarteten IDs abgeleitet."""
    if "doc" in q:
        return q["doc"]
    for chunk_id in q.get("expected", []):
        m = ANLAGE_ID_PATTERN.match(chunk_id)
        if m:
            return f"anlage{m.group(1)}"
    return "vertrag"


def generate_answers(questions, path, regenerate=False, doc=None):
    """Erzeugt Antworten für Fragen ohne gespeicherte Antwort (bzw. alle bei regenerate).
    Antworten mit fehlerhaftem API-Aufruf werden ebenfalls neu erzeugt.
    Mit doc wird nur für dieses Dokument erzeugt; die übrigen Antworten bleiben erhalten."""
    stored = {a["question"]: a for a in load_jsonl(path)} if path.exists() else {}
    in_scope = [q for q in questions if doc is None or doc_of(q) == doc]
    todo = [q for q in in_scope
            if regenerate or q["question"] not in stored or stored[q["question"]].get("error")]
    if not todo:
        return

    # Erst hier importieren: answer.py lädt beim Import das Embedding-Modell und
    # den Gemini-Client. Für reine Auswertung gespeicherter Antworten unnötig.
    from answer import answer, searcher, client, K_RETRIEVALS, GEMINI_MODEL

    print(f"Erzeuge {len(todo)} Antwort(en) ...")
    for i, q in enumerate(todo, start=1):
        print(f"[{i}/{len(todo)}] {q['question']}")
        chunks, response, error = answer_with_retry(
            q["question"], answer, searcher, client, K_RETRIEVALS
        )
        stored[q["question"]] = {
            "question": q["question"],
            "chunk_ids": [c["chunk_id"] for c in chunks],
            "response": response,
            "error": error,
            "model": GEMINI_MODEL,
            "k": K_RETRIEVALS,
        }
        write_answers(questions, stored, path)  # bei Abbruch bleibt Bisheriges erhalten


def write_answers(questions, stored, path):
    with open(path, "w", encoding="utf-8") as f:
        seen = set()
        for q in questions:
            if q["question"] in stored and q["question"] not in seen:
                seen.add(q["question"])
                f.write(json.dumps(stored[q["question"]], ensure_ascii=False) + "\n")


def merge(questions, path):
    """Fragen (Labels) mit gespeicherten Antworten (Retrieval + Antworttext) verbinden."""
    stored = {a["question"]: a for a in load_jsonl(path)}
    merged = []
    for nr, q in enumerate(questions, start=1):
        a = stored.get(q["question"])
        if a is None:
            print(f"Keine Antwort gespeichert für Frage {nr}: {q['question']}")
            continue
        merged.append({
            **a,
            "nr": nr,
            "type": q["type"],
            "doc": doc_of(q),
            "expected_ids": q["expected"],
        })
    return merged


# ---------------------------------------------------------------------------
# 2. Automatische Prüfungen (pro Antwort)
# ---------------------------------------------------------------------------

def normalize(text):
    """Anführungszeichen/Leerraum entfernen, damit „…" und "…" gleich zählen."""
    return re.sub(r"[„“”\"'«»]", "", text).strip()


def cited_ids(response):
    return set(SOURCES_PATTERN.findall(response))


def check_citations(a):
    """-> (zitierte IDs, erfundene IDs = zitiert aber nicht gefunden)"""
    cited = cited_ids(a["response"])
    invalid = cited - set(a["chunk_ids"])
    return cited, invalid


def has_sources_line(response):
    lines = [l for l in response.strip().splitlines() if l.strip()]
    return bool(lines) and normalize(lines[-1]).startswith("Quellen:")


def refusal_kind(response):
    """'voll' = nur der Ablehnungssatz, 'teilweise' = Satz plus weiterer Text, None = keine Ablehnung."""
    # Das Modell hängt oft eine leere "Quellen:"-Zeile an (Konflikt im Prompt) -> ignorieren
    lines = [l for l in response.strip().splitlines() if normalize(l) not in ("", "Quellen:")]
    resp = normalize("\n".join(lines))
    refusal = normalize(REFUSAL)
    if resp == refusal or resp == refusal.rstrip("."):
        return "voll"
    if refusal.rstrip(".") in resp:
        return "teilweise"
    return None


def evaluate_one(a):
    expected = set(a["expected_ids"])
    retrieved = set(a["chunk_ids"])
    cited, invalid = check_citations(a)
    refusal = refusal_kind(a["response"])
    unanswerable = a["type"] == UNANSWERABLE

    result = {
        "nr": a["nr"],
        "type": a["type"],
        "doc": a["doc"],
        "error": a["error"],
        "cited": cited,
        "invalid_citations": invalid,
        "refusal": refusal,
        # Ablehnungen haben laut Prompt keine Quellen-Zeile -> nicht als Formatfehler zählen
        "format_ok": refusal == "voll" or has_sources_line(a["response"]),
    }

    if unanswerable:
        result["refusal_ok"] = refusal == "voll"
    else:
        result["refusal_ok"] = refusal is None  # 'teilweise' ist hier ein Warnsignal
        result["retrieval_hit"] = bool(expected & retrieved)
        result["retrieval_all"] = expected <= retrieved
        result["cited_any_expected"] = bool(expected & cited)
        result["cited_all_expected"] = expected <= cited
        # Fehlerquelle eingrenzen: erwarteter Chunk war da, wurde aber nicht zitiert
        result["generation_miss"] = bool(expected & retrieved) and not (expected & cited)

    flags = []
    if result["error"]:
        flags.append("API-Fehler")
    if invalid:
        flags.append(f"erfundene Zitate {sorted(invalid)}")
    if not result["format_ok"]:
        flags.append("keine Quellen-Zeile")
    if not result["refusal_ok"]:
        flags.append("nicht abgelehnt" if unanswerable else f"Ablehnung ({refusal})")
    if not unanswerable:
        if not result["retrieval_hit"]:
            flags.append("Retrieval-Miss")
        elif result["generation_miss"]:
            flags.append("erwartete Quelle gefunden, aber nicht zitiert")
        elif not result["cited_all_expected"]:
            flags.append("nur teilweise erwartete Quellen zitiert")
    result["flags"] = flags
    return result


# ---------------------------------------------------------------------------
# 3. Zusammenfassung und Fragen zum Nachlesen
# ---------------------------------------------------------------------------

def rate(results, key):
    values = [r[key] for r in results if key in r]
    return sum(values), len(values)


def line(label, hits, total):
    pct = f"{hits / total:.0%}" if total else "-"
    print(f"  {label:<45} {hits:>3}/{total:<3} {pct:>5}")


def print_summary(answers, results, title):
    # Antworten mit API-Fehler sagen nichts über Retrieval/Generierung aus -> nur als Fehler zählen
    ok = [r for r in results if not r["error"]]
    answerable = [r for r in ok if r["type"] != UNANSWERABLE]
    unanswerable = [r for r in ok if r["type"] == UNANSWERABLE]

    k = answers[0].get("k", "?")
    print(f"\n===== {title}: {len(results)} Fragen ({answers[0].get('model', '?')}, k={k}) =====")
    print("Retrieval (beantwortbare Fragen)")
    line(f"mind. eine erwartete ID in Top-{k}", *rate(answerable, "retrieval_hit"))
    line(f"alle erwarteten IDs in Top-{k}", *rate(answerable, "retrieval_all"))
    print("Generierung (beantwortbare Fragen)")
    line("mind. eine erwartete ID zitiert", *rate(answerable, "cited_any_expected"))
    line("alle erwarteten IDs zitiert", *rate(answerable, "cited_all_expected"))
    line("fälschlich abgelehnt", sum(not r["refusal_ok"] for r in answerable), len(answerable))
    print("Unbeantwortbare Fragen")
    line("korrekt abgelehnt", *rate(unanswerable, "refusal_ok"))
    print("Alle Fragen (ohne API-Fehler)")
    line("ohne erfundene Zitate", sum(not r["invalid_citations"] for r in ok), len(ok))
    line("Format ok (Quellen-Zeile)", *rate(ok, "format_ok"))
    line("API-Fehler (nicht mitgezählt)", sum(bool(r["error"]) for r in results), len(results))

    print("\nNach Fragetyp (zitiert mind. eine erwartete ID / korrekt abgelehnt):")
    for t in sorted({r["type"] for r in ok}):
        group = [r for r in ok if r["type"] == t]
        key = "refusal_ok" if t == UNANSWERABLE else "cited_any_expected"
        line(t, *rate(group, key))


def print_comparison(groups):
    """Kernkennzahlen der Dokumente nebeneinander."""
    metrics = [
        ("Retrieval: mind. eine erwartete ID", "retrieval_hit", False),
        ("Retrieval: alle erwarteten IDs", "retrieval_all", False),
        ("Zitiert: mind. eine erwartete ID", "cited_any_expected", False),
        ("Unbeantwortbare korrekt abgelehnt", "refusal_ok", True),
    ]
    names = [DOCS.get(d, d).split(" –")[0] for d in groups]
    print("\n===== Vergleich =====")
    print(f"  {'':<38}" + "".join(f"{n:>16}" for n in names))
    for label, key, only_unanswerable in metrics:
        cells = []
        for results in groups.values():
            subset = [r for r in results
                      if not r["error"] and (r["type"] == UNANSWERABLE) == only_unanswerable]
            hits, total = rate(subset, key)
            cells.append(f"{hits}/{total} ({hits / total:.0%})" if total else "-")
        print(f"  {label:<38}" + "".join(f"{c:>16}" for c in cells))


def print_flagged(answers, results, title, show_all=False):
    print(f"\n===== Zum Nachlesen: {title} =====")
    for a, r in zip(answers, results):
        if not r["flags"] and not show_all:
            continue
        print(f"\n--- Frage {a['nr']} [{a['type']}]: {a['question']}")
        print(f"Auffällig: {', '.join(r['flags']) or '-'}")
        print(f"Erwartet: {a['expected_ids']}  |  Gefunden: {a['chunk_ids']}")
        print(f"Zitiert:  {sorted(r['cited'])}")
        print(a["error"] or a["response"].strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true", help="Antworten neu erzeugen (API-Aufrufe)")
    parser.add_argument("--all", action="store_true", help="auch unauffällige Antworten ausgeben")
    parser.add_argument("--doc", choices=list(DOCS), help="nur Fragen zu diesem Dokument auswerten")
    args = parser.parse_args()

    questions = load_jsonl(QUESTIONS_PATH)
    generate_answers(questions, ANSWERS_PATH, regenerate=args.regenerate, doc=args.doc)

    answers = merge(questions, ANSWERS_PATH)
    groups = {}
    for doc in DOCS:
        if args.doc and doc != args.doc:
            continue
        doc_answers = [a for a in answers if a["doc"] == doc]
        if doc_answers:
            groups[doc] = (doc_answers, [evaluate_one(a) for a in doc_answers])

    for doc, (doc_answers, results) in groups.items():
        print_summary(doc_answers, results, DOCS[doc])
    if len(groups) > 1:
        print_comparison({d: res for d, (_, res) in groups.items()})
    for doc, (doc_answers, results) in groups.items():
        print_flagged(doc_answers, results, DOCS[doc], show_all=args.all)
