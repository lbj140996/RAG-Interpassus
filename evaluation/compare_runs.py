"""Vergleicht zwei Antwort-Dateien (vorher/nachher) mit den Prüfungen aus evaluation.eval.

Aufruf (aus dem Projektordner):
  python -m evaluation.compare_runs evaluation/runs/<vorher>.jsonl [nachher.jsonl]
Ohne zweite Datei wird mit evaluation/test_answers.jsonl verglichen.
Bewertet wird gegen die aktuellen Testfragen (evaluation/test_questions.jsonl).
"""
import sys
from collections import defaultdict
from pathlib import Path

from evaluation.eval import DOCS, UNANSWERABLE, evaluate_one, load_jsonl, merge
from rag.config import ANSWERS_PATH, QUESTIONS_PATH

before_path = Path(sys.argv[1])
after_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ANSWERS_PATH

questions = load_jsonl(QUESTIONS_PATH)


def results(path):
    return {a["nr"]: (a, evaluate_one(a)) for a in merge(questions, path)}


before, after = results(before_path), results(after_path)

# Kennzahl pro Frage: beantwortbar -> erwartete Quelle zitiert, unbeantwortbar -> korrekt abgelehnt
def ok(r):
    return r["refusal_ok"] if r["type"] == UNANSWERABLE else r["cited_any_expected"]


METRICS = [
    ("Retrieval: mind. eine erwartete ID", "retrieval_hit", False),
    ("Retrieval: alle erwarteten IDs", "retrieval_all", False),
    ("Zitiert: mind. eine erwartete ID", "cited_any_expected", False),
    ("Zitiert: alle erwarteten IDs", "cited_all_expected", False),
    ("Fälschlich abgelehnt", None, False),
    ("Unbeantwortbare korrekt abgelehnt", "refusal_ok", True),
]


def agg(res, doc, key, unans):
    rs = [r for n, (a, r) in res.items() if a["doc"] == doc and not r["error"]
          and (r["type"] == UNANSWERABLE) == unans]
    if key is None:
        return sum(not r["refusal_ok"] for r in rs), len(rs)
    return sum(bool(r[key]) for r in rs), len(rs)


def fmt(h, t):
    return f"{h}/{t} ({h / t:.0%})" if t else "-"


print("=" * 88)
print(f"{'':<36}{'vorher':>17}{'nachher':>17}   Differenz")
for doc in DOCS:
    if not any(a["doc"] == doc for a, _ in after.values()):
        continue
    print(f"\n{DOCS[doc]}")
    for label, key, unans in METRICS:
        hb, tb = agg(before, doc, key, unans)
        ha, ta = agg(after, doc, key, unans)
        if not tb and not ta:
            continue
        diff = ""
        if tb and ta:
            d = ha / ta - hb / tb
            diff = f"{d:+.0%}" if abs(d) > 1e-9 else "±0"
        print(f"  {label:<34}{fmt(hb, tb):>17}{fmt(ha, ta):>17}   {diff}")

print("\n" + "=" * 88)
print("Veränderungen je Frage (Kriterium: erwartete Quelle zitiert bzw. korrekt abgelehnt)")
changes = defaultdict(list)
for nr, (a, r) in sorted(after.items()):
    if nr not in before or r["error"] or before[nr][1]["error"]:
        continue
    b = before[nr][1]
    if ok(b) and not ok(r):
        changes["schlechter"].append((a, b, r))
    elif not ok(b) and ok(r):
        changes["besser"].append((a, b, r))
    elif b["retrieval_hit"] if "retrieval_hit" in b else False:
        if "retrieval_hit" in r and not r["retrieval_hit"]:
            changes["retrieval verloren, Antwort trotzdem ok"].append((a, b, r))
for kind in ("schlechter", "besser", "retrieval verloren, Antwort trotzdem ok"):
    print(f"\n{kind}: {len(changes[kind])}")
    for a, b, r in changes[kind]:
        print(f"  Frage {a['nr']} [{a['doc']}/{a['type']}]: {a['question']}")
        print(f"     erwartet {a['expected_ids']}")
        print(f"     vorher zitiert {sorted(b['cited'])} | Flags: {', '.join(b['flags']) or '-'}")
        print(f"     nachher zitiert {sorted(r['cited'])} | Flags: {', '.join(r['flags']) or '-'}")

only_after = [n for n in after if n not in before]
print(f"\nNur im neuen Lauf (keine Vergleichsbasis): Fragen {only_after}")
errors = [n for n, (a, r) in after.items() if r["error"]]
print(f"API-Fehler im neuen Lauf: {errors or 'keine'}")
