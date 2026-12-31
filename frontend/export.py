import argparse
import json

from .store import LOG_DIR, fetch_all

OUT_PATH = LOG_DIR / "feedback_export.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rated", action="store_true", help="nur bewertete Antworten")
    parser.add_argument("--negative", action="store_true", help="nur negativ bewertete Antworten")
    args = parser.parse_args()

    rows = [r for r in fetch_all() if r["error"] is None]
    if args.rated:
        rows = [r for r in rows if r["rating"] is not None]
    if args.negative:
        rows = [r for r in rows if r["rating"] == 0]

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "id": r["id"],
                "created_at": r["created_at"],
                "question": r["question"],
                "chunk_ids": json.loads(r["chunk_ids"] or "[]"),
                "response": r["response"],
                "rating": r["rating"],
                "comment": r["comment"],
                "model": r["model"],
                "k": r["k"],
            }, ensure_ascii=False) + "\n")
    print(f"{len(rows)} Einträge geschrieben nach {OUT_PATH}")


if __name__ == "__main__":
    main()
