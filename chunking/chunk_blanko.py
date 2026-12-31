"""Chunker für den Vertrag nach § 125a SGB V (Blankoverordnung Ergotherapie)
mit Anlage 1 (Indikationen, Ampelsystem) und Anlage 3 (Verordnungsangaben).

Aufgenommen:
  Vertrag    Begriffsbestimmungen; §§ 1-4, 6, 7, 9-11
  Anlage 1   B. Indikationen (inkl. Tabelle der Diagnosegruppen SB1, PS3, PS4),
             C. Indikationsspezifische Regelungen, 1. Ampelsystem inkl. 1.5 Umsetzung
  Anlage 3   Ziffer 1 (Formerfordernis, Zuordnung zur Blankoverordnung),
             Verordnungsfelder g1, j, o, q
Nicht aufgenommen: Deckblätter, Inhaltsverzeichnisse, Präambeln, § 5 (Bericht an
das BMG), § 8 (nur Verweis auf Anlage 1), §§ 12-13 (Inkrafttreten, Schluss-
bestimmungen), Anlage 1 Abschnitt D (Laufzeit), Anlage 3 Abbildungen des
Verordnungsmusters und die Legende zur Art der Angabe (identisch mit Anlage 3
des Rahmenvertrags). Anlage 2 (Vergütung) liegt bewusst nicht vor.

Der Text wird direkt mit PyMuPDF gelesen (Zeilen mit Schriftgröße und Position),
nicht mit pymupdf4llm: Dessen Markdown verliert in diesen PDFs Leerzeichen in
Tabellen und zerreißt die über zwei Seiten laufende Indikationstabelle.
Überschriften im Vertrag und in Anlage 1 sind größer gesetzt als der Fließtext,
Kopf- und Fußzeilen kleiner.

Paragraphen mit weniger als MIN_SPLIT_WORDS Wörtern bleiben ein Chunk, längere
werden je Absatz geteilt.

Ausgabe: data/chunks_blanko.jsonl, data/paragraphs_blanko.json
Aufruf: python -m chunking.chunk_blanko [Ausgabeordner]
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

from rag.config import ASSETS_DIR, DATA_DIR

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR
CHUNKS_OUT = OUT_DIR / "chunks_blanko.jsonl"
PARAGRAPHS_OUT = OUT_DIR / "paragraphs_blanko.json"

VERTRAG_PDF = ASSETS_DIR / "20240215_Vertrag_nach_125a_SGB_V_Ergotherapie.pdf"
ANL1_PDF = ASSETS_DIR / "20240215_Anlage_1_indikationssp_Anlage_125a_Ergotherapie.pdf"
ANL3_PDF = ASSETS_DIR / "20240215_Anlage_3_nach_125a_Ergotherapie.pdf"

STAND = "01.04.2024"
DOC_SHORT = "Blanko-Vertrag Ergotherapie (§ 125a SGB V)"
BASE_META = {
    "doc_version": "i.d.F. vom 01.04.2024",
    "valid_from": "2024-04-01",
    "doc_note": "Der Vertrag (inklusive der Anlagen 1-3) ist gemäß Schiedsspruch 2 HE 27-23 "
                "vom 14.12.2023 festgesetzt.",
}
VERTRAG_META = {
    **BASE_META,
    "source": VERTRAG_PDF.name,
    "doc_title": "Vertrag nach § 125a SGB V über die Heilmittelversorgung mit erweiterter "
                 "Versorgungsverantwortung in der Ergotherapie und deren Vergütung",
    "doc_short": DOC_SHORT,
    "anlage": None,
}
ANL1_META = {
    **BASE_META,
    "source": ANL1_PDF.name,
    "doc_title": "Anlage 1 – Indikationsspezifische Anlage für die Diagnosegruppen PS3, PS4 "
                 "und SB1 zum Vertrag nach § 125a SGB V (Ergotherapie)",
    "doc_short": f"{DOC_SHORT}, Anlage 1 Indikationen und Ampelsystem",
    "anlage": "1",
}
ANL3_META = {
    **BASE_META,
    "source": ANL3_PDF.name,
    "doc_title": "Anlage 3 – Notwendige Angaben auf der Heilmittelverordnung mit erweiterter "
                 "Versorgungsverantwortung und einheitliche Regelungen zur Abrechnung "
                 "zum Vertrag nach § 125a SGB V (Ergotherapie)",
    "doc_short": f"{DOC_SHORT}, Anlage 3 Verordnungsangaben",
    "anlage": "3",
}

INCLUDED_PARAGRAPHS = {"1", "2", "3", "4", "6", "7", "9", "10", "11"}
MIN_SPLIT_WORDS = 250

# Inhaltliche Kurztitel je Absatz (eigene Zusammenfassung, kein Vertragstext).
# Sie stehen nur in der Überschriftszeile des Chunks (embed_text, Kontextkopf):
# Die Paragraphentitel allein ("§ 2 Besonderheiten … – Absatz 6") sagen nichts
# über den Inhalt, und Fragen mit "Blankoverordnung" landen sonst bei den
# Chunks, die dieses Wort am häufigsten enthalten (Anlage 3 Ziffer 1).
ABSATZ_TITLES = {
    ("1", "1"): "Geltungsbereich: nur Verordnungen nach § 13a HeilM-RL (Blankoverordnung)",
    ("1", "2"): "Therapeutin entscheidet über Heilmittel, Frequenz, Dauer der Termine und Gesamtdauer",
    ("1", "3"): "HeilM-RL und Rahmenvertrag gelten, soweit nichts Abweichendes geregelt ist",
    ("1", "4"): "Anlagen 1-3 des Vertrages",
    ("1", "5"): "Keine Blankoverordnung im Entlassmanagement; nicht für Leistungserbringende nach § 124 Abs. 5",
    ("2", "1"): "Nur vereinbarte Indikationen; Auswahl der Heilmittel nach Heilmittelkatalog",
    ("2", "2"): "Gültigkeit 16 Wochen ab Verordnungsdatum",
    ("2", "3"): "Aufeinanderfolgende Verordnungen zu derselben Diagnose",
    ("2", "4"): "Parallele Verordnungen zu derselben oder unterschiedlichen Diagnosen",
    ("2", "5"): "Therapie bis zum Ende der Gültigkeit, sofern das Therapieziel nicht vorher erreicht ist",
    ("2", "6"): "Unterbrechung über 14 Kalendertage macht die Verordnung nicht ungültig",
    ("2", "7"): "Nicht anwendbare Regelungen des Rahmenvertrags (§ 6 Abs. 4 und 6, § 7 Abs. 5)",
    ("2", "8"): "Therapieende bei erreichtem Ziel; Information an Verordner bei Abbruch",
    ("2", "9"): "Hausbesuch nur, wenn verordnet",
    ("2", "10"): "Eintragung von Leistung, Datum und Therapiezeit auf der Rückseite der Verordnung",
    ("2", "11"): "Telemedizinische Leistungen",
}
FIELD_TITLES = {
    "g1": "Text „BLANKOVERORDNUNG“ statt Heilmittel",
    "j": "nur vereinbarte Diagnosegruppen",
    "o": "Eintragungen auf der Rückseite: Leistung, Datum, Therapiezeit in Minuten, „TM“ bei Telemedizin",
    "q": "Angabe des Behandlungsabbruchs",
}

MIN_BODY_SIZE = 8.5      # kleiner: Kopf-/Fußzeile, Fußnote
HEADING_SIZE = 10.5      # größer: Überschrift (Vertrag, Anlage 1)
PARA_GAP = 8             # vertikaler Abstand (pt), ab dem ein neuer Absatz beginnt
BULLET_GLYPHS = {"o", ""}
FIELD_LABELS = ("Art der Angabe", "Erläuterung", "Korrekturmöglichkeit", "Korrekturzeitpunkt")
CONJ_RE = re.compile(r"(und|oder|bzw|sowie)\b")

chunks: list[dict] = []
paragraphs: dict[str, dict] = {}


# ===========================================================================
# 1. Zeilen lesen und zu logischen Zeilen (Absätze, Aufzählungspunkte) fügen
# ===========================================================================
def join(prev, line):
    """Zeilen verbinden. Ein Bindestrich am Zeilenende ist in diesen PDFs kein
    Trennstrich, sondern Teil eines Kompositums ("motorisch-funktionellen")."""
    if prev.endswith("-") and prev[-2:-1].isalpha() and not CONJ_RE.match(line):
        return prev + line
    return prev + " " + line


def read_lines(doc, page_no, tables=()):
    """Zeilen einer Seite ohne Kopf-/Fußzeile; Tabellen als Platzhalterzeile.
    Teile einer optischen Zeile (Aufzählungszeichen, Spalten) werden zusammengefügt."""
    raw = []
    for block in doc[page_no - 1].get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            size = max(s["size"] for s in spans)
            x0, y0, x1, y1 = line["bbox"]
            if size < MIN_BODY_SIZE:
                continue
            if any(t["bbox"][1] - 2 <= y0 and y1 <= t["bbox"][3] + 2 for t in tables):
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            raw.append({"page": page_no, "x0": x0, "y0": y0, "y1": y1, "size": size, "text": text})
    for t in tables:
        raw.append({"page": page_no, "x0": 0, "y0": t["bbox"][1], "y1": t["bbox"][3],
                    "size": 0, "text": f"<<TABLE {t['id']}>>"})

    raw.sort(key=lambda l: (l["y0"], l["x0"]))
    rows: list[list[dict]] = []
    for l in raw:
        if rows and abs(l["y0"] - rows[-1][0]["y0"]) < 3:
            rows[-1].append(l)
        else:
            rows.append([l])
    lines = []
    for row in rows:
        row.sort(key=lambda l: l["x0"])
        first = row[0]["text"]
        bullet = first in BULLET_GLYPHS and len(row) > 1
        parts = [l["text"] for l in (row[1:] if bullet else row)]
        text = " ".join(parts)
        lines.append({
            "page": page_no,
            "y0": min(l["y0"] for l in row),
            "y1": max(l["y1"] for l in row),
            "size": max(l["size"] for l in row),
            "text": ("- " if bullet else "") + text,
            # Unterpunkt mit Bindestrich im Text (Hauptpunkte haben ein Aufzählungszeichen)
            "sub": not bullet and text.startswith("- "),
        })
    return lines


STRUCT_RE = re.compile(
    r"^(\(\d+[a-z]?\)|[a-z]\d?\)\s|[a-z]\.\s|- |<<TABLE|\d+\.\d*\s+[A-ZÄÖÜ]|"
    + "|".join(FIELD_LABELS) + r")")


def normalize(text):
    text = re.sub(r"^\((\d+[a-z]?)\)(?=\S)", r"(\1) ", text)       # "(1)Dieser"
    text = re.sub(r"^([a-z]\d?)\)(?=\S)", r"\1) ", text)           # "a)Indikations"
    text = re.sub(r"^([A-D])\.(?=[A-ZÄÖÜ])", r"\1. ", text)        # "A.Präambel"
    return re.sub(r"\s+", " ", text).strip()


def reflow(lines, headings_by_size):
    """Physische Zeilen -> logische Zeilen [{text, pages, heading}]."""
    out: list[dict] = []
    prev = None
    for l in lines:
        text = normalize(l["text"])
        heading = headings_by_size and l["size"] >= HEADING_SIZE
        if prev is None:
            new = True
        elif heading != out[-1]["heading"]:
            new = True
        elif heading:
            new = l["page"] != prev["page"] or l["y0"] - prev["y1"] > PARA_GAP
        elif STRUCT_RE.match(text) or prev["text"].startswith("<<TABLE"):
            new = True
        elif l["page"] == prev["page"]:
            new = l["y0"] - prev["y1"] > PARA_GAP
        else:  # Seitenwechsel: Satz läuft weiter, wenn er nicht abgeschlossen ist
            new = bool(re.search(r"[.:]$", out[-1]["text"]))
        if new:
            out.append({"text": text, "pages": {l["page"]}, "heading": heading, "sub": l["sub"]})
        else:
            out[-1]["text"] = join(out[-1]["text"], text)
            out[-1]["pages"].add(l["page"])
        prev = l
    return out


def stream(doc, pages, tables_by_page=None, headings_by_size=True):
    lines = []
    for no in pages:
        lines += read_lines(doc, no, (tables_by_page or {}).get(no, ()))
    return reflow(lines, headings_by_size)


def find_tables(doc, page_no, prefix):
    tabs = doc[page_no - 1].find_tables().tables
    return [{"id": f"{prefix}{page_no}_{i}", "bbox": t.bbox, "rows": t.extract()}
            for i, t in enumerate(tabs)]


def cell_lines(cell):
    """Tabellenzelle -> Zeilen; Aufzählungspunkte und "Überschrift:" auf eigene Zeilen."""
    out: list[str] = []
    for line in (l.strip() for l in (cell or "").split("\n")):
        if not line:
            continue
        line = re.sub(r"^-\s*", "- ", line)
        if (not out or line.startswith("- ") or out[-1].endswith(":")
                or (line.endswith(":") and out[-1].startswith("- "))):
            out.append(line)
        else:
            out[-1] = join(out[-1], line)
    return out


def text_of(items):
    return "\n".join(("  " if i.get("sub") else "") + i["text"] for i in items).strip()


def pages_of(items):
    return sorted(set().union(*(i["pages"] for i in items)))


def prefix(meta, label):
    return f"[{meta['doc_short']}, Stand {STAND}]\n{label}\n\n"


def add_chunk(meta, cid, pid, section, paragraph, title, absatz, label, text, pgs):
    chunks.append({
        "chunk_id": cid,
        **meta,
        "section": section,
        "paragraph": paragraph,
        "paragraph_title": title,
        "absatz": absatz,
        "pages": pgs,
        "paragraph_id": pid,
        "text": text,
        "embed_text": prefix(meta, label) + text,
    })


def split_absaetze(items):
    """Logische Zeilen eines Abschnitts -> [(Absatz oder None, [Zeilen])]."""
    units: list[list] = []
    for it in items:
        m = re.match(r"\((\d+[a-z]?)\) ", it["text"])
        if m or not units:
            units.append([m.group(1) if m else None, [it]])
        else:
            units[-1][1].append(it)
    return units


def add_paragraph(meta, pid, section, par, title, label, items, num=None):
    """Paragraph als ein Chunk oder je Absatz, abhängig von der Länge."""
    full = text_of(items)
    units = split_absaetze(items)
    if len(full.split()) < MIN_SPLIT_WORDS or len(units) < 2:
        add_chunk(meta, pid, pid, section, par, title, None, label, full, pages_of(items))
    else:
        for absatz, its in units:
            suffix = f"_a{absatz}" if absatz else "_intro"
            sub = f" – Absatz {absatz}" if absatz else ""
            if (num, absatz) in ABSATZ_TITLES:
                sub += f": {ABSATZ_TITLES[(num, absatz)]}"
            add_chunk(meta, pid + suffix, pid, section, par, title, absatz or "Einleitung",
                      label + sub, text_of(its), pages_of(its))
    paragraphs[pid] = {"label": label, "text": full, "pages": pages_of(items)}


# ===========================================================================
# 2. Vertrag nach § 125a SGB V
# ===========================================================================
vdoc = pymupdf.open(VERTRAG_PDF)

# Begriffsbestimmungen (Tabelle S. 3) + Schlusssatz unter der Tabelle
def_page = next(no for no, p in enumerate(vdoc, start=1)
                if re.search(r"^Begriffsbestimmungen\s*$", p.get_text(), re.M) and no > 2)
def_tables = find_tables(vdoc, def_page, "def")
if len(def_tables) != 1:
    raise RuntimeError(f"Begriffsbestimmungen: {len(def_tables)} Tabellen, erwartet 1")
def_lines = [f"{' '.join(cell_lines(term))}: {' '.join(cell_lines(definition))}"
             for term, definition in def_tables[0]["rows"]]
def_lines = [re.sub(r"(\w)/- (\w)", r"\1/-\2", l) for l in def_lines]   # "Behandlungseinheit/-termin"
rest = [i["text"] for i in stream(vdoc, [def_page], {def_page: def_tables})
        if not i["heading"] and not i["text"].startswith("<<TABLE")]
def_text = "\n".join(def_lines + rest)
add_chunk(VERTRAG_META, "blk_def", "blk_def", "Begriffsbestimmungen", "Begriffsbestimmungen",
          "Begriffsbestimmungen", None, "Begriffsbestimmungen", def_text, [def_page])
paragraphs["blk_def"] = {"label": "Begriffsbestimmungen", "text": def_text, "pages": [def_page]}

# §§: ab der Seite mit "§ 1" bis zum Ende
p1_page = next(no for no, p in enumerate(vdoc, start=1)
               if re.search(r"^§ 1 Gegenstand", p.get_text(), re.M) and no > 2)
v_items = stream(vdoc, range(p1_page, len(vdoc) + 1))
heads = [i for i, it in enumerate(v_items) if it["heading"]]
found = set()
for n, h in enumerate(heads):
    m = re.match(r"§ (\d+) (.+)", v_items[h]["text"])
    if not m:
        raise RuntimeError(f"Unerwartete Überschrift: {v_items[h]['text']!r}")
    num, title = m.group(1), m.group(2).strip()
    found.add(num)
    if num not in INCLUDED_PARAGRAPHS:
        continue
    body = v_items[h + 1: heads[n + 1] if n + 1 < len(heads) else len(v_items)]
    add_paragraph(VERTRAG_META, f"blk_p{num}", "Vertragstext", f"§ {num}", title,
                  f"§ {num} {title}", body, num)
if not INCLUDED_PARAGRAPHS <= found:
    raise RuntimeError(f"Paragraphen fehlen: {sorted(INCLUDED_PARAGRAPHS - found)}")
missing_titles = {k for k in ABSATZ_TITLES if f"blk_p{k[0]}_a{k[1]}" not in {c["chunk_id"] for c in chunks}}
if missing_titles:
    raise RuntimeError(f"Absatztitel ohne passenden Chunk: {sorted(missing_titles)}")


# ===========================================================================
# 3. Anlage 1 – Indikationen und Ampelsystem
# ===========================================================================
a1doc = pymupdf.open(ANL1_PDF)


def page_with(doc, pattern):
    hits = [no for no, p in enumerate(doc, start=1) if re.search(pattern, p.get_text(), re.M)]
    if not hits:
        raise RuntimeError(f"Seite nicht gefunden: {pattern}")
    return hits[-1]          # erste Fundstelle ist ggf. das Inhaltsverzeichnis


a1_first = page_with(a1doc, r"^B\.\s*Indikationen")
a1_last = page_with(a1doc, r"^D\.\s*Inkrafttreten") - 1
a1_tables = {no: find_tables(a1doc, no, "a1_") for no in range(a1_first, a1_last + 1)}
TABLES = {t["id"]: t for ts in a1_tables.values() for t in ts}
a1_items = stream(a1doc, range(a1_first, a1_last + 1), a1_tables)


# Titel der Diagnosegruppen (wie im Heilmittelkatalog). Sie trennen in der ersten
# Tabellenspalte den Titel von den Untergruppen (bei PS3).
DG_TITLES = {
    "SB1": "Erkrankungen der Wirbelsäule, Gelenke und Extremitäten (mit motorisch-funktionellen Schädigungen)",
    "PS3": "Wahnhafte und affektive Störungen/ Abhängigkeitserkrankungen",
    "PS4": "Dementielle Syndrome",
}


def norm(s):
    return re.sub(r"[^a-z0-9äöüß]", "", s.lower())


def split_dg_cell(cell):
    """'PS3\\nWahnhafte …\\nSchizophrenie, …' -> (Code, Titel, [Untergruppen])."""
    lines = [l.strip() for l in cell.split("\n") if l.strip()]
    code, rest = lines[0], lines[1:]
    if code not in DG_TITLES:
        raise RuntimeError(f"Indikationstabelle: unerwartete Diagnosegruppe {code!r}")
    acc, i = "", 0
    while i < len(rest) and norm(acc) != norm(DG_TITLES[code]):
        acc += rest[i]
        i += 1
    if norm(acc) != norm(DG_TITLES[code]):
        raise RuntimeError(f"{code}: Titel passt nicht zur Tabelle: {acc!r}")
    groups: list[str] = []
    for line in rest[i:]:
        if groups and (line[0].islower() or re.search(r"(\bund|\bdurch|,|-)$", groups[-1])):
            groups[-1] = join(groups[-1], line)
        else:
            groups.append(line)
    return code, DG_TITLES[code], groups


def render_indications(tables):
    """Indikationstabelle (läuft über zwei Seiten) -> Text je Diagnosegruppe."""
    rows: list[list[str]] = []
    for t in tables:
        for r in t["rows"]:
            r = [c or "" for c in r]
            if r[0].startswith("Diagnosegruppe"):
                continue                       # Kopfzeile
            if not r[0].strip() and rows:       # Fortsetzung auf der Folgeseite
                rows[-1] = [a + "\n" + b for a, b in zip(rows[-1], r)]
            else:
                rows.append(r)
    out, codes = [], []
    for dg_cell, erkr, heilmittel in rows:
        code, title, groups = split_dg_cell(dg_cell)
        codes.append(code)
        out.append(f"Diagnosegruppe {code}: {title}")
        if groups:
            out.append("Umfasst: " + "; ".join(groups))
        out += [*cell_lines(erkr), *cell_lines(heilmittel), ""]
    return "\n".join(out).strip(), codes


def render_ampel(t):
    rows = [[(c or "").strip() for c in r] for r in t["rows"]]
    head = [c for c in rows[0] if c]
    dg, phases = head[0], head[1:]
    anzahl = next(r for r in rows if r[0].startswith("Anzahl"))
    values = [c for c in anzahl[1:] if c]
    label = " ".join(cell_lines(anzahl[0]))
    start = next(i for i, r in enumerate(rows) if r[0] == "Maßnahmen")
    end = rows.index(anzahl)
    massnahme = " ".join(c for r in rows[start:end] for c in r[1:] if c)
    if len(phases) != 3 or len(values) != 3:
        raise RuntimeError(f"Ampeltabelle {dg}: unerwartete Struktur")
    lines = [f"Ampel {dg} – {label}:"]
    lines += [f"- {p}: {v}" for p, v in zip(phases, values)]
    lines.append(f"Maßnahme in {phases[2]}: {massnahme}")
    return "\n".join(lines)


def resolve(items, render):
    out = []
    for it in items:
        m = re.match(r"<<TABLE (\S+)>>", it["text"])
        out.append({**it, "text": render(TABLES[m.group(1)])} if m else it)
    return out


# Abschnitte nach Überschriften
a1_sections: list[list] = []   # [Titel, [Zeilen]]
for it in a1_items:
    if it["heading"]:
        a1_sections.append([it["text"], []])
    elif a1_sections:
        a1_sections[-1][1].append(it)
sec = {re.match(r"([A-D]|\d+(\.\d+)?)\.?", t).group(1): (t, its) for t, its in a1_sections}
for key in ("B", "C", "1", "1.5"):
    if key not in sec:
        raise RuntimeError(f"Anlage 1: Abschnitt {key} nicht gefunden")

# B. Indikationen: Fließtext + Tabelle der Diagnosegruppen
title_b, items_b = sec["B"]
ind_tables = [TABLES[re.match(r"<<TABLE (\S+)>>", i["text"]).group(1)]
              for i in items_b if i["text"].startswith("<<TABLE")]
ind_text, ind_codes = render_indications(ind_tables)
if sorted(ind_codes) != ["PS3", "PS4", "SB1"]:
    raise RuntimeError(f"Anlage 1: Diagnosegruppen {ind_codes}")
prose_b = [i["text"] for i in items_b if not i["text"].startswith("<<TABLE")]
text_b = "\n".join(prose_b + ["Indikationen (Diagnosegruppen) für die Blankoverordnung:", ind_text])
label_b = "Anlage 1 B. Indikationen – Diagnosegruppen für die Blankoverordnung (SB1, PS3, PS4)"
pid = "blk_anl1_indikationen"
add_chunk(ANL1_META, pid, pid, "Anlage 1 – B. Indikationen", "Anlage 1 B", "Indikationen",
          None, label_b, text_b, pages_of(items_b))
paragraphs[pid] = {"label": label_b, "text": text_b, "pages": pages_of(items_b)}

# C. Indikationsspezifische Regelungen
title_c, items_c = sec["C"]
label_c = ("Anlage 1 C. Indikationsspezifische Regelungen: Zeitintervalle à 15 Minuten, Therapiezeit "
           "30-180 Minuten je Termin, Vor- und Nachbereitung, Termine im häuslichen und sozialen Umfeld, "
           "mehrere verschiedene Heilmittel an einem Termin")
pid = "blk_anl1_regelungen"
add_chunk(ANL1_META, pid, pid, "Anlage 1 – C. Indikationsspezifische Regelungen", "Anlage 1 C",
          "Indikationsspezifische Regelungen für die Diagnosegruppen PS3, PS4 und SB1", None,
          label_c, text_of(items_c), pages_of(items_c))
paragraphs[pid] = {"label": label_c, "text": text_of(items_c), "pages": pages_of(items_c)}

# 1. Ampelsystem: Phasen (1.-1.3) und Grenzwerte (1.4 + Ausnahmen + 1.5 Umsetzung)
title_1, items_1 = sec["1"]
split_at = next(i for i, it in enumerate(items_1) if it["text"].startswith("1.4"))
phasen = [{**i, "text": re.sub(r"^(1\.\d Phase \w+) ", r"\1: ", i["text"])}
          for i in items_1[:split_at]]
grenz = (resolve(items_1[split_at:], render_ampel)
         + [{"text": sec["1.5"][0], "pages": set()}] + sec["1.5"][1])
ampel_parts = [
    ("blk_anl1_ampel_phasen", "Ampelsystem – Phasen grün, gelb, rot", phasen),
    ("blk_anl1_ampel_grenzwerte",
     "Ampelsystem – Zeitintervalle je Diagnosegruppe, Abschlag, Ausnahmen, Umsetzung", grenz),
]
for pid, title, its in ampel_parts:
    label = f"Anlage 1 C. 1. {title}"
    pgs = pages_of([i for i in its if i["pages"]])
    add_chunk(ANL1_META, pid, "blk_anl1_ampel", "Anlage 1 – C. 1. Ampelsystem", "Anlage 1 C 1",
              title, None, label, text_of(its), pgs)
paragraphs["blk_anl1_ampel"] = {
    "label": "Anlage 1 C. 1. Ampelsystem",
    "text": "\n".join(c["text"] for c in chunks if c["paragraph_id"] == "blk_anl1_ampel"),
    "pages": sorted({p for c in chunks if c["paragraph_id"] == "blk_anl1_ampel" for p in c["pages"]}),
}


# ===========================================================================
# 4. Anlage 3 – Angaben auf der Blankoverordnung
#    Seiten mit den Abbildungen des Verordnungsmusters werden übersprungen.
# ===========================================================================
a3doc = pymupdf.open(ANL3_PDF)
a3_pages = [no for no, p in enumerate(a3doc, start=1)
            if no > 1 and "Abbildung" not in p.get_text()]
a3_items = stream(a3doc, a3_pages, headings_by_size=False)

z1 = next(i for i, it in enumerate(a3_items) if re.match(r"1\.\s*Formerfordernis", it["text"]))
legend = next(i for i, it in enumerate(a3_items) if it["text"].startswith("Erläuterung zur Art der Angabe"))
FIELD_RE = re.compile(r"^(g1|j|o|q)\)\s+(.+)")
fields = [i for i, it in enumerate(a3_items) if FIELD_RE.match(it["text"])]
if [FIELD_RE.match(a3_items[i]["text"]).group(1) for i in fields] != ["g1", "j", "o", "q"]:
    raise RuntimeError("Anlage 3: Verordnungsfelder g1, j, o, q nicht gefunden")

intro = a3_items[:z1]
z1_title = re.sub(r"^1\.\s*", "", a3_items[z1]["text"])
z1_units = split_absaetze(a3_items[z1 + 1: legend])
groups = [("1a-1c", intro + [u for a, its in z1_units if a in ("1a", "1b", "1c") for u in its])]
groups += [(a, its) for a, its in z1_units if a not in ("1a", "1b", "1c")]
if [g for g, _ in groups] != ["1a-1c", "2", "3", "4", "5"]:
    raise RuntimeError(f"Anlage 3 Ziffer 1: Absätze {[g for g, _ in groups]}")
TITLES_Z1 = {
    "1a-1c": "Angaben auf der Blankoverordnung und Voraussetzungen für den Behandlungsbeginn",
    "2": "Zuordnung einer Verordnung zur Blankoverordnung",
    "3": "Normale Verordnung trotz blankofähiger Diagnosegruppe",
    "4": "Fehlender Text „BLANKOVERORDNUNG“ – Rücksprache vor Behandlungsbeginn",
    "5": "Blankoverordnung für eine nicht vereinbarte Diagnosegruppe",
}
for absatz, its in groups:
    pid = "blk_anl3_z1"
    cid = f"{pid}_a{absatz.replace('-', '_')}"
    label = f"Anlage 3 Ziffer 1: {z1_title} – Absatz {absatz}: {TITLES_Z1[absatz]}"
    add_chunk(ANL3_META, cid, pid, "Anlage 3 – Ziffer 1", "Anlage 3 Ziffer 1", z1_title,
              absatz, label, text_of(its), pages_of(its))
z1_items = intro + a3_items[z1 + 1: legend]
paragraphs["blk_anl3_z1"] = {"label": f"Anlage 3 Ziffer 1: {z1_title}",
                             "text": text_of(z1_items), "pages": pages_of(z1_items)}

for n, f in enumerate(fields):
    key, name = FIELD_RE.match(a3_items[f]["text"]).groups()
    its = a3_items[f + 1: fields[n + 1] if n + 1 < len(fields) else len(a3_items)]
    body = [re.sub(rf"^({'|'.join(FIELD_LABELS)})\s+", r"\1: ", i["text"]) for i in its]
    text = "\n".join([f"Verordnungsfeld {key}) {name}", *body])
    pid = f"blk_anl3_z2_{key}"
    label = f"Anlage 3 Ziffer 2 Verordnungsdaten – Verordnungsfeld {key}) {name}: {FIELD_TITLES[key]}"
    pgs = pages_of([a3_items[f], *its])
    add_chunk(ANL3_META, pid, pid, "Anlage 3 – Ziffer 2 Verordnungsdaten", "Anlage 3 Ziffer 2",
              "Verordnungsdaten", f"{key}) {name}", label, text, pgs)
    paragraphs[pid] = {"label": label, "text": text, "pages": pgs}


# ===========================================================================
# 5. Ausgabe
# ===========================================================================
ids = [c["chunk_id"] for c in chunks]
if len(ids) != len(set(ids)):
    raise RuntimeError("Doppelte chunk_ids")
for c in chunks:
    if "<<TABLE" in c["text"]:
        raise RuntimeError(f"Tabellenplatzhalter nicht ersetzt: {c['chunk_id']}")

OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(CHUNKS_OUT, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(PARAGRAPHS_OUT, "w", encoding="utf-8") as f:
    json.dump(paragraphs, f, ensure_ascii=False, indent=2)

words = [len(c["text"].split()) for c in chunks]
print(f"{len(chunks)} Chunks, {len(paragraphs)} Paragraphen-Einheiten -> {CHUNKS_OUT}")
print(f"Wörter pro Chunk: min {min(words)}, median {sorted(words)[len(words)//2]}, max {max(words)}")
