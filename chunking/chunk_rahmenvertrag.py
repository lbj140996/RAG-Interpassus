"""Zerlegt Rahmenvertrag, Anlage 1 und Anlage 3 in Chunks.

Aufruf (aus dem Projektordner):
    python -m chunking.chunk_rahmenvertrag            # schreibt nach data/
    python -m chunking.chunk_rahmenvertrag <ordner>   # schreibt in anderen Ordner (zum Vergleichen)
Danach Embeddings neu erzeugen: python -m rag.embeddings
"""
import json
import re
import sys
from pathlib import Path

import pymupdf4llm

from rag.config import ASSETS_DIR, DATA_DIR

PDF_PATH = ASSETS_DIR / "20260316_Ergotherapie_125_Absatz_1_SGB_V_Vertrag_final.pdf"
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR

DOC_META = {
    "source": PDF_PATH.name,
    "doc_title": "Rahmenvertrag Ergotherapie nach § 125 Abs. 1 SGB V",
    "doc_short": "Rahmenvertrag Ergotherapie",
    "doc_version": "Lesefassung nach Ergänzungsvereinbarung vom 16.03.2026",
    "valid_from": "2026-03-16",
    "anlage": None,
}


pages = [p["text"] for p in pymupdf4llm.to_markdown(str(PDF_PATH), page_chunks=True)]


HEADER_RE = re.compile(r"^Vertrag nach § 125 Absatz 1 SGB V über die Versorgung mit Ergotherapie Lesefassung.*$", re.M)
FOOTER_RE = re.compile(r"^[\s-]*(Seite \d+ von \d+|LEGS:.*)\s*$", re.M)
FOOTNOTE_RE = re.compile(r"^> (\d+) (.+)$", re.M)  
SUP_RE = re.compile(r"<sup>(\d+)</sup>")

footnotes: dict[str, str] = {}


def clean_page(text):
    text = HEADER_RE.sub("", text)
    text = FOOTER_RE.sub("", text)
    for num, body in FOOTNOTE_RE.findall(text):
        footnotes[num] = body.strip()
    text = FOOTNOTE_RE.sub("", text)
    return text


pages = [clean_page(t) for t in pages]


def tidy(text):
    text = text.replace("**", "").replace("<br>", " ")
    text = re.sub(r"</?u>", "", text)
    text = re.sub(r"^\s*- (\([0-9]+[a-z]?\))", r"\1", text, flags=re.M)   # "- (3)" -> "(3)"
    text = re.sub(r"^\s*- ([a-z]\))", r"  \1", text, flags=re.M)          # "   - a)" -> "  a)"
    text = re.sub(r"(\w)- \n+\s*(?=(und|oder)\b)", r"\1- ", text)          # "Bachelor- und/oder" behalten
    text = re.sub(r"(\w)- \n+\s*(?=[a-zäöü])", r"\1", text)                 # Silbentrennung über Seitenumbruch
    text = re.sub(r"(?<=[a-zäöüß,])[ \t]*\n\s*\n\s*(?=[a-zäöü])", " ", text)  # Satz läuft über Seitenumbruch
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


chunks: list[dict] = []
paragraphs: dict[str, dict] = {}


def prefix(label, doc_short=DOC_META["doc_short"]):
    return f"[{doc_short}, Stand 16.03.2026]\n{label}\n\n"


#Begriffe von Seite 3 und 4
ROW_RE = re.compile(r"^\|([^|]+)\|([^|]+)\|\s*$", re.M)
for page_no in (3, 4):
    for term, definition in ROW_RE.findall(pages[page_no - 1]):
        term, definition = term.strip(), tidy(definition)
        if set(term) <= {"-"}:  # Tabellen-Trennzeile
            continue
        slug_src = term.lower().translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))
        slug = re.sub(r"[^a-z0-9]+", "_", slug_src).strip("_")
        text = f"{term}: {definition}"
        chunks.append({
            "chunk_id": f"rv_ergo_def_{slug}",
            **DOC_META,
            "section": "Begriffsbestimmungen",
            "paragraph": "Begriffsbestimmungen",
            "paragraph_title": "Begriffsbestimmungen",
            "absatz": None,
            "term": term,
            "pages": [page_no],
            "paragraph_id": "rv_ergo_def",
            "text": text,
            "embed_text": prefix(f"Begriffsbestimmung – {term}") + text,
        })

paragraphs["rv_ergo_def"] = {
    "label": "Begriffsbestimmungen",
    "text": "\n\n".join(c["text"] for c in chunks),
    "pages": [3, 4],
}

# ---------------------------------------------------------------------------
# 4. Präambel + §§ (Seiten 5-29): zusammenfügen mit Seitenmarkern
# ---------------------------------------------------------------------------
body = ""
for page_no in range(5, len(pages) + 1):
    body += f"\n<<PAGE {page_no}>>\n" + pages[page_no - 1]

PAGE_MARK_RE = re.compile(r"<<PAGE (\d+)>>")
# Nur echte Überschriften: "## **§ 7a Titel**" oder "## **Präambel**".
# Querverweise im Fließtext ("§ 124 Absatz 5 SGB V ...") werden so nicht getroffen.
SECTION_RE = re.compile(r"^#+ \*\*(Präambel|§ \d+[a-z]? [^*]+)\*\*\s*$", re.M)
ABSATZ_RE = re.compile(r"^\s*- \((\d+[a-z]?)\) ", re.M)


def pages_for(segment: str, start_page: int) -> tuple[list[int], int]:
    """Seiten, über die sich ein Segment erstreckt, + Seite am Segmentende."""
    pgs = [start_page]
    for m in PAGE_MARK_RE.finditer(segment):
        p = int(m.group(1))
        # Seitenmarker am Segmentende zählt nicht, wenn danach kein Text mehr kommt
        if segment[m.end():].strip():
            pgs.append(p)
        start_page = p
    return sorted(set(pgs)), start_page


def strip_marks(s: str) -> str:
    return PAGE_MARK_RE.sub("", s)


sections = list(SECTION_RE.finditer(body))
current_page = 5
# Seite vor der ersten Überschrift bestimmen
_, current_page = pages_for(body[: sections[0].start()], current_page)

for i, sec in enumerate(sections):
    heading = sec.group(1).strip()
    sec_body = body[sec.end(): sections[i + 1].start() if i + 1 < len(sections) else len(body)]

    if heading == "Präambel":
        par_num, par_title, pid = "Präambel", "Präambel", "rv_ergo_praeambel"
    else:
        m = re.match(r"§ (\d+[a-z]?) (.+)", heading)
        par_num, par_title = f"§ {m.group(1)}", m.group(2).strip()
        pid = f"rv_ergo_p{m.group(1)}"

    sec_pages, end_page = pages_for(sec_body, current_page)

    # Absätze splitten
    splits = list(ABSATZ_RE.finditer(sec_body))
    units = []  # (absatz, raw_text)
    if not splits:
        units.append((None, sec_body))
    else:
        intro = sec_body[: splits[0].start()]
        if strip_marks(intro).strip():
            units.append(("Einleitung", intro))
        for j, a in enumerate(splits):
            units.append((a.group(1), sec_body[a.start(): splits[j + 1].start() if j + 1 < len(splits) else len(sec_body)]))

    page_cursor = current_page
    # Seite zu Beginn des ersten Absatzes korrekt setzen
    if splits:
        _, page_cursor = pages_for(sec_body[: splits[0].start()], current_page)
    full_texts = []
    for absatz, raw in units:
        unit_pages, next_cursor = pages_for(raw, page_cursor)
        text = tidy(strip_marks(raw))

        # Fußnoten: Marker durch Hinweis ersetzen und Fußnotentext anhängen
        notes = SUP_RE.findall(text)
        text = SUP_RE.sub(lambda m: f" [Fußnote {m.group(1)}]", text)
        for n in notes:
            if n in footnotes:
                text += f"\n\nFußnote {n}: {footnotes[n]}"

        label = f"{par_num} {par_title}" if par_num != "Präambel" else "Präambel"
        if absatz and absatz != "Einleitung":
            label += f" – Absatz {absatz}"
        cid = pid + (f"_a{absatz}" if absatz and absatz != "Einleitung" else "_intro" if absatz else "")

        chunks.append({
            "chunk_id": cid,
            **DOC_META,
            "section": "Vertragstext",
            "paragraph": par_num,
            "paragraph_title": par_title,
            "absatz": absatz,
            "pages": unit_pages,
            "paragraph_id": pid,
            "text": text,
            "embed_text": prefix(label) + text,
        })
        full_texts.append(text)
        page_cursor = next_cursor

    paragraphs[pid] = {
        "label": f"{par_num} {par_title}" if par_num != "Präambel" else "Präambel",
        "text": "\n\n".join(full_texts),
        "pages": sec_pages,
    }
    current_page = end_page

# Dokument-Fußnote 1 (Schiedsspruch) als Dokument-Metadatum
doc_note = footnotes.get("1")

# ===========================================================================
# Anlage 1 – Leistungsbeschreibung
#
# Teil 1 (Allgemeines): je Ziffer ein Chunk, Ziffer 6 zusätzlich aufgeteilt in
#   Maßnahmenkatalog / Parallelbehandlung / Gruppentherapie.
# Teil 2 (Leistungen): je Leistung ein Chunk pro Rubrik-Gruppe:
#   def    – Definition (inkl. Regeln zur Gruppentherapie)
#   zeiten – Heilmittelpositionsnummer, Regelleistungszeit, Therapiezeit
#   ind    – Indikation (Tabelle, spaltenweise rekonstruiert)
#   leist  – Leistung
#   ziele  – Therapieziele
#   bes    – Besonderheiten (nur wenn vorhanden)
#   Kurze Leistungen (< ANL1_MIN_SPLIT_WORDS) bleiben ein einziger Chunk.
# ===========================================================================
ANL1_PATH = PDF_PATH.with_name("20260316_Ergotherapie_125_Absatz_1_SGB_V_Anlage_1_final.pdf")
ANL1_META = {
    "source": ANL1_PATH.name,
    "doc_title": "Anlage 1 – Leistungsbeschreibung zum Rahmenvertrag Ergotherapie nach § 125 Abs. 1 SGB V",
    "doc_short": "Rahmenvertrag Ergotherapie, Anlage 1 Leistungsbeschreibung",
    "doc_version": "Lesefassung nach Ergänzungsvereinbarung vom 16.03.2026",
    "valid_from": "2026-03-16",
    "anlage": "1",
}
ANL1_MIN_SPLIT_WORDS = 250   # kürzere Leistungen bleiben ein Chunk
ANL1_MIN_GROUP_WORDS = 60    # kleinere Rubriken werden mit dem Nachbarn zusammengelegt

ANL1_HEADER_RE = re.compile(
    r"^(#+ )?Anlage 1: Leistungsbeschreibung.*$"
    r"|^zum Vertrag nach § 125 Absatz 1 SGB V für Ergotherapie Lesefassung.*$", re.M)

# Die Tabelle "Therapiezeit" auf S. 17 wird als Fließtext extrahiert, die Spalten
# sind dabei vermischt. Gezielt reparieren; fehlt der Text, bricht das Skript ab.
ANL1_FIXUPS = [
    ("Bei 54105: 60 Minuten 15 Minuten je Behandlungseinheit Bei 54109: 105 Minuten "
     "Bei 54208: 60 Minuten Bei 54212: 90 Minuten",
     "Bei 54105: 60 Minuten\nBei 54109: 105 Minuten\nBei 54208: 60 Minuten\nBei 54212: 90 Minuten\n"
     "Vor- und Nachbereitung, Dokumentation: 15 Minuten je Behandlungseinheit"),
    # Thermotherapie (S. 21): Aufzählung ohne Trennzeichen
    ("Schmerzlinderung Normalisierung des Muskeltonus Verbesserung der Durchblutung Verbesserung von",
     "\n- Schmerzlinderung\n- Normalisierung des Muskeltonus\n- Verbesserung der Durchblutung\n- Verbesserung von"),
]

# Indikationstabellen, die auf der Folgeseite als Fragment weiterlaufen:
# Seite -> Spalte, die fortgesetzt wird (0 Diagnosegruppen, 1 Schädigungen, 2 Beeinträchtigungen)
ANL1_TABLE_CONTINUATION = {11: 1, 15: 2, 19: 1, 23: 0}

anl1_pages = [p["text"] for p in pymupdf4llm.to_markdown(str(ANL1_PATH), page_chunks=True)]


def join_pieces(pieces):
    """Zellfragmente zusammenfügen, Silbentrennung ("will-" + "kürlicher") auflösen."""
    out = ""
    for piece in pieces:
        piece = piece.replace("**", "").replace("¬", "").strip()
        if not piece or re.fullmatch(r"[a-zß]{1,2}", piece):  # OCR-Reste wie "fi", "i"
            continue
        if not out:
            out = piece
        elif out.endswith("-") and (piece[0].islower() and not re.match(r"(und|oder|bzw)\b", piece)):
            if out.endswith("isch-") or not out[-2:-1].isalpha():
                out += piece                     # "sensomotorisch-perzeptiv", "und -strukturen"
            else:
                out = out[:-1] + piece           # Silbentrennung "will-" + "kürlicher"
        elif out.endswith("-") and out[-2:-1].isalpha() and (piece[0] == "/" or piece[0].isupper()):
            out += piece                         # "Hilfs-/Verkehrsmittel", "Rechts-Links-Koordination"
        else:
            out += " " + piece
    return out


def table_rows(block):
    rows = []
    for line in block:
        cells = line.strip()[1:-1].split("|")
        if all(set(c.strip()) <= {"-"} for c in cells):  # Trennzeile |---|---|
            continue
        rows.append([c.split("<br>") for c in cells])
    return rows


indikationen: list[dict] = []


def render_table(block, page_no):
    """Markdown-Tabelle -> Textzeilen. Indikationstabellen werden als Platzhalter
    ausgegeben und erst am Ende spaltenweise gerendert (sie laufen über Seiten)."""
    rows = table_rows(block)
    out = []
    i = 0
    while i < len(rows):
        first = join_pieces(rows[i][0])
        if first.startswith("Therapiezeit"):
            j = i + 1
            while j < len(rows) and not join_pieces(rows[j][0]).startswith("Indikation"):
                j += 1
            seg = rows[i + 1:j]
            zeiten = join_pieces([p for r in seg for p in r[0]])
            zeiten = re.sub(r"^[−-]\s*", "", zeiten)
            zeiten = re.sub(r" (?=Bei \d{5})", "\n", zeiten)
            vnd = join_pieces([p for r in seg for c in r[1:] for p in c])
            out += ["**Therapiezeit:**", zeiten, f"Vor- und Nachbereitung, Dokumentation: {vnd}"]
            i = j
        elif first.startswith("Indikation"):
            j = i + 1
            while j < len(rows) and not join_pieces(rows[j][0]).startswith("Diagnosegruppen"):
                j += 1  # Zwischenzeilen wie "Lagerungsschiene | Funktionsschiene" überspringen
            header = [join_pieces(c) for c in rows[j]] if j < len(rows) else []
            cols = [[] for _ in header]
            k = j + 1
            while k < len(rows) and not join_pieces(rows[k][0]).startswith("Leistung"):
                for c, cell in enumerate(rows[k][:len(cols)]):
                    cols[c] += cell
                k += 1
            indikationen.append({"header": header, "cols": cols, "pages": {page_no}})
            out += ["**Indikation:**", f"<<INDIKATION {len(indikationen) - 1}>>"]
            i = k
        elif first.startswith("Leistung"):
            out.append("**Leistung:**")
            i += 1
        elif page_no in ANL1_TABLE_CONTINUATION and indikationen:
            ind = indikationen[-1]
            col = ANL1_TABLE_CONTINUATION[page_no]
            j = i
            while j < len(rows) and not join_pieces(rows[j][0]).startswith("Leistung"):
                row = rows[j]
                if len(row) == 2 and len(row[0]) == len(row[1]) > 1:
                    # "d)<br>e)" | "der Selbstversorgung<br>des häuslichen Lebens" -> paarweise
                    ind["cols"][col] += [f"{a} {b}" for a, b in zip(row[0], row[1])]
                else:
                    ind["cols"][col] += [p for c in row for p in c]
                j += 1
            ind["pages"].add(page_no)
            i = j
        else:  # unbekannte Tabelle: zeilenweise als Text
            out.append(" | ".join(join_pieces(c) for c in rows[i]))
            i += 1
    return out


def render_indikation(ind):
    parts = []
    for label, pieces in zip(ind["header"], ind["cols"]):
        text = " " + join_pieces(pieces)
        text = re.sub(r"\s+(?=(SB|EN|PS) ?\d\b)", "\n- ", text)        # Diagnosegruppen je Zeile
        text = re.sub(r"\s+(?=\d{1,2}\) )", "\n- ", text)                 # 1) 2) ...
        text = re.sub(r"\s+(?=[a-i]\) )", "\n  - ", text)                 # a) b) ...
        parts.append(f"{label.rstrip(':')}:\n{text.strip(' ')}".replace(":\n\n", ":\n"))
    return "\n".join(parts)


# --- Seiten zu einem Textstrom mit Seitenmarkern zusammenfügen -------------
stream_lines = []
for page_no, text in enumerate(anl1_pages, start=1):
    if page_no == 1:  # Deckblatt
        continue
    text = ANL1_HEADER_RE.sub("", text)
    text = FOOTER_RE.sub("", text)
    for old, new in ANL1_FIXUPS:
        if old in text:
            text = text.replace(old, new)
    stream_lines.append(f"<<PAGE {page_no}>>")
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            stream_lines += render_table(lines[i:j], page_no)
            i = j
        else:
            stream_lines.append(lines[i].rstrip())
            i += 1
anl1_stream = "\n".join(stream_lines)

for old, new in ANL1_FIXUPS:
    if new not in anl1_stream:
        raise RuntimeError(f"Fixup nicht angewendet: {old[:50]}…")

# Satz läuft über einen Seitenumbruch: Zeilen verbinden, Seitenmarker bleibt inline
PAGE_JOIN_RE = re.compile(r"^([^\n]*[a-zäöüß,])[ \t]*\n\s*(<<PAGE \d+>>)\s*\n\s*([^\n]+)", re.M)


def _page_join(m):
    prev, mark, nxt = m.group(1), m.group(2), m.group(3)
    if nxt.startswith(("|", "#", "**", "<<", "- ")):
        return m.group(0)
    is_list_item = prev.lstrip().startswith("-")
    if nxt[0].islower() or not is_list_item or prev.endswith("en"):
        return f"{prev} {mark} {nxt}"
    return m.group(0)


anl1_stream = PAGE_JOIN_RE.sub(_page_join, anl1_stream)


def tidy_anl(text):
    text = strip_marks(text)
    text = text.replace("**", "").replace("`o`", "\n  -")
    text = re.sub(r"</?u>", "", text)
    text = re.sub(r"^#+ ", "", text, flags=re.M)
    text = re.sub(r"(?<=[^\s-]) +(?=\d{1,2}\) [A-ZÄÖÜ])", "\n- ", text)  # "5) … 6) …" auf eigene Zeilen
    text = re.sub(r"(?<=\S)[ \t]+", " ", text)
    text = re.sub(r"^[ \t]{2,}- ", "  - ", text, flags=re.M)              # verschachtelte Aufzählung
    text = re.sub(r"^[ \t]+(?![ \t]*- )", "", text, flags=re.M)
    text = re.sub(r"^(?=\d{1,2}\) )", "- ", text, flags=re.M)             # "1) …" ohne Spiegelstrich
    text = re.sub(r"^ ?- *$", "", text, flags=re.M)                       # leere Aufzählungspunkte
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def anl1_chunk(cid, pid, teil, ziffer, title, absatz, label, text, pgs):
    chunks.append({
        "chunk_id": cid,
        **ANL1_META,
        "section": f"Anlage 1 – {teil}",
        "paragraph": f"Anlage 1 {teil} Ziffer {ziffer}",
        "paragraph_title": title,
        "absatz": absatz,
        "pages": pgs,
        "paragraph_id": pid,
        "text": text,
        "embed_text": prefix(label, ANL1_META["doc_short"]) + text,
    })


ZIFFER_RE = re.compile(r"^#+ \*\*(\d+)\. ([^*]+?):?\s*\*\*\s*$", re.M)
TEIL2_RE = re.compile(r"^Teil 2 Beschreibungen der Leistungen\s*$", re.M)
TEIL1_RE = re.compile(r"^#+ Teil 1: .*$", re.M)
LABEL_RE = re.compile(
    r"(?:^#+ )?\*\*(Definition|Heilmittelpositionsnummer|Regelleistungszeit|Therapiezeit|"
    r"Indikation|Leistung|Therapieziele|Besonderheiten)\b[^*]*\*\*", re.M)
LABEL_GROUP = {
    "Definition": "def", "Heilmittelpositionsnummer": "zeiten", "Regelleistungszeit": "zeiten",
    "Therapiezeit": "zeiten", "Indikation": "ind", "Leistung": "leist",
    "Therapieziele": "ziele", "Besonderheiten": "bes",
}
GROUP_TITLE = {
    "def": "Definition", "zeiten": "Positionsnummern und Behandlungszeiten",
    "ind": "Indikation", "leist": "Leistungsinhalte", "ziele": "Therapieziele",
    "bes": "Besonderheiten",
}

t1_start = TEIL1_RE.search(anl1_stream)
t2_start = TEIL2_RE.search(anl1_stream)
# Seite am Anfang von Teil 1 bestimmen
_, anl1_page = pages_for(anl1_stream[: t1_start.start()], 2)

for teil, part, offset in (
    ("Teil 1", anl1_stream[t1_start.end(): t2_start.start()], t1_start.end()),
    ("Teil 2", anl1_stream[t2_start.end():], t2_start.end()),
):
    _, anl1_page = pages_for(anl1_stream[:offset], 2)
    heads = list(ZIFFER_RE.finditer(part))
    for i, h in enumerate(heads):
        ziffer, title = h.group(1), h.group(2).strip()
        raw = part[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(part)]
        _, start_page = pages_for(part[: h.end()], anl1_page)
        z_pages, _ = pages_for(raw, start_page)
        t = "t1" if teil == "Teil 1" else "t2"
        pid = f"rv_ergo_anl1_{t}_z{ziffer}"
        base_label = f"Anlage 1 {teil} Ziffer {ziffer}: {title}"

        if teil == "Teil 1":
            # Ziffer 6 an "Parallelbehandlung:" / "Gruppentherapie:" teilen
            sub_re = re.compile(r"^(Parallelbehandlung|Gruppentherapie):\s*$", re.M)
            subs = list(sub_re.finditer(raw))
            units = [(None, raw[: subs[0].start()] if subs else raw)]
            for j, s in enumerate(subs):
                units.append((s.group(1), raw[s.start(): subs[j + 1].start() if j + 1 < len(subs) else len(raw)]))
            cursor = start_page
            for sub, sraw in units:
                u_pages, cursor = pages_for(sraw, cursor)
                text = tidy_anl(sraw)
                cid = pid + (f"_{sub.lower()}" if sub else "")
                label = base_label + (f" – {sub}" if sub else "")
                anl1_chunk(cid, pid, teil, ziffer, title, sub, label, text, u_pages)
            paragraphs[pid] = {"label": base_label, "text": tidy_anl(raw), "pages": z_pages}
            continue

        # Teil 2: nach Rubriken gruppieren
        labels = list(LABEL_RE.finditer(raw))
        groups: dict[str, list[str]] = {}
        group_pages: dict[str, set[int]] = {}
        cursor = start_page
        for j, lab in enumerate(labels):
            name = lab.group(1)
            seg = raw[lab.end(): labels[j + 1].start() if j + 1 < len(labels) else len(raw)]
            seg_pages, cursor = pages_for(raw[lab.start(): labels[j + 1].start() if j + 1 < len(labels) else len(raw)], cursor)
            for m in re.finditer(r"<<INDIKATION (\d+)>>", seg):
                seg_pages = sorted(set(seg_pages) | indikationen[int(m.group(1))]["pages"])
            seg = re.sub(r"<<INDIKATION (\d+)>>", lambda m: render_indikation(indikationen[int(m.group(1))]), seg)
            body_text = tidy_anl(seg)
            if not body_text or body_text in {"-", "−"}:
                continue
            g = LABEL_GROUP[name]
            if g == "zeiten":  # mehrere Positionsnummern in einer Zeile trennen
                body_text = re.sub(r"(?<!Bei)(?<=[^\s-]) +(?=5\d{4}:? (?:[A-ZÄÖÜ]|\d+ Minuten))", "\n", body_text)
                body_text = re.sub(r"^-\n(?=5\d{4})", "- ", body_text, flags=re.M)
            heading = "Therapiezeit" if name == "Therapiezeit" else name
            groups.setdefault(g, []).append(f"{heading}:\n{body_text}")
            group_pages.setdefault(g, set()).update(seg_pages)

        group_texts = {g: "\n\n".join(v) for g, v in groups.items()}
        full = "\n\n".join(group_texts.values())
        if len(full.split()) < ANL1_MIN_SPLIT_WORDS:
            anl1_chunk(pid, pid, teil, ziffer, title, None, base_label, full, z_pages)
        else:
            # Sehr kleine Rubriken mit der vorherigen (bzw. nächsten) zusammenlegen
            merged: list[list] = []  # [keys, text, pages]
            for g, text in group_texts.items():
                if merged and len(merged[-1][1].split()) < ANL1_MIN_GROUP_WORDS:
                    merged[-1][0].append(g)
                    merged[-1][1] += "\n\n" + text
                    merged[-1][2] |= group_pages[g]
                elif merged and len(text.split()) < ANL1_MIN_GROUP_WORDS:
                    merged[-1][0].append(g)
                    merged[-1][1] += "\n\n" + text
                    merged[-1][2] |= group_pages[g]
                else:
                    merged.append([[g], text, set(group_pages[g])])
            for keys, text, pgs in merged:
                title_part = ", ".join(GROUP_TITLE[k] for k in keys)
                anl1_chunk(f"{pid}_{'_'.join(keys)}", pid, teil, ziffer, title, title_part,
                           f"{base_label} – {title_part}", text, sorted(pgs))
        paragraphs[pid] = {"label": base_label, "text": full, "pages": z_pages}

# ===========================================================================
# Anlage 3 – Notwendige Angaben auf der Heilmittelverordnung und
#            einheitliche Regelungen zur Abrechnung
#
# Ziffern 1-4 (Fließtext mit Absätzen): je Ziffer ein Chunk; Ziffern mit
#   mehr als ANL3_MIN_SPLIT_WORDS Wörtern (Ziffer 4 Korrekturregeln) je Absatz.
# Ziffer 5 (Verordnungsdaten): ein Chunk für die Einleitung inkl. Erläuterung
#   der Angabearten, danach je Verordnungsfeld a) ... r) ein Chunk. Jedes Feld
#   ist eine Tabelle (Art der Angabe / Erläuterung / Korrekturmöglichkeit /
#   Korrekturzeitpunkt), die oft über Seitenumbrüche läuft.
# Screenshots des Verordnungsmusters (Abbildung 1 und 2) werden verworfen.
# ===========================================================================
ANL3_PATH = PDF_PATH.with_name("20260316_Ergotherapie_125_Absatz_1_SGB_V_Anlage_3_final.pdf")
ANL3_META = {
    "source": ANL3_PATH.name,
    "doc_title": "Anlage 3 – Notwendige Angaben auf der Heilmittelverordnung und einheitliche "
                 "Regelungen zur Abrechnung zum Rahmenvertrag Ergotherapie nach § 125 Abs. 1 SGB V",
    "doc_short": "Rahmenvertrag Ergotherapie, Anlage 3 Verordnungsangaben und Abrechnung",
    "doc_version": "Lesefassung nach Ergänzungsvereinbarung vom 16.03.2026",
    "valid_from": "2026-03-16",
    "anlage": "3",
}
ANL3_MIN_SPLIT_WORDS = 250

ANL3_HEADER_RE = re.compile(r"^(#+ )?Anlage 3: notwendige Angaben auf der Heilmittelverordnung.*$", re.M)
PICTURE_RE = re.compile(r"<!-- Start of picture text -->.*?<!-- End of picture text -->", re.S)
FIGURE_CAPTION_RE = re.compile(r"^\*\*Abbildung \d+[^\n]*$", re.M)
ANL3_FOOTNOTE_RE = re.compile(r"^> (\d+)? ?(.+?)\s*$", re.M)
# Tippfehler im Original, die die Suche nach dem Feld behindern würden
ANL3_FIXUPS = [("Behandlunsgabbruch", "Behandlungsabbruch")]

anl3_footnotes: dict[str, str] = {}


def anl3_clean_page(text):
    text = ANL3_HEADER_RE.sub("", text)
    text = FOOTER_RE.sub("", text)
    text = PICTURE_RE.sub("", text)
    text = FIGURE_CAPTION_RE.sub("", text)
    for old, new in ANL3_FIXUPS:
        text = text.replace(old, new)
    last = None
    for num, body in ANL3_FOOTNOTE_RE.findall(text):
        if num:
            last = num
            anl3_footnotes[num] = body
        elif last:  # Fußnote läuft über eine zweite Zeile ("> festgesetzt.")
            anl3_footnotes[last] += " " + body
    return ANL3_FOOTNOTE_RE.sub("", text)


anl3_pages = [p["text"] for p in pymupdf4llm.to_markdown(str(ANL3_PATH), page_chunks=True)]
anl3_stream = ""
for page_no, text in enumerate(anl3_pages, start=1):
    if page_no == 1:  # Deckblatt
        continue
    anl3_stream += f"\n<<PAGE {page_no}>>\n" + anl3_clean_page(text)

ANL3_ZIFFER_RE = re.compile(r"^(?:#+ )?\*\*(\d+)\. ([^*]+?)\s*\*\*\s*$", re.M)
ANL3_FIELD_RE = re.compile(r"^#+ \*\*([a-r]\d?)\) ([^*]+?)\s*\*\*\s*$", re.M)
ANL3_ART_RE = re.compile(r"^#+ \*\*Erläuterung zur Art der Angabe:?\*\*\s*$", re.M)


def anl3_notes(text):
    """<sup>n</sup> entfernen, zugehörige Fußnoten als Hinweis anhängen."""
    nums = re.findall(r"<sup>(\d+)</sup>", text)
    text = re.sub(r"<sup>\d+</sup>(?=\S)", " ", text)   # "bestätigen.<sup>6</sup>Es gilt"
    text = re.sub(r"[ \t]*<sup>\d+</sup>", "", text).strip()  # Zeilenumbruch dahinter erhalten
    for n in nums:
        if n in anl3_footnotes:
            text += f"\n\nFußnote {n}: {anl3_footnotes[n]}"
    return text


def tidy_anl3(text):
    text = strip_marks(text).replace("**", "")
    text = re.sub(r"^#+ ", "", text, flags=re.M)
    text = re.sub(r"^\s*- (\(\d+[a-z]?\))", r"\1", text, flags=re.M)        # "- (3)" -> "(3)"
    text = re.sub(r"^[ \t]{2,}- ", "  - ", text, flags=re.M)                # Unterpunkte
    # Satz läuft über Leerzeile / Seitenumbruch weiter
    text = re.sub(r"(?<=[^.:;,\s])[ \t]*\n\s*\n\s*(?=[^\s\-(])", " ", text)
    text = re.sub(r"(?<=\S)[ \t]+", " ", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"\n{2,}", "\n", text)
    return anl3_notes(text.strip())


def join_cell(pieces):
    """Wie join_pieces, aber Unterpunkte ("a) …", "Doppelbehandlung:") auf eigene Zeilen."""
    lines, current = [], []
    for piece in pieces:
        p = piece.replace("**", "").strip()
        if current and (re.match(r"[a-z]\) ", p) or re.fullmatch(r"[A-ZÄÖÜ][\w\- ]{2,40}:", p)):
            lines.append(join_pieces(current))
            current = []
        current.append(piece)
    if current:
        lines.append(join_pieces(current))
    return "\n".join(lines)


def anl3_table_text(raw):
    """Tabellenzeilen eines Felds (über Seiten verteilt) -> 'Schlüssel: Wert'-Text."""
    block = [l for l in strip_marks(raw).split("\n") if l.lstrip().startswith("|")]
    entries: list[list] = []  # [key, pieces]
    for row in table_rows(block):
        key = join_pieces(row[0])
        value = [p for cell in row[1:] for p in cell]
        if not key and entries:   # Fortsetzung der vorherigen Zeile (Seitenumbruch)
            entries[-1][1] += value
        else:
            entries.append([key, value])
    out = []
    for key, pieces in entries:
        value = join_cell(pieces)
        out.append(f"{key}:" + ("\n" if "\n" in value else " ") + value)
    return anl3_notes("\n".join(out))


def anl3_chunk(cid, pid, ziffer, title, absatz, label, text, pgs):
    chunks.append({
        "chunk_id": cid,
        **ANL3_META,
        "section": "Anlage 3",
        "paragraph": f"Anlage 3 Ziffer {ziffer}",
        "paragraph_title": title,
        "absatz": absatz,
        "pages": pgs,
        "paragraph_id": pid,
        "text": text,
        "embed_text": prefix(label, ANL3_META["doc_short"]) + text,
    })


anl3_heads = list(ANL3_ZIFFER_RE.finditer(anl3_stream))
for i, h in enumerate(anl3_heads):
    ziffer, title = h.group(1), h.group(2).strip()
    raw = anl3_stream[h.end(): anl3_heads[i + 1].start() if i + 1 < len(anl3_heads) else len(anl3_stream)]
    _, start_page = pages_for(anl3_stream[: h.end()], 2)
    z_pages, _ = pages_for(raw, start_page)
    pid = f"rv_ergo_anl3_z{ziffer}"
    base_label = f"Anlage 3 Ziffer {ziffer}: {title}"

    if ziffer != "5":
        full = tidy_anl3(raw)
        splits = list(ABSATZ_RE.finditer(raw))
        if len(full.split()) < ANL3_MIN_SPLIT_WORDS or not splits:
            anl3_chunk(pid, pid, ziffer, title, None, base_label, full, z_pages)
        else:
            cursor = start_page
            _, cursor = pages_for(raw[: splits[0].start()], cursor)
            for j, a in enumerate(splits):
                seg = raw[a.start(): splits[j + 1].start() if j + 1 < len(splits) else len(raw)]
                seg_pages, cursor = pages_for(seg, cursor)
                anl3_chunk(f"{pid}_a{a.group(1)}", pid, ziffer, title, a.group(1),
                           f"{base_label} – Absatz {a.group(1)}", tidy_anl3(seg), seg_pages)
        paragraphs[pid] = {"label": base_label, "text": full, "pages": z_pages}
        continue

    # Ziffer 5: Einleitung + Erläuterung der Angabearten, dann je Feld ein Chunk
    fields = list(ANL3_FIELD_RE.finditer(raw))
    intro_raw = raw[: fields[0].start()]
    art = ANL3_ART_RE.search(intro_raw)
    intro_text = tidy_anl3(intro_raw[: art.start()] if art else intro_raw)
    if art:
        intro_text += "\n\nErläuterung zur Art der Angabe:\n" + anl3_table_text(intro_raw[art.end():])
    intro_pages, cursor = pages_for(intro_raw, start_page)
    # Seiten nur mit Screenshots (Abbildungen) gehören nicht zum Chunk
    intro_pages = [p for p in intro_pages
                   if strip_marks(intro_raw.split(f"<<PAGE {p}>>")[-1].split("<<PAGE")[0]).strip()
                   or p == start_page]
    anl3_chunk(f"{pid}_einleitung", pid, ziffer, title, "Einleitung",
               f"{base_label} – Einleitung und Art der Angaben", intro_text, intro_pages)
    full_texts = [intro_text]

    for j, f in enumerate(fields):
        key, name = f.group(1), f.group(2).strip()
        seg = raw[f.end(): fields[j + 1].start() if j + 1 < len(fields) else len(raw)]
        seg_pages, cursor = pages_for(raw[f.start(): f.end()] + seg, cursor)
        text = f"Verordnungsfeld {key}) {name}\n" + anl3_table_text(seg)
        anl3_chunk(f"{pid}_{key}", pid, ziffer, title, f"{key}) {name}",
                   f"{base_label} – Verordnungsfeld {key}) {name}", text, seg_pages)
        full_texts.append(text)
    paragraphs[pid] = {"label": base_label, "text": "\n\n".join(full_texts), "pages": z_pages}

# ---------------------------------------------------------------------------
# 5. Ausgabe
# ---------------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(OUT_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        if doc_note:
            c["doc_note"] = doc_note
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(OUT_DIR / "paragraphs.json", "w", encoding="utf-8") as f:
    json.dump(paragraphs, f, ensure_ascii=False, indent=2)

# Kurze Statistik
words = [len(c["text"].split()) for c in chunks]
print(f"{len(chunks)} Chunks, {len(paragraphs)} Paragraphen-Einheiten")
print(f"Wörter pro Chunk: min {min(words)}, median {sorted(words)[len(words)//2]}, max {max(words)}")
