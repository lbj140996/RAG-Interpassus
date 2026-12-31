"""Chunker für die Heilmittel-Richtlinie (HeilM-RL) des G-BA.

Aufgenommen werden nur die für eine Ergotherapie-Praxis im psychosozialen
Bereich relevanten Teile:

  Erster Teil   §§ 1-8, 11-13a, 15-16b (Grundsätze, Verordnung,
                Verordnungsfall, langfristiger Bedarf, Ort der Leistungserbringung/
                Hausbesuch, Auswahl der Heilmittel, Blankoverordnung,
                Behandlungsbeginn/-durchführung, Entlassmanagement, Telemedizin)

Nicht aufgenommen: Anlage 3 (Änderung von Verordnungen). Dieselben Fälle regelt
Anlage 3 des Rahmenvertrags ausführlicher und teils abweichend (z. B.
Heilmittelbereich: dort "keine Korrektur erforderlich", hier "Information an
den Verordner"); eine zweite Tabelle würde widersprüchliche Treffer liefern.
Die zugrunde liegenden §§ 13 und 16 sind enthalten.
                §§ 35-40 (Maßnahmen der Ergotherapie)
  Anlage 1      Nicht verordnungsfähige Heilmittel
  Anlage 2      Diagnoseliste langfristiger Heilmittelbedarf – nur Einträge mit
                ergotherapeutischer Diagnosegruppe EN oder PS
  Zweiter Teil  Heilmittelkatalog Ergotherapie: EN1-EN3 (Nervensystem) und
                PS1-PS4 (Psychische Störungen), je Diagnosegruppe ein Chunk

Paragraphen mit weniger als MIN_SPLIT_WORDS Wörtern bleiben ein Chunk, längere
werden je Absatz geteilt. Die Tabellen (Katalog, Anlage 2) werden mit der
Tabellenerkennung von PyMuPDF gelesen, weil sie verbundene Zellen enthalten,
die der Markdown-Export zeilenweise zerreißt.

Ausgabe (getrennt vom Rahmenvertrag, damit dessen Index unverändert bleibt):
  data/chunks_heilmrl.jsonl, data/paragraphs_heilmrl.json
Aufruf: python -m chunking.chunk_heilmrl [Ausgabeordner]
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

from rag.config import ASSETS_DIR, DATA_DIR

PDF_PATH = ASSETS_DIR / "HeilM-RL_2025-05-15_iK-2025-08-05.pdf"
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR
CHUNKS_OUT = OUT_DIR / "chunks_heilmrl.jsonl"
PARAGRAPHS_OUT = OUT_DIR / "paragraphs_heilmrl.json"

STAND = "05.08.2025"
DOC_META = {
    "source": PDF_PATH.name,
    "doc_title": "Richtlinie des Gemeinsamen Bundesausschusses über die Verordnung von "
                 "Heilmitteln in der vertragsärztlichen Versorgung (Heilmittel-Richtlinie/HeilM-RL)",
    "doc_short": "Heilmittel-Richtlinie",
    "doc_version": "zuletzt geändert am 15.05.2025 (BAnz AT 04.08.2025 B3), in Kraft seit 05.08.2025",
    "valid_from": "2025-08-05",
    "anlage": None,
}

# Paragraphen des Ersten Teils, die aufgenommen werden (alle anderen entfallen)
INCLUDED_PARAGRAPHS = {
    "1", "2", "3", "4", "5", "6", "7", "8", "11", "12", "13", "13a", "15", "16", "16a", "16b",
    "35", "36", "37", "38", "39", "40",
}
MIN_SPLIT_WORDS = 250     # kürzere Paragraphen bleiben ein Chunk
ANL2_MAX_WORDS = 300      # Anlage 2: Untergruppen bis zu dieser Größe zusammenfassen

# Diagnosegruppen des Katalogs, die aufgenommen werden, mit Titel. Der Titel
# dient auch dazu, ihn in der ersten Tabellenspalte von den Beispielen zu trennen.
KATALOG_GROUPS = {
    "EN1": "ZNS-Erkrankungen (Gehirn), Entwicklungsstörungen",
    "EN2": "ZNS-Erkrankungen (Rückenmark)/ Neuromuskuläre Erkrankungen",
    "EN3": "Periphere Nervenläsionen/ Muskelerkrankungen",
    "PS1": "Entwicklungs-, Verhaltens- und emotionale Störungen mit Beginn in Kindheit und Jugend",
    "PS2": "Neurotische, Belastungs-, somatoforme und Persönlichkeitsstörungen",
    "PS3": "Wahnhafte und affektive Störungen/ Abhängigkeitserkrankungen",
    "PS4": "Dementielle Syndrome",
}
KATALOG_BEREICH = {"EN": "Erkrankungen des Nervensystems", "PS": "Psychische Störungen"}
ANL2_DG_RE = re.compile(r"\b(EN|PS)\d\b")   # Anlage 2: nur Einträge mit diesen Ergo-Diagnosegruppen

doc = pymupdf.open(PDF_PATH)


# ===========================================================================
# 0. Tabellen und Überschriften VOR dem Import von pymupdf4llm lesen.
#    Der Import aktiviert pymupdf.layout, danach liefert find_tables() Zellen
#    ohne Leerzeichen und zerstückelte ICD-Codes ("F840\n.\n…").
# ===========================================================================
def last_page(pattern):
    """Letzte Seite, deren Text auf pattern passt (die erste ist das Inhaltsverzeichnis)."""
    hits = [no for no, page in enumerate(doc, start=1) if re.search(pattern, page.get_text(), re.M)]
    if not hits:
        raise RuntimeError(f"Seite nicht gefunden: {pattern}")
    return hits[-1]


def headings_outside_tables(page, bboxes):
    """Fett gesetzte Zeilen außerhalb von Tabellen -> [(y, Text)]; Folgezeilen zusammengefasst."""
    out: list[list] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            text = "".join(s["text"] for s in spans).strip()
            y0, y1 = line["bbox"][1], line["bbox"][3]
            if not text or not all(s["flags"] & 16 for s in spans):
                continue
            if any(b[1] - 1 <= y0 <= b[3] for b in bboxes):
                continue
            if out and 0 <= y0 - out[-1][2] < 6:          # Überschrift über zwei Zeilen
                out[-1][1] += " " + text
                out[-1][2] = y1
            else:
                out.append([y0, text, y1])
    return [(y, t) for y, t, _ in out]


kat_start = last_page(r"^IV\.\s+Maßnahmen der Ergotherapie")
kat_end = last_page(r"^V\.\s+Maßnahmen der Ernährungstherapie") - 1
a2_start = last_page(r"^Anlage 2 zur Heilmittel-Richtlinie")
a2_end = last_page(r"^Anlage 3 zur HeilM-RL") - 1

TABLES: dict[int, list] = {}      # Seite -> [(bbox, Zeilen)]
HEADINGS: dict[int, list] = {}    # Seite -> [(y, Überschrift)]
for no in [*range(kat_start, kat_end + 1), *range(a2_start, a2_end + 1)]:
    tabs = doc[no - 1].find_tables().tables
    TABLES[no] = [(t.bbox, t.extract()) for t in tabs]
    HEADINGS[no] = headings_outside_tables(doc[no - 1], [t.bbox for t in tabs])

import pymupdf4llm  # noqa: E402  (erst hier, siehe oben)

md_pages = [p["text"] for p in pymupdf4llm.to_markdown(str(PDF_PATH), page_chunks=True)]

chunks: list[dict] = []
paragraphs: dict[str, dict] = {}


def prefix(label):
    return f"[{DOC_META['doc_short']}, Stand {STAND}]\n{label}\n\n"


def add_chunk(cid, pid, section, paragraph, title, absatz, label, text, pgs, anlage=None, **extra):
    chunks.append({
        "chunk_id": cid,
        **DOC_META,
        "anlage": anlage,
        "section": section,
        "paragraph": paragraph,
        "paragraph_title": title,
        "absatz": absatz,
        "pages": pgs,
        "paragraph_id": pid,
        **extra,
        "text": text,
        "embed_text": prefix(label) + text,
    })


def find_page(pattern, start=1):
    """Erste Seite (1-basiert) ab start, deren Markdown auf pattern passt."""
    for no in range(start, len(md_pages) + 1):
        if re.search(pattern, md_pages[no - 1], re.M):
            return no
    raise RuntimeError(f"Seite nicht gefunden: {pattern}")


# ===========================================================================
# 1. Fließtext: Erster Teil (Abschnitte A-C und G) und Anlage 1
# ===========================================================================
PAGE_MARK_RE = re.compile(r"<<PAGE (\d+)>>")
PAGE_NO_RE = re.compile(r"^\s*\d{1,3}\s*$", re.M)                        # Seitenzahl unten
PARA_RE = re.compile(r"^#+ \*\*§ (\d+[a-z]?) (?:– )?([^*]+?)\s*\*\*\s*$", re.M)
ABSCHNITT_RE = re.compile(r"^#+ \*\*([A-H])\. ([^*]+?)\s*\*\*\s*$", re.M)
ABSATZ_RE = re.compile(r"^\s*(?:- )?\((\d+[a-z]?)\) ", re.M)


def pages_for(segment, start_page):
    """Seiten, über die sich ein Segment erstreckt, + Seite am Segmentende."""
    pgs = [start_page]
    for m in PAGE_MARK_RE.finditer(segment):
        p = int(m.group(1))
        if segment[m.end():].strip():   # Marker am Ende ohne Text danach zählt nicht
            pgs.append(p)
        start_page = p
    return sorted(set(pgs)), start_page


def stream(first, last):
    out = ""
    for no in range(first, last + 1):
        out += f"\n<<PAGE {no}>>\n" + PAGE_NO_RE.sub("", md_pages[no - 1])
    return out


LIST_ITEM_RE = re.compile(r"^\s*(- |\d+\. )")


def relevel(text):
    """Einrückung von Aufzählungen auf zwei Ebenen (0 bzw. 2 Leerzeichen) abbilden.

    Der Markdown-Export rückt gleiche Ebenen je nach Liste und sogar nach einem
    Seitenumbruch unterschiedlich weit ein. Die aufgenommenen Listen haben
    höchstens zwei Ebenen: die geringste Einrückung einer zusammenhängenden
    Liste ist Ebene 1, jede größere Ebene 2."""
    out, block = [], []

    def flush():
        if block:
            base = min(len(l) - len(l.lstrip()) for l in block)
            out.extend(("  " if len(l) - len(l.lstrip()) > base else "") + l.lstrip() for l in block)
        block.clear()

    for line in text.split("\n"):
        if LIST_ITEM_RE.match(line):
            block.append(line)
        elif not line.strip() and block:
            continue                                     # Leerzeile innerhalb der Liste
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out)


def tidy(text):
    text = PAGE_MARK_RE.sub("", text)
    text = text.replace("**", "")
    text = re.sub(r"^#+ ", "", text, flags=re.M)
    # Satznummern: hochgestellt (<sup>2</sup>) oder als Ziffer vor dem Satz ("(1) 1Die")
    text = re.sub(r"<sup>\d+</sup>", "", text)
    text = re.sub(r"(^|\) |[.:;] )\d{1,2}(?=[A-ZÄÖÜ])", r"\1", text, flags=re.M)
    # Silbentrennung im Fließtext ("o- der") und über Zeilen-/Seitenumbrüche
    text = re.sub(r"(?<=[a-zäöüß])-[ \t]*\n\s*(?=[a-zäöü])", "", text)
    text = re.sub(r"(?<=[a-zäöüß])- (?!(?:und|oder|bzw|sowie|bis)\b)(?=[a-zäöü])", "", text)
    # Satz läuft über einen Seitenumbruch weiter (keine Aufzählung danach)
    text = re.sub(r"(?<=[a-zäöüß,])[ \t]*\n\s*\n\s*(?=[^\s\-(])(?!\d+\.\s)", " ", text)
    # Aufzählungen vereinheitlichen
    text = re.sub(r"^\s*- (\(\d+[a-z]?\))", r"\1", text, flags=re.M)      # "- (3)" -> "(3)"
    text = re.sub(r"^(\s*)- - ", r"\1- ", text, flags=re.M)               # "- - Kinder…"
    text = relevel(text)
    text = re.sub(r"(?<=\S)[ \t]+", " ", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def chunk_paragraphs(body, start_page, abschnitt_default):
    """§§ in einem Textstrom finden und die in INCLUDED_PARAGRAPHS chunken."""
    heads = sorted(list(PARA_RE.finditer(body)) + list(ABSCHNITT_RE.finditer(body)),
                   key=lambda m: m.start())
    abschnitt = abschnitt_default
    for i, h in enumerate(heads):
        if h.re is ABSCHNITT_RE:
            abschnitt = f"{h.group(1)}. {h.group(2).strip()}"
            continue
        num, title = h.group(1), h.group(2).strip()
        if num not in INCLUDED_PARAGRAPHS:
            continue
        raw = body[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(body)]
        _, page = pages_for(body[: h.end()], start_page)
        p_pages, _ = pages_for(raw, page)
        pid = f"hmrl_p{num}"
        par, label = f"§ {num}", f"§ {num} HeilM-RL {title}"
        full = tidy(raw)
        section = f"Erster Teil – {abschnitt}"

        splits = list(ABSATZ_RE.finditer(raw))
        if len(full.split()) < MIN_SPLIT_WORDS or not splits:
            add_chunk(pid, pid, section, par, title, None, label, full, p_pages)
        else:
            intro = raw[: splits[0].start()]
            _, cursor = pages_for(intro, page)
            if tidy(intro):
                add_chunk(f"{pid}_intro", pid, section, par, title, "Einleitung", label,
                          tidy(intro), pages_for(intro, page)[0])
            for j, a in enumerate(splits):
                seg = raw[a.start(): splits[j + 1].start() if j + 1 < len(splits) else len(raw)]
                seg_pages, cursor = pages_for(seg, cursor)
                add_chunk(f"{pid}_a{a.group(1)}", pid, section, par, title, a.group(1),
                          f"{label} – Absatz {a.group(1)}", tidy(seg), seg_pages)
        paragraphs[pid] = {"label": label, "text": full, "pages": p_pages}


# Erster Teil, Abschnitte A-C: von "I. Erster Teil" bis "D. Maßnahmen der Physiotherapie"
p_start = find_page(r"^#+ \*\*I\. Erster Teil")
p_end = find_page(r"^#+ \*\*D\. Maßnahmen der Physiotherapie") - 1
body = stream(p_start, p_end)
chunk_paragraphs(body, p_start, "A. Allgemeine Grundsätze")

# Abschnitt G Ergotherapie (§§ 35-40)
g_start = find_page(r"^#+ \*\*G\. Maßnahmen der Ergotherapie")
g_end = find_page(r"^#+ \*\*H\. Ernährungstherapie") - 1
body = stream(g_start, g_end)
body = body[re.search(r"^#+ \*\*G\. ", body, re.M).start():]
chunk_paragraphs(body, g_start, "G. Maßnahmen der Ergotherapie")

for num in INCLUDED_PARAGRAPHS:
    if f"hmrl_p{num}" not in paragraphs:
        raise RuntimeError(f"§ {num} nicht gefunden")

# Anlage 1 – Nicht verordnungsfähige Heilmittel (eine Seite, ein Chunk)
a1_page = find_page(r"^#+ \*\*Anlage 1 – Nicht verordnungsfähige Heilmittel")
a1_raw = md_pages[a1_page - 1]
a1_head = re.search(r"^#+ \*\*Anlage 1 – ([^*]+?)\s*\*\*\s*$", a1_raw, re.M)
a1_title = a1_head.group(1).strip()
a1_text = tidy(PAGE_NO_RE.sub("", a1_raw[a1_head.end():]))
a1_label = f"Anlage 1 HeilM-RL: {a1_title}"
add_chunk("hmrl_anl1", "hmrl_anl1", "Anlage 1", "Anlage 1", a1_title, None, a1_label,
          a1_text, [a1_page], anlage="1")
paragraphs["hmrl_anl1"] = {"label": a1_label, "text": a1_text, "pages": [a1_page]}


# ===========================================================================
# 2. Tabellenzellen in Text umwandeln
#
# Zellen enthalten harte Zeilenumbrüche des PDF-Satzes. join_lines fügt
# umbrochene Zeilen wieder zusammen und lässt neue Aufzählungspunkte,
# Leitsymptomatiken ("a) …") und Überschriften ("Höchstmenge je VO:") stehen.
# ===========================================================================
CONJ_RE = re.compile(r"(und|oder|bzw|sowie)\b")
OPEN_END_RE = re.compile(r"\b(zur|zum|der|des|dem|den|die|und|oder|mit|von|bei|nach|bis|im|in)$")


def append(prev, line):
    if prev.endswith("-") and prev[-2:-1].isalpha():
        if line[0].islower() and not CONJ_RE.match(line):
            return prev[:-1] + line                      # "Hydroze-" + "phalus"
        return prev + " " + line                         # "Grob-" + "und Feinmotorik"
    return prev + " " + line


def join_lines(cell):
    out: list[str] = []
    for line in (l.strip() for l in cell.split("\n")):
        if not line:
            continue
        line = re.sub(r"^-(?=\S)", "- ", line)           # "-Antrieb" -> "- Antrieb"
        if not out:
            out.append(line)
            continue
        prev = out[-1]
        is_item = prev.startswith("- ")
        new_item = line.startswith("- ") or re.match(r"[a-z]\) ", line)
        if new_item:
            out.append(line)
        elif re.fullmatch(r"z\.\s?B\.( bei)?", line):
            out[-1] = prev + " " + line                  # "a) Schädigung … z.B."
        elif prev.endswith(":"):
            out.append(line)                             # nach Überschrift neue Zeile
        elif (prev.endswith(("-", ",")) or line[0].islower() or line[0] in "([/"
              or prev.count("(") > prev.count(")") or OPEN_END_RE.search(prev)
              or line == "Gruppe"):
            out[-1] = append(prev, line)
        elif not is_item and not re.search(r"[.:]$", prev):
            out[-1] = append(prev, line)                 # Satz im Fließtext läuft weiter
        else:
            out.append(line)
    return out


def norm(s):
    return re.sub(r"[^a-z0-9äöüß]", "", s.lower())


# ===========================================================================
# 3. Heilmittelkatalog Ergotherapie: je Diagnosegruppe ein Chunk
# ===========================================================================
DG_CODE_RE = re.compile(r"^(SB|EN|PS) ?(\d)\b")

found_groups = set()
for page_no in range(kat_start, kat_end + 1):
    for _, rows in TABLES[page_no]:
        data = [r for r in rows if r[0] and DG_CODE_RE.match(r[0].strip())]
        if not data:
            continue
        if len(data) != 1:
            raise RuntimeError(f"S. {page_no}: {len(data)} Datenzeilen, erwartet 1")
        cells = [c for c in data[0] if c]
        if len(cells) != 4:
            raise RuntimeError(f"S. {page_no}: {len(cells)} Spalten, erwartet 4")
        m = DG_CODE_RE.match(cells[0].strip())
        code = m.group(1) + m.group(2)
        if code not in KATALOG_GROUPS:
            continue
        title = KATALOG_GROUPS[code]

        # Spalte 1: Code, Titel (über mehrere Zeilen), dann Beispieldiagnosen
        lines = cells[0].strip().split("\n")[1:]
        acc, i = "", 0
        while i < len(lines) and norm(acc) != norm(title):
            acc += lines[i]
            i += 1
            if len(norm(acc)) > len(norm(title)):
                raise RuntimeError(f"{code}: Titel passt nicht zur Tabelle: {acc!r}")
        if norm(acc) != norm(title):
            raise RuntimeError(f"{code}: Titel nicht gefunden")
        beispiele = join_lines("\n".join(lines[i:]))
        erkrankungen = "Erkrankungen:"
        if beispiele and beispiele[0] == "z.B.":
            erkrankungen = "Erkrankungen, z.B.:"
            beispiele = beispiele[1:]
        leit, heil, mengen = (join_lines(c) for c in cells[1:])

        bereich = KATALOG_BEREICH[code[:2]]
        label = f"Heilmittelkatalog Ergotherapie – {bereich} – Diagnosegruppe {code}: {title}"
        text = "\n".join([
            f"Diagnosegruppe {code}: {title}",
            f"(Heilmittelkatalog Ergotherapie, {bereich})",
            erkrankungen, *beispiele,
            "Leitsymptomatik (Schädigung von Körperfunktionen und -strukturen zum "
            "Zeitpunkt der Diagnosestellung):", *leit,
            "Heilmittel:", *heil,
            "Verordnungsmengen und weitere Hinweise:", *mengen,
        ])
        pid = f"hmrl_kat_{code.lower()}"
        add_chunk(pid, pid, "Zweiter Teil – Heilmittelkatalog – IV. Maßnahmen der Ergotherapie",
                  f"Heilmittelkatalog Ergotherapie {code}", title, None, label, text, [page_no],
                  diagnosegruppe=code)
        paragraphs[pid] = {"label": label, "text": text, "pages": [page_no]}
        found_groups.add(code)

if found_groups != set(KATALOG_GROUPS):
    raise RuntimeError(f"Diagnosegruppen fehlen: {sorted(set(KATALOG_GROUPS) - found_groups)}")


# ===========================================================================
# 4. Anlage 2 – Diagnoseliste langfristiger Heilmittelbedarf
#
# Verbundene Zellen: Mehrere ICD-Codes einer Gruppe stehen in einer Zeile,
# die erste Zeile der Diagnose-Spalte ist dann die Gruppenüberschrift.
# Aufgenommen werden nur Einträge, deren Ergotherapie-Spalte EN oder PS enthält.
# ===========================================================================
a2_title ="Diagnoseliste zum langfristigen Heilmittelbedarf nach § 32 Absatz 1a SGB V"
ICD_RE = re.compile(r"^[A-Z]\d{2}")


def cell_text(cell):
    return " ".join(join_lines(cell or ""))


def split_diagnoses(cell, n_codes):
    """Diagnose-Spalte -> (Gruppenüberschrift, eine Diagnose je Code)."""
    lines = []
    for line in (l.strip() for l in (cell or "").split("\n") if l.strip()):
        if lines and (line[0].islower() or line[0] in "([" or lines[-1].endswith("-")):
            lines[-1] = append(lines[-1], line)           # umbrochene Diagnose
        else:
            lines.append(line)
    if len(lines) == n_codes + 1:
        return lines[0], lines[1:]
    if len(lines) == n_codes:
        return None, lines
    return None, [" ".join(lines)] * n_codes


sections: list[dict] = []   # {"title", "pages", "blocks": [{"heading", "lines"}]}
ergo_col = hint_cols = None
for page_no in range(a2_start, a2_end + 1):
    heads = [(y, t) for y, t in HEADINGS[page_no] if not t.startswith("Anlage")]
    for bbox, rows in TABLES[page_no]:
        # Abschnitt = letzte Überschrift oberhalb der Tabelle (sonst vom Vorgänger)
        above = [t for y, t in sorted(heads) if y < bbox[1]]
        if above and (not sections or sections[-1]["title"] != above[-1]):
            sections.append({"title": above[-1], "pages": [], "blocks": []})
        if not sections:
            raise RuntimeError(f"Anlage 2, S. {page_no}: Tabelle ohne Abschnitt")
        sec = sections[-1]

        for r in rows:
            if "Ergotherapie" in [c.strip() if c else c for c in r]:
                ergo_col = [c.strip() if c else c for c in r].index("Ergotherapie")
                physio = next(i for i, c in enumerate(r) if c and c.startswith("Physio"))
                hint_cols = range(2, physio)
        if ergo_col is None:
            raise RuntimeError(f"Anlage 2, S. {page_no}: Spalte Ergotherapie nicht gefunden")
        prev = None   # (Ergo-Diagnosegruppe, Hinweis) der vorherigen ICD-Zeile
        for r in rows:
            icd = (r[0] or "").strip()
            diag = r[1]
            if not icd and diag and not any((r[i] or "").strip() for i in range(2, len(r))):
                sec["blocks"].append({"heading": cell_text(diag), "lines": []})
                continue
            if not ICD_RE.match(icd) or len(r) <= ergo_col:
                continue
            if r[ergo_col] is None and prev:
                ergo, hint = prev   # Zelle vertikal mit der Zeile darüber verbunden
            else:
                ergo = (r[ergo_col] or "").replace(" ", "")
                hint = " ".join(cell_text(r[i]) for i in hint_cols if i < len(r) and r[i]).strip()
                prev = (ergo, hint)
            if not ANL2_DG_RE.search(ergo):
                continue
            codes = icd.split("\n")
            heading, diags = split_diagnoses(diag, len(codes))
            ergo_parts = ergo.split("\n")
            ergo_parts = ergo_parts if len(ergo_parts) == len(codes) else ["".join(ergo_parts)] * len(codes)
            if heading or not sec["blocks"]:
                sec["blocks"].append({"heading": heading, "lines": []})
            block = sec["blocks"][-1]
            for code, d, e in zip(codes, diags, ergo_parts):
                block["lines"].append(f"- {code} {d} → Diagnosegruppe Ergotherapie: {e}")
            if hint:
                block["lines"].append(f"  Hinweis/Spezifikation: {hint}")
            if page_no not in sec["pages"]:
                sec["pages"].append(page_no)

a2_note = ("(Auszug: nur Diagnosen, denen in der Ergotherapie die Diagnosegruppe EN1–EN3 "
           "oder PS1–PS4 zugeordnet ist.)")
for sec in sections:
    blocks = [b for b in sec["blocks"] if b["lines"]]
    if not blocks:
        continue
    slug = sec["title"].lower().translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))
    pid = "hmrl_anl2_" + re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
    base_label = f"Anlage 2 HeilM-RL: {a2_title} – {sec['title']}"
    # Untergruppen bis ANL2_MAX_WORDS zusammenfassen
    parts: list[list[str]] = [[]]
    for b in blocks:
        lines = ([f"{b['heading']}:"] if b["heading"] else []) + b["lines"]
        if parts[-1] and len(" ".join(parts[-1] + lines).split()) > ANL2_MAX_WORDS:
            parts.append([])
        parts[-1] += lines
    full_parts = []
    for n, part in enumerate(parts, start=1):
        text = "\n".join([f"{a2_title} – {sec['title']}", a2_note, *part])
        cid = pid if len(parts) == 1 else f"{pid}_{n}"
        label = base_label if len(parts) == 1 else f"{base_label} (Teil {n})"
        add_chunk(cid, pid, "Anlage 2", "Anlage 2", a2_title, sec["title"], label, text,
                  sec["pages"], anlage="2")
        full_parts.append("\n".join(part))
    paragraphs[pid] = {"label": base_label,
                       "text": "\n".join([a2_note, *full_parts]), "pages": sec["pages"]}


# ===========================================================================
# 5. Ausgabe
# ===========================================================================
ids = [c["chunk_id"] for c in chunks]
if len(ids) != len(set(ids)):
    raise RuntimeError("Doppelte chunk_ids")

OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(CHUNKS_OUT, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(PARAGRAPHS_OUT, "w", encoding="utf-8") as f:
    json.dump(paragraphs, f, ensure_ascii=False, indent=2)

words = [len(c["text"].split()) for c in chunks]
print(f"{len(chunks)} Chunks, {len(paragraphs)} Paragraphen-Einheiten -> {CHUNKS_OUT}")
print(f"Wörter pro Chunk: min {min(words)}, median {sorted(words)[len(words)//2]}, max {max(words)}")
