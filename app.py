"""Prototyp-Frontend für das RAG-System zum Rahmenvertrag Ergotherapie.

Start (aus dem Projektordner):
    streamlit run app.py

Ablauf einer Frage:
1. Lokale PII-Prüfung (RegEx + spaCy), bevor irgendetwas an Gemini geht.
2. Bei Treffern: Stellen anzeigen, Nutzer bestätigt pro Stelle, ob sie personenbezogen ist.
   Bestätigte Stellen werden durch Platzhalter ersetzt ([NAME], [DATUM], ...).
3. Retrieval + Antwort, Logging in logs/frontend.sqlite3, Bewertung per Daumen + Kommentar.
"""

import html
import time
import uuid

import streamlit as st

from frontend import pii, store
from rag.config import GEMINI_MODEL, K_RETRIEVALS

st.set_page_config(page_title="Rahmenvertrag Ergotherapie – Fragen", page_icon="📄")

PRIVACY_NOTE = (
    "**Datenschutzhinweis:** Ihre Frage wird an einen externen KI-Dienst (Google Gemini) "
    "übermittelt. Geben Sie keine Patientendaten ein – also keine Namen, Geburtsdaten, "
    "Adressen, Telefonnummern oder Versichertennummern. Die automatische Prüfung hilft, "
    "erkennt aber nicht alle personenbezogenen Daten."
)


# ---------------------------------------------------------------------------
# Ressourcen (einmal pro Server-Prozess laden, nicht bei jedem Rerun)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Lade Suchindex …")
def load_rag():
    # rag.answer erzeugt beim Import Searcher (Index aus data/, Embeddings über Gemini) und Gemini-Client
    from rag import answer as rag_answer
    return rag_answer


@st.cache_resource(show_spinner="Lade Datenschutz-Prüfung (spaCy) …")
def load_nlp():
    return pii.load_nlp()


# ---------------------------------------------------------------------------
# Zustand
# ---------------------------------------------------------------------------

ss = st.session_state
ss.setdefault("session_id", uuid.uuid4().hex)
ss.setdefault("history", [])   # Liste von dicts: id, question, response, chunks, error
ss.setdefault("pending", None)  # Frage mit PII-Treffern, wartet auf Bestätigung


def run_question(question, found=(), redacted=()):
    rag = load_rag()
    start = time.perf_counter()
    chunks, response, error = [], None, None
    try:
        with st.spinner("Suche im Rahmenvertrag und formuliere Antwort …"):
            chunks, response = rag.answer(question, rag.searcher, rag.client, K_RETRIEVALS)
    except Exception as e:  # API-Fehler, Rate-Limit, Netzwerk …
        error = f"{type(e).__name__}: {e}"
    interaction_id = store.log_interaction(
        session_id=ss.session_id,
        question=question,
        response=response,
        chunk_ids=[c["chunk_id"] for c in chunks],
        model=GEMINI_MODEL,
        k=K_RETRIEVALS,
        latency_s=time.perf_counter() - start,
        pii_found=found,
        pii_redacted=redacted,
        error=error,
    )
    ss.history.append({"id": interaction_id, "question": question,
                       "response": response, "chunks": chunks, "error": error})


def highlight(text, findings):
    """Text als HTML mit markierten Treffern (escaped, damit Nutzereingaben kein HTML erzeugen)."""
    parts, pos = [], 0
    for f in sorted(findings, key=lambda f: f.start):
        parts.append(html.escape(text[pos:f.start]))
        parts.append(
            f'<mark style="background:#ffd54f;color:#000;padding:0 2px;border-radius:3px" '
            f'title="{html.escape(f.description)}">{html.escape(f.text)}</mark>'
        )
        pos = f.end
    parts.append(html.escape(text[pos:]))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Callbacks für die Bewertung
# ---------------------------------------------------------------------------

def on_rating(interaction_id):
    value = ss.get(f"rating_{interaction_id}")
    if value is not None:  # st.feedback: 1 = 👍, 0 = 👎
        store.save_rating(interaction_id, rating=value)


def on_comment(interaction_id):
    comment = ss.get(f"comment_{interaction_id}", "").strip()
    if comment:
        store.save_rating(interaction_id, comment=comment)


# ---------------------------------------------------------------------------
# Seitenleiste
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Info")
    st.markdown(
        "Beantwortet Fragen zum **Rahmenvertrag Ergotherapie**, **Heilmittelrichtlinie** und **Vertrag zu Blankoverordnungen**."
    )
    st.info(PRIVACY_NOTE)
    s = store.stats()
    st.caption(f"Bisher {s['total']} Fragen · 👍 {s['positive']} · 👎 {s['negative']}")
    if st.button("Neue Unterhaltung"):
        ss.history, ss.pending = [], None
        st.rerun()

st.title("Fragen zu den Rahmenverträgen")


# ---------------------------------------------------------------------------
# Verlauf mit Bewertung
# ---------------------------------------------------------------------------

for item in ss.history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        if item["error"]:
            st.error(f"Die Antwort konnte nicht erzeugt werden.\n\n`{item['error']}`")
            continue
        st.markdown(item["response"])
        with st.expander("Verwendete Vertragsauszüge"):
            for c in item["chunks"]:
                st.markdown(f"**[{c['chunk_id']}]** – {c['doc_short']}")
                st.caption(c["text"])
        iid = item["id"]
        st.caption("War die Antwort hilfreich?")
        st.feedback("thumbs", key=f"rating_{iid}", on_change=on_rating, args=(iid,))
        st.text_input(
            "Kommentar (optional, z. B. was fehlt oder falsch ist)",
            key=f"comment_{iid}", on_change=on_comment, args=(iid,),
            placeholder="Enter zum Speichern – bitte keine Patientendaten",
        )


# ---------------------------------------------------------------------------
# PII-Prüfung: Bestätigung durch den Nutzer
# ---------------------------------------------------------------------------

if ss.pending:
    text, findings = ss.pending["text"], ss.pending["findings"]
    with st.container(border=True):
        st.warning(
            "⚠️ **Mögliche personenbezogene Daten erkannt.** "
            "Patientendaten dürfen die Einrichtung nicht verlassen. "
            "Bitte prüfen Sie die markierten Stellen, bevor die Frage gesendet wird."
        )
        st.markdown(highlight(text, findings), unsafe_allow_html=True)
        st.markdown(
            "**Handelt es sich bei diesen Stellen um personenbezogene Daten** "
            "(z. B. Name, Geburtsdatum oder Kontaktdaten einer Person)? "
            "Angehakte Stellen werden vor dem Senden durch Platzhalter ersetzt."
        )
        confirmed = []
        for i, f in enumerate(findings):
            if st.checkbox(f"„{f.text}“ – {f.description}", value=True, key=f"pii_{ss.pending['key']}_{i}"):
                confirmed.append(f)

        to_send = pii.anonymize(text, confirmed)
        st.markdown("**Wird so gesendet:**")
        st.code(to_send, language=None, wrap_lines=True)
        if len(confirmed) < len(findings):
            st.caption("Nicht angehakte Stellen werden unverändert übermittelt.")

        col_send, col_cancel = st.columns(2)
        if col_send.button("Senden", type="primary", use_container_width=True):
            ss.pending = None
            run_question(to_send, found=findings, redacted=confirmed)
            st.rerun()
        if col_cancel.button("Abbrechen und Frage ändern", use_container_width=True):
            ss.pending = None
            st.rerun()


# ---------------------------------------------------------------------------
# Eingabe
# ---------------------------------------------------------------------------

question = st.chat_input("Ihre Frage zum Rahmenvertrag …")
st.caption("Bitte keine Patientendaten eingeben – die Frage wird an Google Gemini übermittelt.")

if question and question.strip():
    question = question.strip()
    load_nlp()  # Spinner beim ersten Laden
    findings = pii.detect(question)
    if findings:
        # Eigener Key je Frage, damit Checkbox-Zustände nicht von einer früheren Frage übernommen werden
        ss.pending = {"text": question, "findings": findings, "key": uuid.uuid4().hex[:8]}
    else:
        ss.pending = None
        run_question(question)
    st.rerun()
