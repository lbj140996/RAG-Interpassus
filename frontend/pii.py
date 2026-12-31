import re
from dataclasses import dataclass
from functools import lru_cache

SPACY_MODEL = "de_core_news_lg"

# Anzeigename im Frontend und Platzhalter beim Anonymisieren
LABELS = {
    "EMAIL": ("E-Mail-Adresse", "[E-MAIL]"),
    "TELEFON": ("Telefonnummer", "[TELEFON]"),
    "IBAN": ("IBAN", "[IBAN]"),
    "KVNR": ("Krankenversichertennummer", "[VERSICHERTENNR]"),
    "DATUM": ("Datum (evtl. Geburtsdatum)", "[DATUM]"),
    "ADRESSE": ("Adresse", "[ADRESSE]"),
    "NAME": ("Name", "[NAME]"),
    "ORT": ("Ort", "[ORT]"),
}

_UPPER = "A-ZÄÖÜ"
_LOWER = "a-zäöüß"

REGEX_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}"),
    # +49 / 0049 / 0 am Anfang, danach Ziffern mit Leerzeichen, / oder -.
    # Mindestlänge wird in _find_regex über die Ziffernzahl geprüft, damit
    # Positionsnummern (5-stellig) oder "§ 125" nicht als Telefonnummer gelten.
    "TELEFON": re.compile(r"(?<![\w+])(?:(?:\+|00)\d{2}[\s/-]?(?:\(0\)\s?)?|0)\d[\d\s/-]*\d"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b"),
    # Krankenversichertennummer (eGK): 1 Großbuchstabe + 9 Ziffern
    "KVNR": re.compile(r"\b[A-Z]\d{9}\b"),
    "DATUM": re.compile(r"\b\d{1,2}\.\s?\d{1,2}\.\s?(?:19|20)?\d{2}\b"),
    "ADRESSE": re.compile(
        rf"\b[{_UPPER}][{_LOWER}-]*(?:straße|strasse|str\.|weg|allee|platz|gasse|ring|damm|ufer)"
        r"\s+\d{1,4}\s?[a-zA-Z]?\b"
    ),
    # Anrede/Titel + Name, fängt Namen ab, die spaCy übersieht
    "NAME": re.compile(
        rf"\b(?:Frau|Herrn?|Hr\.|Fr\.|Dr\.|Patientin|Patient)\s+"
        rf"((?:Dr\.\s+)?[{_UPPER}][{_LOWER}]+(?:[-\s][{_UPPER}][{_LOWER}]+)?)"
    ),
}
MIN_PHONE_DIGITS = 7

# spaCy-Label -> unser Label. ORG/MISC bewusst nicht: würde ständig
# "GKV-Spitzenverband", "Krankenkasse" usw. markieren, ohne Personenbezug.
SPACY_LABELS = {"PER": "NAME", "LOC": "ORT"}

# Fachbegriffe, die das NER-Modell gern fälschlich als Name/Ort erkennt.
# Bei Bedarf ergänzen (kleingeschrieben).
ALLOWLIST = {
    "ergotherapie", "ergotherapeut", "ergotherapeutin", "heilmittel", "heilmittel-richtlinie",
    "verordnung", "rahmenvertrag", "anlage", "sgb", "sgb v", "gkv", "gkv-spitzenverband",
    "krankenkasse", "telemedizin", "hausbesuch", "deutschland", "bund", "praxis",
    "sohn", "tochter", "mutter", "vater", "ehemann", "ehefrau", "angehörige",
    "tel", "tel.", "fax", "mail", "e-mail", "nr", "nr.",
}


@dataclass
class Finding:
    start: int
    end: int
    text: str
    label: str
    source: str  # "regex" oder "spacy"

    @property
    def description(self):
        return LABELS[self.label][0]

    @property
    def placeholder(self):
        return LABELS[self.label][1]


@lru_cache(maxsize=1)
def load_nlp():
    import spacy
    try:
        # Nur NER wird gebraucht -> Parser/Lemmatizer weglassen, spart Zeit
        return spacy.load(SPACY_MODEL, disable=["parser", "lemmatizer", "morphologizer"])
    except OSError as e:
        raise OSError(f"spaCy-Modell fehlt. Installieren mit: python -m spacy download {SPACY_MODEL}") from e


def _find_regex(text):
    findings = []
    for label, pattern in REGEX_PATTERNS.items():
        for m in pattern.finditer(text):
            # Bei NAME nur den Namen markieren, nicht die Anrede
            group = 1 if pattern.groups else 0
            start, end = m.span(group)
            value = m.group(group).rstrip(" /-")
            end = start + len(value)
            if label == "TELEFON" and sum(c.isdigit() for c in value) < MIN_PHONE_DIGITS:
                continue
            findings.append(Finding(start, end, value, label, "regex"))
    return findings


def _find_spacy(text, nlp):
    findings = []
    for ent in nlp(text).ents:
        label = SPACY_LABELS.get(ent.label_)
        if label is None or ent.text.lower().strip() in ALLOWLIST:
            continue
        findings.append(Finding(ent.start_char, ent.end_char, ent.text, label, "spacy"))
    return findings


def _merge(findings):
    """Überlappende Treffer zusammenfassen. RegEx hat Vorrang (präziseres Label),
    sonst gewinnt der längere Treffer."""
    findings = sorted(findings, key=lambda f: (f.start, f.source != "regex", -(f.end - f.start)))
    merged = []
    for f in findings:
        if merged and f.start < merged[-1].end:
            continue
        merged.append(f)
    return merged


def detect(text, use_spacy=True):
    findings = _find_regex(text)
    if use_spacy:
        findings += _find_spacy(text, load_nlp())
    return _merge(findings)


def anonymize(text, findings):
    """Ersetzt die übergebenen Treffer durch Platzhalter wie [NAME]."""
    for f in sorted(findings, key=lambda f: f.start, reverse=True):
        text = text[:f.start] + f.placeholder + text[f.end:]
    return text


if __name__ == "__main__":
    import sys
    sample = " ".join(sys.argv[1:]) or (
        "Frau Müller (geb. 03.04.1958, A123456789) aus Köln, Hauptstraße 12, "
        "Tel. 0221 / 123 45 67, mail: anna.mueller@example.de – darf ich Position 54102 abrechnen? "
        "Ihr Sohn Peter Schmidt hat angerufen."
    )
    print(sample, "\n")
    found = detect(sample)
    for f in found:
        print(f"{f.label:8} {f.source:5}  {f.text!r}")
    print("\n" + anonymize(sample, found))
