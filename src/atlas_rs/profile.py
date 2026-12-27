"""Describe each column of a catalogue: type, fill rate, cardinality, length and likely role."""
import re

import pandas as pd
from pydantic import BaseModel

ROLES = [  # first match wins; matched on whole words of the column name
    ("sensitive", r"cost|margin|supplier|vendor email|email|phone|password|secret|token|internal|notes?|"
                  r"wholesale|purchase price|address|ssn|iban"),
    ("availability", r"stock|inventory|availability|available|in stock|quantity|qty"),
    ("price", r"price|amount|msrp|sale price"),
    ("image", r"image|img|photo|picture|thumbnail|media"),
    ("url", r"url|link|href|slug|handle"),
    ("code", r"sku|gtin|ean|upc|mpn|isbn|asin|barcode|model number|model no|part number"),
    ("title", r"title|name|product name|label"),
    ("brand", r"brand|manufacturer|maker|vendor"),
    ("category", r"category|categories|type|department|class|collection|genre|taxonomy"),
    ("attribute", r"colou?r|size|material|gender|style|pattern|season|tags?|flavou?r|scent|fit"),
    ("bullets", r"bullets?|bullet points?|features?|highlights|specs?|specifications"),
    ("description", r"description|desc|body|details|summary|about|overview"),
    ("rating", r"rating|stars|reviews?|review count|popularity|sales rank"),
    ("date", r"date|created|updated|created at|updated at|timestamp"),
    ("id", r"id|uuid|key|pk|product id|item id"),
]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.\w+")
STOP = {
    "en": "the and for with from this your that are you", "es": "de la el para con los las una del por",
    "fr": "de la le pour avec les des une et du", "de": "der die das und mit für von ist ein den",
    "it": "di il la per con una del che gli dei", "pt": "de para com uma os das do que em não",
    "ro": "de si cu pentru din este la un sau",
}


class Column(BaseModel):
    name: str
    kind: str  # text, number, boolean, date
    role: str
    fill: float
    distinct: int
    unique_ratio: float
    avg_words: float
    html: bool = False
    samples: list[str] = []


class Profile(BaseModel):
    rows: int
    language: str
    scripts: list[str]
    columns: list[Column]
    duplicate_ids: int = 0

    def by_role(self, *roles):
        return [c for c in self.columns if c.role in roles]


def words_of(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def role_from_name(name):
    w = words_of(name)
    if re.search(rf"\b(?:{ROLES[0][1]})\b", w):  # one private word anywhere is enough
        return "sensitive"
    for role, pattern in ROLES:
        # The end of a name carries its meaning: "product_title" is a title, "title_id" is an id.
        if re.search(rf"(?:^|\s)(?:{pattern})$", w):
            return role
    for role, pattern in ROLES:
        if role in ("price", "code", "image", "bullets") and re.search(rf"\b(?:{pattern})\b", w):
            return role
    return None


def to_text(s):
    """One string per row; lists and dicts are flattened, missing values become empty."""
    def f(v):
        if isinstance(v, (list, tuple, set)):
            return ", ".join(f(x) for x in v)
        if isinstance(v, dict):
            return ", ".join(f"{k}: {f(x)}" for k, x in v.items())
        if v is None or (isinstance(v, float) and v != v) or v is pd.NaT or v is pd.NA:
            return ""
        return str(v)
    return s.map(f)


def describe(df, name):
    s = df[name]
    sample = s.dropna()
    sample = sample.sample(min(5000, len(sample)), random_state=0)
    text = to_text(sample)
    text = text[text.str.strip() != ""]
    fill = float((to_text(s).str.strip() != "").mean())
    distinct = int(to_text(s).nunique())
    kind = "text"
    if len(text):
        lowered = set(text.str.lower().unique()[:50])
        numeric = pd.to_numeric(text, errors="coerce").notna().mean()
        if pd.api.types.is_bool_dtype(s) or lowered <= {"true", "false", "yes", "no"}:
            kind = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "date"
        elif numeric > 0.98:
            kind = "number"
    words = float(text.str.split().str.len().mean()) if len(text) else 0.0
    unique = distinct / max(len(df), 1)
    role = role_from_name(name)
    if kind == "text" and len(text):
        if text.str.contains(EMAIL).mean() > 0.2:
            role = "sensitive"
        elif text.str.match(r"https?://").mean() > 0.8 and role != "image":
            role = "url"
        elif role in ("price", "rating") or role is None:
            role = ("description" if words > 25 else "bullets" if words > 12 else
                    "attribute" if unique < 0.2 else "id" if words <= 1.05 and unique > 0.98 else "text")
    elif role in (None, "title", "description", "bullets"):
        role = {"number": "id" if unique > 0.999 and not pd.api.types.is_float_dtype(s) else "number",
                "date": "date"}.get(kind, "attribute")
    samples = [] if role == "sensitive" else [t[:80] for t in text.head(3)]
    return Column(name=name, kind=kind, role=role, fill=round(fill, 4), distinct=distinct,
                  unique_ratio=round(unique, 4), avg_words=round(words, 1), samples=samples,
                  html=bool(len(text) and text.str.contains(r"<(?:p|br|li|div|b|ul)\b", case=False).mean() > 0.05))


def language(texts):
    joined = " ".join(texts)[:400_000]
    letters = [c for c in joined if c.isalpha()]
    n = max(len(letters), 1)
    share = {
        "latin": sum(c < "\u0250" for c in letters) / n,
        "cyrillic": sum("\u0400" <= c <= "\u04ff" for c in letters) / n,
        "arabic": sum("\u0600" <= c <= "\u06ff" for c in letters) / n,
        "cjk": sum("\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" for c in letters) / n,
    }
    scripts = [k for k, v in share.items() if v > 0.05] or ["other"]
    tokens = re.findall(r"\w+", joined.lower())
    hits = {k: sum(t in set(v.split()) for t in tokens) for k, v in STOP.items()}
    best = max(hits, key=hits.get)
    if scripts != ["latin"]:
        return "mixed" if len(scripts) > 1 else scripts[0], scripts
    return (best if hits[best] > 0.01 * len(tokens) else "unknown"), scripts


def profile(df):
    cols = [describe(df, c) for c in df.columns]
    text = [c for c in cols if c.role in ("title", "description", "bullets", "text")]
    sample = df.sample(min(2000, len(df)), random_state=0)
    lang, scripts = language([t for c in text for t in to_text(sample[c.name])])
    ids = [c for c in cols if c.role in ("id", "code")]
    dup = 0
    if ids:
        best = max(ids, key=lambda c: c.unique_ratio)
        dup = int(df[best.name].duplicated().sum())
    return Profile(rows=len(df), language=lang, scripts=scripts, columns=cols, duplicate_ids=dup)
