"""
Three tokenization strategies + the stopword / stemming stages.

StandardTokenizer        : lowercase, split on non-alphanumerics.  (Terrier's default English tokeniser
                           behaves essentially the same way.)
AttributeAwareTokenizer  : domain-specific tokeniser built by examining the lost-and-found reports:
    1. normalises hyphenated / spaced brand & model names   (TI-84, Ray-Ban, Hydro Flask -> one token)
    2. longest-match phrase detection over a small campus lexicon and emits canonical
       attribute tokens alongside the surface words:
           "dark laptop bag" -> dark laptop bag + COLOR_black COLOR_navy TYPE_backpack
           "Waldo Library"   -> waldo library   + LOC_waldo
    3. parses dates in any common format into DATE_yyyymmdd and removes the raw numbers / month names; a date
       written without a year gets the year closest to the report's own date (resolve_date)
    4. corrects single-character typos (edit distance 1) against the lexicon vocabulary
Attribute tokens are upper-case and are never stemmed or stop-worded.

CharNgramTokenizer       : standard words, then each word is broken into boundary-marked character
                           3-grams ("bottel" -> #bo bot ott tte tel el#).  Needs no lexicon and is robust to
                           typos and spelling variants (hydroflask / hydro flask), at the cost of a much
                           larger, noisier index.

NOTE: the lexicon below was written independently of the generator and intentionally does NOT
cover every variant the generator can produce (e.g. "knapsack", "billfold", "TNF", "blk", "brolly",
"parka", "spectacles" are missing), mirroring a real deployment where the lexicon is incomplete.
"""
import re
from datetime import date
from nltk.stem import PorterStemmer

from .campus import BUILDINGS

# ---- stopwords (standard English list, as used by Terrier/SMART, trimmed) ----
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not of off on once
only or other our ours out over own same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were what when where which while who whom
why will with would you your yours yourself yourselves please think around near left lost found last seen
help looks like says was were also its it's i'm
""".split())

_stemmer = PorterStemmer()

# ---- domain lexicon: surface phrase -> list of canonical attribute tokens ----
LEX = {}
def _add(field, canon, phrases):
    for p in phrases:
        LEX.setdefault(p.lower(), []).append(f"{field}_{canon}")

_add("TYPE", "backpack", ["backpack", "book bag", "school bag", "bag", "rucksack", "laptop bag", "bookbag"])
_add("TYPE", "laptop", ["laptop", "macbook", "computer", "notebook computer", "pc", "chromebook"])
_add("TYPE", "phone", ["phone", "iphone", "cell phone", "cellphone", "smartphone", "mobile phone", "mobile", "galaxy"])
_add("TYPE", "water_bottle", ["water bottle", "bottle", "tumbler", "flask", "insulated bottle"])
_add("TYPE", "wallet", ["wallet", "card holder", "purse"])
_add("TYPE", "keys", ["keys", "key", "key ring", "keyring", "car keys", "keychain", "key fob", "set of keys"])
_add("TYPE", "headphones", ["headphones", "airpods", "earbuds", "earphones", "headset", "earbud case", "earbud"])
_add("TYPE", "jacket", ["jacket", "coat", "winter coat", "windbreaker", "rain jacket"])
_add("TYPE", "hoodie", ["hoodie", "sweatshirt", "hooded sweatshirt", "pullover", "sweater"])
_add("TYPE", "umbrella", ["umbrella", "compact umbrella"])
_add("TYPE", "calculator", ["calculator", "graphing calculator", "scientific calculator", "ti84"])
_add("TYPE", "glasses", ["glasses", "eyeglasses", "prescription glasses", "eyewear", "glasses case"])
_add("TYPE", "id_card", ["bronco card", "student id", "id card", "id", "student id card", "id badge"])
_add("TYPE", "notebook", ["notebook", "binder", "folder", "spiral notebook"])
_add("TYPE", "charger", ["charger", "laptop charger", "phone charger", "charging cable", "power adapter", "cable"])
_add("TYPE", "tablet", ["ipad", "tablet"])
_add("TYPE", "watch", ["watch", "smartwatch", "smart watch", "apple watch", "wristwatch", "fitness tracker"])
_add("TYPE", "gloves", ["gloves", "glove", "mittens", "pair of gloves"])

_add("COLOR", "black", ["black", "dark", "dark colored", "jet black"])
_add("COLOR", "navy", ["navy", "navy blue", "dark blue", "dark"])
_add("COLOR", "blue", ["blue", "light blue", "royal blue", "teal", "sky blue"])
_add("COLOR", "gray", ["gray", "grey", "charcoal", "heather gray"])
_add("COLOR", "silver", ["silver", "space gray", "metallic"])
_add("COLOR", "red", ["red", "maroon", "burgundy", "dark red"])
_add("COLOR", "green", ["green", "olive", "forest green", "dark green"])
_add("COLOR", "white", ["white", "off white", "cream", "light colored"])
_add("COLOR", "brown", ["brown", "tan", "khaki", "beige"])
_add("COLOR", "pink", ["pink", "rose", "light pink"])
_add("COLOR", "purple", ["purple", "lavender", "violet"])
_add("COLOR", "yellow", ["yellow", "gold", "mustard"])

_add("BRAND", "northface", ["north face", "the north face", "northface"])
_add("BRAND", "jansport", ["jansport", "jan sport"])
_add("BRAND", "hydroflask", ["hydro flask", "hydroflask"])
_add("BRAND", "ti", ["texas instruments", "ti84", "ti 84", "ti"])
_add("BRAND", "underarmour", ["under armour", "underarmour", "under armor"])
_add("BRAND", "rayban", ["rayban", "ray ban"])
_add("BRAND", "michaelkors", ["michael kors"])
_add("BRAND", "apple", ["apple", "macbook", "iphone", "ipad", "airpods", "apple watch"])
_add("BRAND", "pixel", ["google pixel", "pixel"])
_add("BRAND", "wmu", ["wmu", "broncos", "western michigan", "bronco"])
for b in ["herschel", "nike", "adidas", "dell", "hp", "lenovo", "asus", "samsung", "motorola", "yeti", "stanley",
          "nalgene", "owala", "fossil", "coach", "kate spade", "toyota", "honda", "ford", "chevy", "beats", "sony",
          "bose", "jbl", "columbia", "patagonia", "carhartt", "champion", "totes", "repel", "casio", "warby parker",
          "oakley", "five star", "moleskine", "mead", "anker", "fitbit", "garmin", "amazon fire"]:
    _add("BRAND", b.replace(" ", ""), [b])

for _bid, (_name, _aliases) in BUILDINGS.items():
    _add("LOC", _bid, _aliases)

MAX_PHRASE = max(len(p.split()) for p in LEX)
LEX_WORDS = {w for p in LEX for w in p.split() if len(w) >= 4}
# real English words that are one edit away from a lexicon word must never be "corrected"
# (found by running the corrector over the whole collection: patch->watch, leather->heather, notes->totes)
PROTECTED = {"patch", "leather", "notes", "match", "batch", "catch", "latch", "hatch", "pitch", "weather",
             "feather", "cards", "notebooks", "pocket", "socket", "locket", "rocket", "jackets", "hoods", "blues"}

MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"])}
MONTHS.update({m[:3]: v for m, v in list(MONTHS.items())})
MONTHS["sept"] = 9
WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}

_DATE_NUM = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b")
_DATE_TXT = re.compile(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
                       r"(?:,?\s+(\d{4}))?\b")


def _as_date(ref):
    if ref is None:
        return date.today()
    return date.fromisoformat(ref) if isinstance(ref, str) else ref


def resolve_date(month, day, year=None, ref=None):
    """A date from its parts, or None if it doesn't exist.  A written year is kept (two digits mean 20xx).
    Without one, the year is the one that puts the date closest to `ref`, the date the report was filed or the
    event it describes (default: today), so "12/28" written on 3 Jan 2027 means 28 Dec 2026."""
    try:
        if year is not None:
            return date(year + 2000 if year < 100 else year, month, day)
        ref = _as_date(ref)
        cands = []
        for y in (ref.year - 1, ref.year, ref.year + 1):
            try:
                cands.append(date(y, month, day))
            except ValueError:                       # 29 Feb in a non-leap year
                pass
        return min(cands, key=lambda d: (abs((d - ref).days), d)) if cands else None
    except ValueError:
        return None


def extract_dates(text, ref=None):
    """Return (list of date objects, text with the date expressions removed).
    `ref` (date or ISO string) resolves dates written without a year; see resolve_date."""
    found = []
    def add(d):
        if d is not None:
            found.append(d)
    def num(m):
        add(resolve_date(int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None, ref))
        return " "
    def txt(m):
        add(resolve_date(MONTHS[m.group(1)], int(m.group(2)), int(m.group(3)) if m.group(3) else None, ref))
        return " "
    t = _DATE_NUM.sub(num, text)
    t = _DATE_TXT.sub(txt, t)
    return found, t


def _edit1(a, b):
    """True if a and b differ by one insertion, deletion, substitution or adjacent swap."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    if la > lb:
        a, b = b, a
    for i in range(len(b)):
        if b[:i] + b[i + 1:] == a:
            return True
    return False


class StandardTokenizer:
    name = "standard"
    def tokenize(self, text, ref=None):
        return re.findall(r"[a-z0-9]+", text.lower())


class AttributeAwareTokenizer:
    name = "attribute"

    def __init__(self, spell_correct=True, emit_dates=True):
        self.spell_correct = spell_correct
        self.emit_dates = emit_dates
        self._cache = {}

    def _correct(self, w):
        if not self.spell_correct or len(w) < 5 or w in LEX_WORDS or w in STOPWORDS or w in PROTECTED:
            return w
        if w in self._cache:
            return self._cache[w]
        cand = [v for v in LEX_WORDS if _edit1(w, v)]
        self._cache[w] = cand[0] if len(cand) == 1 else w
        return self._cache[w]

    def tokenize(self, text, ref=None):
        """ref: the report's own date, used to give a year to dates written without one."""
        t = text.lower()
        dates, t = extract_dates(t, ref)
        t = re.sub(r"(?<=[a-z])-(?=[a-z0-9])", "", t)        # ray-ban -> rayban, ti-84 -> ti84, off-white -> offwhite
        t = t.replace("offwhite", "off white").replace("'", "")
        words = [self._correct(w) for w in re.findall(r"[a-z0-9]+", t)]
        words = [w for w in words if w not in WEEKDAYS]
        out, i = [], 0
        while i < len(words):
            for n in range(min(MAX_PHRASE, len(words) - i), 0, -1):    # longest match first
                phrase = " ".join(words[i:i + n])
                if phrase in LEX:
                    out.extend(words[i:i + n])
                    out.extend(LEX[phrase])
                    i += n
                    break
            else:
                out.append(words[i])
                i += 1
        # drop pure numbers left over (room numbers etc. are kept if alphanumeric)
        out = [w for w in out if not w.isdigit()]
        if self.emit_dates:
            out.extend(f"DATE_{d:%Y%m%d}" for d in dates)
        return out

    def dates(self, text, ref=None):
        return extract_dates(text.lower(), ref)[0]


def is_attr(tok):
    return tok[:1].isupper()


def analyse(tokens, stop=False, stem=False):
    """Stopword removal then stemming; attribute tokens pass through untouched."""
    out = []
    for t in tokens:
        if is_attr(t):
            out.append(t)
            continue
        if stop and t in STOPWORDS:
            continue
        out.append(_stemmer.stem(t) if stem else t)
    return out


class CharNgramTokenizer:
    """Word tokens first (so stopwords / stemming still apply), then character n-grams via post()."""
    name = "char3"

    def __init__(self, n=3):
        self.n = n

    def tokenize(self, text, ref=None):
        return re.findall(r"[a-z0-9]+", text.lower())

    def post(self, words):
        out = []
        for w in words:
            m = f"#{w}#"
            if len(m) <= self.n:
                out.append(m)
            else:
                out.extend(m[i:i + self.n] for i in range(len(m) - self.n + 1))
        return out


class AttributeNoDateTokenizer(AttributeAwareTokenizer):
    """Ablation only: identical to the attribute-aware tokenizer (date expressions are still stripped from the
    text) but emits no DATE_yyyymmdd token.  Separates the vocabulary gain from the date-normalisation gain."""
    name = "attribute_nodate"

    def __init__(self):
        super().__init__(emit_dates=False)


TOKENIZERS = {"standard": StandardTokenizer, "char3": CharNgramTokenizer, "attribute": AttributeAwareTokenizer,
              "attribute_nodate": AttributeNoDateTokenizer}

_ATTR = AttributeAwareTokenizer()


def attributes(text, ref=None):
    """Structured view of a free-text report: {'TYPE': {...}, 'COLOR': {...}, 'BRAND': {...}, 'LOC': {...},
    'DATE': [date, ...]}.  Used for soft matching, LTR features and match explanations.
    ref: the report's own date, used to give a year to dates written without one."""
    out = {"TYPE": set(), "COLOR": set(), "BRAND": set(), "LOC": set()}
    for t in _ATTR.tokenize(text, ref):
        if is_attr(t) and not t.startswith("DATE_"):
            field, val = t.split("_", 1)
            out[field].add(val)
    out["DATE"] = extract_dates(text.lower(), ref)[0]
    return out
