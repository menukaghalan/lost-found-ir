"""Two tokenization conditions.

standard   - text goes to Terrier's English tokeniser as-is (only sanitised).
attribute  - Python normalisation (spelling, compounds) + canonical attribute
             tokens appended to the text, e.g.
             "dark laptop bag near CP" ->
             "dark laptop bag near rajiv chowk coldark typebag stnrajivchowk"

Attribute tokens are plain alphanumerics so Terrier's tokeniser keeps them
intact, and are capped at 20 characters (Terrier's default max term length).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
_PAREN = re.compile(r"\([^)]*\)")
MAX_TERM = 20


def sanitise(text: str) -> str:
    """Lowercase and keep only letters/digits. Safe for Terrier's query parser."""
    return " ".join(_WORD.findall((text or "").lower()))


def make_token(prefix: str, value: str) -> str:
    """'stn' + 'yashobhoomidwarkasector25' -> fits in 20 chars via a short hash."""
    slug = "".join(_WORD.findall(value.lower()))
    room = MAX_TERM - len(prefix)
    if len(slug) > room:
        slug = slug[: room - 4] + hashlib.md5(slug.encode()).hexdigest()[:4]
    return prefix + slug


def station_key(name: str) -> str:
    """Canonical station form: drop '(Yellow & Airport Line)' and punctuation."""
    return sanitise(_PAREN.sub(" ", name or ""))


def _phrase_map(groups: dict[str, list[str]]) -> dict[tuple, list[str]]:
    """{'bag': ['backpack', 'laptop bag']} -> {('backpack',): ['bag'], ('laptop','bag'): ['bag']}"""
    out: dict[tuple, list[str]] = {}
    for canon, phrases in groups.items():
        if canon.startswith("_"):
            continue
        for p in phrases:
            out.setdefault(tuple(sanitise(p).split()), []).append(canon)
    return out


def _match_spans(tokens: list[str], table: dict[tuple, list]) -> list[tuple[int, int, list]]:
    """Non-overlapping, longest-first phrase matches as (start, length, value)."""
    if not table:
        return []
    max_n = max(len(k) for k in table)
    hits, i = [], 0
    while i < len(tokens):
        for n in range(min(max_n, len(tokens) - i), 0, -1):
            key = tuple(tokens[i : i + n])
            if key in table:
                hits.append((i, n, table[key]))
                i += n
                break
        else:
            i += 1
    return hits


def _longest_matches(tokens: list[str], table: dict[tuple, list]) -> list:
    return [v for _, _, v in _match_spans(tokens, table)]


class AttributePreprocessor:
    def __init__(self, lexicon: dict, stations: list[str] | None = None,
                 station_lines: dict[str, list[str]] | None = None):
        self.spelling = {k: v for k, v in lexicon.get("spelling", {}).items() if not k.startswith("_")}
        self.compounds = {tuple(k.split()): v.split()
                          for k, v in lexicon.get("compounds", {}).items() if not k.startswith("_")}
        self.types = _phrase_map(lexicon.get("types", {}))
        self.brands = _phrase_map(lexicon.get("brands", {}))
        self.lines = _phrase_map(lexicon.get("lines", {}))
        # colours map a phrase to one or more colour families: "navy" -> ["blue", "dark"]
        self.colours = {tuple(sanitise(k).split()): v
                        for k, v in lexicon.get("colours", {}).items() if not k.startswith("_")}

        aliases = {tuple(sanitise(k).split()): station_key(v)
                   for k, v in lexicon.get("station_aliases", {}).items() if not k.startswith("_")}
        self.stations: dict[tuple, list[str]] = {k: [v] for k, v in aliases.items()}
        for s in stations or []:
            key = station_key(s)
            if key:
                self.stations[tuple(key.split())] = [key]
        self.station_lines = {station_key(k): v for k, v in (station_lines or {}).items()}

    # ---- steps ---------------------------------------------------------
    def normalise(self, text: str) -> list[str]:
        tokens = [self.spelling.get(t, t) for t in sanitise(text).split()]
        merged, i = [], 0
        while i < len(tokens):
            for n in (3, 2):
                key = tuple(tokens[i : i + n])
                if len(key) == n and key in self.compounds:
                    merged.extend(self.compounds[key])
                    i += n
                    break
            else:
                merged.append(tokens[i])
                i += 1
        return merged

    def attributes(self, tokens: list[str]) -> list[str]:
        out: list[str] = []
        rest = list(tokens)
        # Locations first, and remove their words so "red line" is not the colour red
        # and "green park" is not a green item.
        for table, is_station in ((self.stations, True), (self.lines, False)):
            for start, n, canon in _match_spans(rest, table):
                if is_station:
                    key = canon[0]
                    out.append(make_token("stn", key))
                    out += [make_token("line", ln) for ln in self.station_lines.get(key, [])]
                else:
                    out += [make_token("line", c) for c in canon]
                rest[start : start + n] = [""] * n
        for canon in _longest_matches(rest, self.types):
            out += [make_token("type", c) for c in canon]
        for fams in _longest_matches(rest, self.colours):
            out += [make_token("col", f) for f in fams]
        for canon in _longest_matches(rest, self.brands):
            out += [make_token("brand", c) for c in canon]
        return list(dict.fromkeys(out))  # de-duplicate, keep order

    def attribute_set(self, text: str) -> set[str]:
        return set(self.attributes(self.normalise(text)))

    def __call__(self, text: str) -> str:
        tokens = self.normalise(text)
        return " ".join(tokens + self.attributes(tokens))


def load_lexicon(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_station_lines(path) -> dict[str, list[str]]:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open(newline="", encoding="utf-8") as f:
        return {r["station"]: [x.strip().lower() for x in r["lines"].split(";") if x.strip()]
                for r in csv.DictReader(f) if r.get("station")}


def get_preprocessor(kind: str, lexicon_path=None, stations=None, station_lines_path=None):
    """Return a str -> str function for the given tokenization condition."""
    if kind == "standard":
        return sanitise
    if kind == "attribute":
        from . import config
        lex = load_lexicon(lexicon_path or config.LEXICON)
        lines = load_station_lines(station_lines_path or config.STATION_LINES)
        return AttributePreprocessor(lex, stations=stations, station_lines=lines)
    raise ValueError(f"unknown tokenizer: {kind}")
