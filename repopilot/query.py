"""Shared lexical analysis for source code and natural-language queries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

_WORD = re.compile(r"\w+")
_BOUNDARY = re.compile(r"_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_FILLER = set(
    """
a an and are as at be by can code codebase defined did do does for from get getting
handle how i if in into is it its me my need of on or project repository show
that the this to use uses using what when where which why with would you
""".split()
)
# Match common engineering vocabulary to naming conventions across languages.
_RELATED = {
    "config": "configure configuration settings env default",
    "limit": "max maximum budget",
    "language": "extension parser supported",
    "rank": "ranking score bm25",
    "delete": "remove stale cleanup deleted deletion",
    "stop": "cancel terminate halt termination",
    "repeat": "same repeated duplicate identical stalled",
    "result": "hit outcome",
    "start": "launch run",
    "index": "indexing indexer",
    "investigation": "investigate investigating",
    "store": "stored storage persistence",
    "export": "exported exporting",
    "ignore": "ignored ignores ignoring",
    "search": "retrieve retrieval",
}
_ALIASES = {word: root for root, words in _RELATED.items() for word in words.split()}


@lru_cache(maxsize=16384)
def _parts(word: str) -> tuple[str, ...]:
    result = [word.casefold()]
    for part in _BOUNDARY.split(word):
        part = part.casefold()
        if not part:
            continue
        if part != result[0]:
            result.append(part)
        if len(part) > 3 and part.endswith("s") and not part.endswith(("ss", "us", "is")):
            part = part[:-1]
            result.append(part)
        if part in _ALIASES:
            result.append(_ALIASES[part])
    return tuple(dict.fromkeys(result))


def tokens(text: str) -> list[str]:
    return [token for word in _WORD.findall(text) for token in _parts(word)]


@dataclass(frozen=True)
class SearchQuery:
    terms: tuple[str, ...]
    identifiers: tuple[str, ...]
    wants_tests: bool

    @classmethod
    def parse(cls, text: str) -> SearchQuery:
        words = _WORD.findall(text)
        important = [w for w in words if w.casefold() not in _FILLER] or words
        names = re.findall(r"\x60(\w+)\x60", text)
        names.extend(w for w in important if "_" in w or _BOUNDARY.search(w))
        if len(important) == 1:
            names.extend(important)
        terms = tuple(dict.fromkeys(t for w in important for t in _parts(w)))
        if "config" not in terms and {"limit", "language"}.intersection(terms):
            terms += ("config",)
        return cls(
            terms,
            tuple(dict.fromkeys(names))[:6],
            bool({"test", "fixture", "spec", "pytest", "mock"} & set(terms)),
        )


def is_test_path(path: str) -> bool:
    return bool(
        re.search(
            r"(^|/)((tests?|specs?|fixtures?|__tests__)(/|$)|test_|mock_)|[._](test|spec)\.", path, re.I
        )
    )
