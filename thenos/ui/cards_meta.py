"""Load and format card effect and flavor text from cards.csv."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

_CARDS_CSV_PATH = Path(__file__).resolve().parents[2] / "cards.csv"

_TAG_CARD_LABELS = {
    "BOARDGAME": "Board Game",
    "EXERCISE": "Exercise",
    "FOOD": "Food",
    "INDOORS": "Indoors",
    "ITEM": "Item",
    "OUTDOORS": "Outdoors",
    "RELAX": "Relax",
    "SOCIAL": "Social",
}

_SIMPLE_TOKENS = {
    "(suitcase)": "Suitcase",
    "(trunk)": "Trunk",
    "(card)": "card",
    "(before)": "←",
    "(after)": "→",
    "(cubes)": "[Cubes]",
    "(RELAX)": "[Relax]",
}

_FUN_RUN_RE = re.compile(r"(?:\(fun\))+")
_ENERGY_RUN_RE = re.compile(r"(?:\(energy\))+")
_TAG_CARD_RE = re.compile(r"\(([A-Z]+)_card\)")


@dataclass(frozen=True, slots=True)
class CardMeta:
    effect: str
    raw_effect: str
    flavor: str


def _normalize_title(title: str) -> str:
    decomposed = unicodedata.normalize("NFKD", title)
    stripped = "".join(
        ch for ch in decomposed if not unicodedata.combining(ch)
    )
    return " ".join(stripped.split()).upper()


def format_effect(raw_effect: str) -> str:
    """Convert icon tokens in cards.csv Effect text into readable plain text."""
    if not raw_effect:
        return ""
    text = raw_effect.replace("\r\n", "\n").replace("\r", "\n").strip()

    def _replace_fun(match: re.Match[str]) -> str:
        count = len(match.group(0)) // len("(fun)")
        return f"{count} Fun" if count > 1 else "Fun"

    def _replace_energy(match: re.Match[str]) -> str:
        count = len(match.group(0)) // len("(energy)")
        return f"{count} Energy" if count > 1 else "Energy"

    def _replace_tag_card(match: re.Match[str]) -> str:
        label = _TAG_CARD_LABELS.get(match.group(1), match.group(1).title())
        return f"[{label}]"

    text = _FUN_RUN_RE.sub(_replace_fun, text)
    text = _ENERGY_RUN_RE.sub(_replace_energy, text)
    text = _TAG_CARD_RE.sub(_replace_tag_card, text)
    for token, replacement in _SIMPLE_TOKENS.items():
        text = text.replace(token, replacement)

    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


@lru_cache(maxsize=1)
def _load_csv_by_title() -> dict[str, CardMeta]:
    if not _CARDS_CSV_PATH.is_file():
        return {}
    mapping: dict[str, CardMeta] = {}
    with _CARDS_CSV_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            title = row.get("Title", "")
            raw_effect = row.get("Effect", "").strip()
            flavor = row.get("Flavor text", "").strip()
            mapping[_normalize_title(title)] = CardMeta(
                effect=format_effect(raw_effect),
                raw_effect=raw_effect,
                flavor=flavor,
            )
    return mapping


@lru_cache(maxsize=256)
def get_card_meta(slug: str) -> CardMeta:
    """Return formatted effect/flavor metadata for a registered card slug."""
    from thenos.cards.catalog import CARD_REGISTRY

    defn = CARD_REGISTRY.get(slug)
    if defn is None:
        return CardMeta(effect="", raw_effect="", flavor="")
    by_title = _load_csv_by_title()
    return by_title.get(
        _normalize_title(defn.title),
        CardMeta(effect="", raw_effect="", flavor=""),
    )
