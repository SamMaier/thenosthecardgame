---
name: update-cards
description: >-
  Always use when the user asks to update cards, sync card definitions, or
  "pull from the card sheet" / spreadsheet in The Nos simulator. Covers
  refreshing cards.csv, updating card implementations, UI, Iridium AI, and
  cleaning up dead code.
---

# Update Cards from the Card Sheet

1. **Pull `cards.csv`**: Run `wsl.exe python3 scripts/pull_cards_csv.py --no-implement`, inspect `jj diff cards.csv`, and verify every row matches `CARD_REGISTRY` (titles, tags, costs, Fun).
2. **Card implementations & rules**: Update `thenos/cards/*.py` (plus `thenos/cards/base.py`, `thenos/cards/catalog.py`, `thenos/game.py` if new hooks or renames are needed) to match `cards.csv` and `rules.md`, and update card unit tests in `tests/`.
3. **UI**: Confirm `thenos/ui/cards_meta.py` formats any new wording/tokens cleanly, and update `thenos/ui/session.py` (`projected_today_fun`, `end_day`, card-specific discard/choice prompts, markers) and `tests/test_ui.py` if any changed card affects live UI display or interactions.
4. **Iridium AI & simulators**: Update `thenos/ais/iridium.py` (title sets, `_IRIDIUM_ACQUIRER_GAIN_BY_SLUG`, energy/feature heuristics, packed-spec parity, asleep Suitcase projection) and the shared simulator/search layers it inherits (`carbon.py`, `hydrogen.py`, `osmium.py`, plus `argonbrain.py`/`beryllium.py`), keeping fast paths bit-exact with `Game`. Note to the user that embedded trained weights aren't retrained unless requested.
5. **Clean up dead code**: Delete any now-unused card behaviors, helper functions, `_PF_*` flags, special-case heuristics, stale locals, and obsolete test assertions across cards, AIs, UI, and tests.
6. **Verify**: Run the required WSL checks in `AGENTS.md` (`unittest discover -v`, 32 four-Random games, 8 four-Iridium games) and finish with an adversarial review.
