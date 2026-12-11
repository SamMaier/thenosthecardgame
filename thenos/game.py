"""Rules engine for a complete headless game."""

from __future__ import annotations

import copy
import random
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from thenos.ais import PlayerAI, RandomAI
from thenos.cards.base import CardDefinition, CardInstance
from thenos.cards.catalog import create_default_deck
from thenos.characters import CHARACTERS
from thenos.models import GameStats, PlayerState
from thenos.daily_conditions import DAILY_CONDITIONS, DailyCondition


PLAYER_COUNT = 4
DAYS_PER_GAME = 6
STARTING_HAND_SIZE = 3
DAILY_ENERGY = 7
SUITCASE_SIZE = 4
DAILY_PICKS = 3


class DeckExhaustedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class GameResult:
    scores: tuple[int, ...]
    win_shares: tuple[float, ...]
    days_played: int


def fractional_wins(scores: Sequence[int]) -> tuple[float, ...]:
    """Award one win divided evenly among all highest-scoring players."""
    if not scores:
        return ()
    high_score = max(scores)
    winner_count = sum(score == high_score for score in scores)
    share = 1.0 / winner_count
    return tuple(share if score == high_score else 0.0 for score in scores)


class Game:
    _fun_at_start_of_day: tuple[int, ...] | None = None
    _fun_scored_today: tuple[int, ...] | None = None
    _end_day_played_tags: tuple[tuple[frozenset[str], ...], ...] | None = None
    _end_day_hand_empty: tuple[bool, ...] | None = None
    _scored_card_fun: dict[int, int] | None = None

    def __init__(
        self,
        deck: list[CardInstance],
        ais: Sequence[PlayerAI],
        rng: random.Random | None = None,
        *,
        daily_conditions: bool = False,
        characters: bool = False,
    ) -> None:
        if len(ais) != PLAYER_COUNT:
            raise ValueError(f"The Nos requires exactly {PLAYER_COUNT} AIs")
        self.rng = rng or random.Random()
        self.daily_conditions = daily_conditions
        self.characters = characters
        self.daily_condition: DailyCondition | None = None
        self._condition_deck = list(DAILY_CONDITIONS) if daily_conditions else []
        self.revealed_conditions: list[DailyCondition] = []
        self._condition_knowledge: list[tuple[DailyCondition | None, ...]] = [() for _ in range(PLAYER_COUNT)]
        self.ais = list(ais)
        self.players = [PlayerState(f"Player {i + 1}") for i in range(PLAYER_COUNT)]
        self.trunk = list(deck)
        self.discard: list[CardInstance] = []
        self.suitcase: list[CardInstance] = []
        self.stats = GameStats()
        self.day = 0
        self.starting_player = 0
        self._is_setup = False
        self._fun_at_start_of_scoring: tuple[int, ...] | None = None
        self._fun_at_start_of_day = None
        self._fun_scored_today = None
        self._end_day_played_tags = None
        self._end_day_hand_empty = None
        self._scored_card_fun = None

    def copy_for_simulation(self) -> Game:
        """Return an exact, independent copy optimized for AI search.

        Generic ``copy.deepcopy`` spends most of its time rediscovering the
        shape of the same slotted game objects at every search node.  Search
        policies need the same isolation guarantees, but the engine already
        knows which objects are mutable and which card definitions are safe to
        share.  Build that graph directly while preserving marker references
        between physical card copies.
        """
        simulation = object.__new__(type(self))

        simulation.rng = random.Random()
        simulation.rng.setstate(self.rng.getstate())

        def clone_ai(ai: PlayerAI) -> PlayerAI:
            attributes = getattr(ai, "__dict__", None)
            if (
                attributes is None
                or "rng" not in attributes
                or not isinstance(attributes["rng"], random.Random)
            ):
                return copy.deepcopy(ai)
            cloned_ai = object.__new__(type(ai))
            cloned_attributes = {
                name: copy.deepcopy(value)
                for name, value in attributes.items()
                if name != "rng"
            }
            cloned_rng = random.Random()
            cloned_rng.setstate(attributes["rng"].getstate())
            cloned_attributes["rng"] = cloned_rng
            cloned_ai.__dict__.update(cloned_attributes)
            return cloned_ai

        simulation.ais = [clone_ai(ai) for ai in self.ais]

        players_cards = [
            card
            for player in self.players
            for zone in (
                player.hand,
                player.played_today,
                player.tomorrow_cards,
            )
            for card in zone
        ]
        all_cards = [
            *self.trunk,
            *self.discard,
            *self.suitcase,
            *players_cards,
        ]
        card_copies: dict[int, CardInstance] = {}
        memo: dict[int, object] = {}
        for card in all_cards:
            identity = id(card)
            if identity in card_copies:
                continue
            cloned = CardInstance(
                card.instance_id,
                card.definition,
                card.is_tomorrow,
            )
            card_copies[identity] = cloned
            memo[identity] = cloned
        copied_markers: set[int] = set()
        for card in all_cards:
            identity = id(card)
            if identity in copied_markers:
                continue
            cloned = card_copies[id(card)]
            cloned.markers = (
                copy.deepcopy(card.markers, memo) if card.markers else {}
            )
            copied_markers.add(identity)

        def clone_zone(cards: Sequence[CardInstance]) -> list[CardInstance]:
            return [card_copies[id(card)] for card in cards]

        simulation.players = [
            PlayerState(
                name=player.name,
                character=player.character,
                hand=clone_zone(player.hand),
                played_today=clone_zone(player.played_today),
                tomorrow_cards=clone_zone(player.tomorrow_cards),
                energy=player.energy,
                fun=player.fun,
                asleep=player.asleep,
                skipped_turns=player.skipped_turns,
                picked_cards=player.picked_cards.copy(),
                acquired_cards=player.acquired_cards.copy(),
            )
            for player in self.players
        ]
        simulation.trunk = clone_zone(self.trunk)
        simulation.discard = clone_zone(self.discard)
        simulation.suitcase = clone_zone(self.suitcase)
        simulation.stats = GameStats(
            condition_days=self.stats.condition_days.copy(),
            condition_fun=self.stats.condition_fun.copy(),
            free_pick_offers=self.stats.free_pick_offers.copy(),
            free_picks=self.stats.free_picks.copy(),
            first_seen_by_player=tuple(
                counter.copy() for counter in self.stats.first_seen_by_player
            ),
            seen_suitcase_ids=self.stats.seen_suitcase_ids.copy(),
            suitcase_offers=self.stats.suitcase_offers.copy(),
            suitcase_picks=self.stats.suitcase_picks.copy(),
            card_acquisitions=self.stats.card_acquisitions.copy(),
            card_plays=self.stats.card_plays.copy(),
            card_plays_without_acquisition=(
                self.stats.card_plays_without_acquisition.copy()
            ),
        )
        simulation.day = self.day
        simulation.daily_conditions = self.daily_conditions
        simulation.characters = self.characters
        simulation.daily_condition = self.daily_condition
        simulation._condition_deck = self._condition_deck.copy()
        simulation.revealed_conditions = self.revealed_conditions.copy()
        simulation._condition_knowledge = self._condition_knowledge.copy()
        simulation.starting_player = self.starting_player
        simulation._is_setup = self._is_setup
        simulation._fun_at_start_of_scoring = self._fun_at_start_of_scoring
        simulation._fun_at_start_of_day = self._fun_at_start_of_day
        simulation._fun_scored_today = self._fun_scored_today
        simulation._end_day_played_tags = self._end_day_played_tags
        simulation._end_day_hand_empty = self._end_day_hand_empty
        simulation._scored_card_fun = (
            {
                id(card_copies[cid]): val
                for cid, val in self._scored_card_fun.items()
                if cid in card_copies
            }
            if self._scored_card_fun is not None
            else None
        )
        return simulation

    @classmethod
    def default(
        cls,
        seed: int | None = None,
        *,
        daily_conditions: bool = False,
        characters: bool = False,
    ) -> Game:
        rng = random.Random(seed)
        ais = [
            RandomAI(random.Random(rng.getrandbits(64)))
            for _ in range(PLAYER_COUNT)
        ]
        return cls(
            create_default_deck(daily_conditions=daily_conditions),
            ais,
            rng,
            daily_conditions=daily_conditions,
            characters=characters,
        )

    def setup(self) -> None:
        if self._is_setup:
            raise RuntimeError("Game is already set up")
        assigned = (
            self.rng.sample(CHARACTERS, PLAYER_COUNT)
            if self.characters
            else [None] * PLAYER_COUNT
        )
        starting_hand_sizes = [
            STARTING_HAND_SIZE
            + (character.starting_hand_delta if character else 0)
            for character in assigned
        ]
        minimum_size = sum(starting_hand_sizes) + SUITCASE_SIZE
        if len(self.trunk) < minimum_size:
            raise ValueError(f"Deck needs at least {minimum_size} cards")
        if self.characters:
            for player, character in zip(self.players, assigned, strict=True):
                player.character = character
        self.rng.shuffle(self.trunk)
        for card_number in range(max(starting_hand_sizes)):
            for player_index, hand_size in enumerate(starting_hand_sizes):
                if card_number < hand_size:
                    self.give_card(player_index, self._draw_from_trunk())
        for _ in range(SUITCASE_SIZE):
            self.suitcase.append(self._draw_from_trunk())
        self._is_setup = True
        if self.daily_conditions:
            self.rng.shuffle(self._condition_deck)

    def _draw_from_trunk(self) -> CardInstance:
        if not self.trunk:
            if not self.discard:
                raise DeckExhaustedError("Both the Trunk and discard pile are empty")
            self.trunk = self.discard
            self.discard = []
            self.rng.shuffle(self.trunk)
        return self.trunk.pop()

    def reveal_from_trunk(self, count: int) -> list[CardInstance]:
        """Remove and return ``count`` cards from the top of the Trunk."""
        if count < 0:
            raise ValueError("Cannot reveal a negative number of cards")
        return [self._draw_from_trunk() for _ in range(count)]

    def draw_from_trunk(
        self,
        player_index: int,
        count: int,
    ) -> list[CardInstance]:
        """Draw cards for a player and resolve visible pick-or-draw reactions."""
        cards = self.reveal_from_trunk(count)
        for card in cards:
            self.record_card_pick_or_draw(player_index, card)
        return cards

    def return_cards_to_trunk_top(
        self,
        player_index: int,
        cards: Sequence[CardInstance],
    ) -> list[CardInstance]:
        """Let an AI order cards and return them to the top of the Trunk.

        AI order indices are interpreted top to bottom. Internally the Trunk's
        top is the end of the list, so cards are appended in reverse order.
        """
        cards = tuple(cards)
        if not cards:
            return []
        order = tuple(
            self.ais[player_index].order_cards_for_trunk(
                self, player_index, cards
            )
        )
        if sorted(order) != list(range(len(cards))):
            raise ValueError(
                "AI must return every Trunk-order index exactly once"
            )
        ordered_cards = [cards[index] for index in order]
        self.trunk.extend(reversed(ordered_cards))
        return ordered_cards

    def discard_card(self, card: CardInstance) -> None:
        """Discard one card and clear state that must not survive recycling."""
        card.is_tomorrow = False
        card.markers.clear()
        self.discard.append(card)

    def player_order(self) -> list[int]:
        return [
            (self.starting_player + offset) % PLAYER_COUNT
            for offset in range(PLAYER_COUNT)
        ]

    def _capture_day_start_fun(self) -> None:
        if self._fun_at_start_of_day is None:
            self._fun_at_start_of_day = tuple(
                player.fun for player in self.players
            )

    def start_day(self) -> None:
        self._fun_at_start_of_day = tuple(
            player.fun for player in self.players
        )
        self._fun_scored_today = None
        self._end_day_played_tags = None
        self._end_day_hand_empty = None
        self._scored_card_fun = None
        if self.daily_conditions:
            self.daily_condition = self._condition_deck.pop()
            self.revealed_conditions.append(self.daily_condition)
            self._condition_knowledge = [known[1:] for known in self._condition_knowledge]
        for player_index, player in enumerate(self.players):
            player.energy = self.starting_energy(player_index)
            if player.character is not None:
                player.fun += player.character.daily_fun_delta
            player.asleep = False
            player.skipped_turns = 0
            for card in player.tomorrow_cards:
                card.effective_behavior.on_start_day(self, player, card)
            if player.energy < 0:
                player.energy = 0

    def known_daily_conditions(self, player_index: int) -> tuple[DailyCondition | None, ...]:
        """Return only this player's privately known upcoming positions."""
        return self._condition_knowledge[player_index]

    def arrange_daily_conditions(self, player_index: int) -> None:
        if not self.daily_conditions or not self._condition_deck:
            return
        count = min(3, len(self._condition_deck))
        cards = tuple(reversed(self._condition_deck[-count:]))
        order = tuple(self.ais[player_index].order_daily_conditions(self, player_index, cards))
        if sorted(order) != list(range(count)):
            raise ValueError("AI must order every revealed Daily Condition exactly once")
        arranged = tuple(cards[index] for index in order)
        self._condition_deck[-count:] = reversed(arranged)
        # Another player's private reorder makes these positions unknown.
        self._condition_knowledge = [
            (arranged if index == player_index else (None,) * count) + known[count:]
            for index, known in enumerate(self._condition_knowledge)
        ]

    def sample_daily_conditions(self, player_index: int, rng: random.Random) -> None:
        """Replace hidden condition order on a planning copy using public data."""
        if not self.daily_conditions:
            return
        known = self.known_daily_conditions(player_index)
        remaining = [card for card in DAILY_CONDITIONS if card not in self.revealed_conditions and card not in known]
        rng.shuffle(remaining)
        top = [known[i] if i < len(known) and known[i] is not None else remaining.pop()
               for i in range(len(DAILY_CONDITIONS) - len(self.revealed_conditions))]
        self._condition_deck = list(reversed(top))
        self._condition_knowledge = [known if i == player_index else () for i in range(PLAYER_COUNT)]

    def prepare_condition_forecast(self, player_index: int) -> int:
        """Use a known next condition, otherwise a neutral future estimate."""
        known = self.known_daily_conditions(player_index)
        self.daily_condition = known[0] if known else None
        return self.starting_energy(player_index)

    def starting_energy(
        self,
        player_index: int,
        condition: DailyCondition | None = None,
    ) -> int:
        """Return a player's Energy before visible Tomorrow effects."""
        if condition is None:
            condition = self.daily_condition
        character = self.players[player_index].character
        return (
            DAILY_ENERGY
            + (condition.starting_energy_delta if condition else 0)
            + (character.daily_energy_delta if character else 0)
        )

    def gain_energy(
        self,
        player: PlayerState,
        amount: int,
        source: CardInstance | None = None,
    ) -> None:
        """Give Energy and remember the card that gave it, when applicable."""
        if amount > 0 and not all(
            card.effective_behavior.allows_energy_gain(
                self, player, card, source
            )
            for card in player.played_today
        ):
            return
        player.energy += amount
        if amount > 0 and source is not None:
            source.markers["_gave_energy"] = True

    def skip_next_turn(self, player: PlayerState) -> None:
        """Queue one skipped playing-phase turn for ``player``."""
        player.skipped_turns += 1

    def go_to_bed(self, player_index: int) -> None:
        """End a player's remaining turns in the current playing phase."""
        self.players[player_index].asleep = True

    def next_starting_player(self) -> int:
        """Return the player with the fewest cards in hand.

        Ties go to the first player clockwise starting from the current
        ``starting_player`` (Player 1 on Day 1).
        """
        return min(
            self.player_order(),
            key=lambda index: len(self.players[index].hand),
        )

    def draw_phase(self) -> None:
        self.starting_player = self.next_starting_player()
        for _ in range(DAILY_PICKS):
            for player_index in self.player_order():
                uses_extra_pick = self._uses_extra_suitcase_pick(player_index)
                if uses_extra_pick:
                    self.players[player_index].energy -= 1
                picks = 2 if uses_extra_pick else 1
                for _ in range(picks):
                    self.pick_from_suitcase(player_index)

    def _uses_extra_suitcase_pick(self, player_index: int) -> bool:
        player = self.players[player_index]
        if player.energy < 1:
            return False
        if not any(
            card.effective_behavior.allows_extra_suitcase_pick(
                self, player, card
            )
            for card in player.tomorrow_cards
        ):
            return False
        chooser = getattr(self.ais[player_index], "choose_extra_suitcase_pick", None)
        return chooser is not None and chooser(
            self, player_index, tuple(self.suitcase)
        )

    def pick_from_suitcase(self, player_index: int) -> CardInstance:
        offered_cards = tuple(self.suitcase)
        choice = self.ais[player_index].choose_suitcase_card(
            self, player_index, offered_cards
        )
        if choice < 0 or choice >= len(offered_cards):
            raise ValueError(f"AI returned invalid Suitcase index: {choice}")

        # A free-pick opportunity assigns one observation to every visible
        # physical card: 1.0 to the selected card and 0.0 to the others.
        # Bulk and restricted card effects call ``pick_suitcase_cards``
        # directly, so they intentionally do not enter this metric.
        seen_ids = self.stats.seen_suitcase_ids
        first_seen = self.stats.first_seen_by_player[player_index]
        for card in offered_cards:
            if card.instance_id not in seen_ids:
                first_seen[card.title] += 1
                seen_ids.add(card.instance_id)
        self.stats.free_pick_offers.update(card.title for card in offered_cards)
        self.stats.free_picks[offered_cards[choice].title] += 1
        return self.pick_suitcase_cards(player_index, (offered_cards[choice],))[0]

    def pick_suitcase_cards(
        self,
        player_index: int,
        cards: Sequence[CardInstance],
    ) -> list[CardInstance]:
        """Take specified physical Suitcase cards and refill their slots.

        ``cards`` must be a distinct subset of the currently visible cards.
        Refilling happens after each card is taken, so replacement cards are
        not included in the requested set.
        """
        if len({id(card) for card in cards}) != len(cards):
            raise ValueError("Cannot pick the same Suitcase card more than once")
        if any(card not in self.suitcase for card in cards):
            raise ValueError(
                "Every picked card must be currently visible in the Suitcase"
            )

        # Each physical card shown is one offer, including duplicate titles.
        self.stats.suitcase_offers.update(card.title for card in self.suitcase)
        picked_cards: list[CardInstance] = []
        for target in cards:
            choice = self.suitcase.index(target)
            card = self.suitcase.pop(choice)
            card.markers.clear()
            player = self.players[player_index]
            self.give_card(player_index, card)
            self.record_card_pick_or_draw(player_index, card)
            player.picked_cards[card.title] += 1
            self.stats.suitcase_picks[card.title] += 1
            # Refill the emptied spot immediately, as required by the rules.
            self.suitcase.insert(choice, self._draw_from_trunk())
            picked_cards.append(card)
        return picked_cards

    def acquire_suitcase_cards(
        self,
        player_index: int,
        cards: Sequence[CardInstance],
        *,
        track_acquisition: bool = True,
    ) -> list[CardInstance]:
        """Move specified Suitcase cards to a hand without counting picks."""
        if len({id(card) for card in cards}) != len(cards):
            raise ValueError("Cannot acquire the same Suitcase card more than once")
        if any(card not in self.suitcase for card in cards):
            raise ValueError(
                "Every acquired card must be currently visible in the Suitcase"
            )

        acquired_cards: list[CardInstance] = []
        for target in cards:
            choice = self.suitcase.index(target)
            card = self.suitcase.pop(choice)
            card.markers.clear()
            if track_acquisition:
                self.give_card(player_index, card)
            else:
                self.players[player_index].hand.append(card)
            self.suitcase.insert(choice, self._draw_from_trunk())
            acquired_cards.append(card)
        return acquired_cards

    def choose_suitcase_target(self, player_index: int) -> CardInstance:
        """Choose a physical Suitcase card without taking or discarding it."""
        if not self.suitcase:
            raise ValueError("Cannot choose a target from an empty Suitcase")
        choice = self.ais[player_index].choose_suitcase_target(
            self, player_index, tuple(self.suitcase)
        )
        if choice < 0 or choice >= len(self.suitcase):
            raise ValueError(f"AI returned invalid Suitcase target index: {choice}")
        return self.suitcase[choice]

    def unpack(self, player_index: int, fun_delta: int = -1) -> None:
        """Discard and refill the Suitcase, applying the action's Fun change.

        The standard action passes the default ``-1``. Card effects that alter
        the reward can pass their printed value instead.
        """
        self._capture_day_start_fun()
        self.players[player_index].fun += fun_delta
        old_suitcase = self.suitcase
        self.suitcase = []
        for card in old_suitcase:
            self.discard_card(card)
        for _ in range(SUITCASE_SIZE):
            self.suitcase.append(self._draw_from_trunk())

    def give_card(self, player_index: int, card: CardInstance) -> None:
        """Put a card in a hand and record ownership for balance statistics.

        Card effects that acquire cards from any zone should use this method.
        """
        player = self.players[player_index]
        player.hand.append(card)
        self.stats.seen_suitcase_ids.add(card.instance_id)
        player.acquired_cards[card.title] += 1
        self.stats.card_acquisitions[card.title] += 1
        self.notify_card_acquire(player_index, card)

    def notify_card_acquire(self, player_index: int, card: CardInstance) -> None:
        """Notify visible cards that their owner acquired ``card``."""
        player = self.players[player_index]
        for source in player.played_today:
            source.effective_behavior.on_card_acquire(
                self, player, source, card
            )

    def record_card_pick_or_draw(
        self,
        player_index: int,
        card: CardInstance,
    ) -> None:
        """Notify visible cards that their owner picked or drew ``card``."""
        player = self.players[player_index]
        for source in player.played_today:
            source.effective_behavior.on_card_pick_or_draw(
                self, player, source, card
            )

    def cards_played_before(
        self,
        player: PlayerState,
        card: CardInstance,
    ) -> list[CardInstance]:
        """Return today's cards before ``card`` or every play if it is in hand."""
        for position, played_card in enumerate(player.played_today):
            if played_card is card:
                return player.played_today[:position]
        return player.played_today

    def fun_at_start_of_scoring(self, player: PlayerState) -> int:
        """Return a stable total for comparisons made during end-day scoring."""
        if self._fun_at_start_of_scoring is None:
            return player.fun
        return self._fun_at_start_of_scoring[self.players.index(player)]

    def fun_scored_today(self, player: PlayerState) -> int:
        """Return net Fun scored today (from day start through end-day scoring)."""
        player_index = self.players.index(player)
        if self._fun_scored_today is not None:
            return self._fun_scored_today[player_index]
        if self._fun_at_start_of_day is not None:
            return player.fun - self._fun_at_start_of_day[player_index]
        return player.fun

    def end_day_played_tags(
        self, player: PlayerState
    ) -> tuple[frozenset[str], ...]:
        """Return synced tag sets for cards played today before end-day removals."""
        if self._end_day_played_tags is not None:
            return self._end_day_played_tags[self.players.index(player)]
        self._sync_played_today_tags(player)
        return tuple(card.tags for card in player.played_today)

    def end_day_hand_empty(self, player: PlayerState) -> bool:
        """Return whether ``player`` had no cards in hand before end-day effects."""
        if self._end_day_hand_empty is not None:
            return self._end_day_hand_empty[self.players.index(player)]
        return not player.hand

    def scored_card_fun(self, player_index: int, card: CardInstance) -> int:
        """Return the Fun ``card`` scored during end-day scoring."""
        if self._scored_card_fun is not None and id(card) in self._scored_card_fun:
            return self._scored_card_fun[id(card)]
        return self.card_fun(player_index, card)

    def discard_from_hand(self, player_index: int, hand_index: int) -> CardInstance:
        """Remove one card from a player's hand and discard that copy."""
        player = self.players[player_index]
        if hand_index < 0 or hand_index >= len(player.hand):
            raise ValueError(f"Invalid hand index: {hand_index}")
        card = player.hand.pop(hand_index)
        self.discard_card(card)
        return card

    def discard_cards_from_hand(
        self,
        player_index: int,
        hand_indices: Sequence[int],
    ) -> list[CardInstance]:
        """Remove and discard several distinct cards from a player's hand."""
        player = self.players[player_index]
        indices = tuple(hand_indices)
        if len(set(indices)) != len(indices):
            raise ValueError("Cannot discard the same hand card more than once")
        if any(index < 0 or index >= len(player.hand) for index in indices):
            raise ValueError("Invalid hand index in discard selection")

        discarded_cards: list[CardInstance] = []
        for index in sorted(indices, reverse=True):
            discarded_cards.append(self.discard_from_hand(player_index, index))
        discarded_cards.reverse()
        return discarded_cards

    def choose_player(
        self,
        player_index: int,
        eligible_player_indices: Sequence[int],
    ) -> int:
        """Ask a player's AI to choose one player from an eligible set."""
        if not eligible_player_indices:
            raise ValueError("Cannot choose from an empty player selection")
        choice = self.ais[player_index].choose_player(
            self, player_index, tuple(eligible_player_indices)
        )
        if choice not in eligible_player_indices:
            raise ValueError(f"AI selected ineligible player index: {choice}")
        return choice

    def choose_card_to_copy(
        self,
        player_index: int,
        eligible_cards: Sequence[CardInstance],
    ) -> CardInstance:
        """Ask a player's AI to choose one eligible physical card."""
        if not eligible_cards:
            raise ValueError("Cannot choose from an empty card selection")
        choice = self.ais[player_index].choose_card_to_copy(
            self, player_index, tuple(eligible_cards)
        )
        if choice < 0 or choice >= len(eligible_cards):
            raise ValueError(f"AI selected an invalid card index: {choice}")
        return eligible_cards[choice]

    def choose_card_target(
        self,
        player_index: int,
        eligible_cards: Sequence[CardInstance],
    ) -> CardInstance:
        """Ask a player's AI to choose one physical card as a target."""
        if not eligible_cards:
            raise ValueError("Cannot choose from an empty card selection")
        choice = self.ais[player_index].choose_card_target(
            self, player_index, tuple(eligible_cards)
        )
        if choice < 0 or choice >= len(eligible_cards):
            raise ValueError(f"AI selected an invalid card index: {choice}")
        return eligible_cards[choice]

    def choose_cards_for_trunk(
        self,
        player_index: int,
        cards: Sequence[CardInstance],
    ) -> list[CardInstance]:
        """Choose and order any subset of visible cards for the Trunk top."""
        indices = tuple(
            self.ais[player_index].choose_cards_for_trunk(
                self, player_index, tuple(cards)
            )
        )
        if len(set(indices)) != len(indices):
            raise ValueError("Cannot choose the same Trunk card more than once")
        if any(index < 0 or index >= len(cards) for index in indices):
            raise ValueError("Invalid card index in Trunk selection")
        chosen = [cards[index] for index in indices]
        return self.return_cards_to_trunk_top(player_index, chosen)

    def choose_energy_to_spend(
        self,
        player_index: int,
        card: CardInstance,
        maximum: int,
    ) -> int:
        """Choose an optional amount of Energy for a card effect."""
        if maximum < 0:
            raise ValueError("Maximum optional Energy cannot be negative")
        choice = self.ais[player_index].choose_energy_to_spend(
            self, player_index, card, maximum
        )
        if choice < 0 or choice > maximum:
            raise ValueError(f"AI returned invalid optional Energy amount: {choice}")
        return choice

    def choose_optional_action(self, player_index: int, action: str) -> bool:
        """Ask whether a player wants to take an optional rules action."""
        return self.ais[player_index].choose_optional_action(
            self, player_index, action
        )

    def energy_cost(self, player_index: int, card: CardInstance) -> int:
        player = self.players[player_index]
        temporary_all_tags = (
            "_all_tags" not in card.markers
            and self._grants_all_tags(player, card)
        )
        if temporary_all_tags:
            card.markers["_all_tags"] = True
        temporary_extra_tags = False
        if not card.markers.get("_all_tags") and "_extra_tags" not in card.markers:
            extra_tags = self._granted_extra_tags(player, card)
            if extra_tags:
                card.markers["_extra_tags"] = extra_tags
                temporary_extra_tags = True
        try:
            cost = max(0, card.effective_cost)
            if self.daily_condition:
                cost = max(
                    0,
                    self.daily_condition.modify_energy_cost(card.tags, cost),
                )
            if player.character:
                cost = max(
                    0,
                    player.character.modify_energy_cost(card.tags, cost),
                )
            cost = max(
                0,
                card.effective_behavior.modify_own_energy_cost(
                    self, player, card, cost
                ),
            )
            for source in player.tomorrow_cards:
                cost = max(
                    0,
                    source.effective_behavior.modify_tomorrow_energy_cost(
                        self, player, source, card, cost
                    ),
                )
            for source in player.played_today:
                cost = max(
                    0,
                    source.effective_behavior.modify_energy_cost(
                        self, player, source, card, cost
                    ),
                )
            for source in player.played_today:
                cost = max(
                    0,
                    source.effective_behavior.finalize_energy_cost(
                        self, player, source, card, cost
                    ),
                )
            return cost
        finally:
            if temporary_all_tags:
                card.markers.pop("_all_tags", None)
            if temporary_extra_tags:
                card.markers.pop("_extra_tags", None)

    @staticmethod
    def _tomorrow_grants_all_tags(player: PlayerState) -> bool:
        return any(
            getattr(source.effective_behavior, "tomorrow_all_tags", False)
            for source in player.tomorrow_cards
        )

    @staticmethod
    def _grants_all_tags(player: PlayerState, card: CardInstance) -> bool:
        if Game._tomorrow_grants_all_tags(player):
            return True
        for source in player.played_today:
            if source is card:
                break
            if getattr(source.effective_behavior, "after_all_tags", False):
                return True
        return False

    @staticmethod
    def _granted_extra_tags(
        player: PlayerState,
        card: CardInstance,
    ) -> frozenset[str]:
        extra_tags: set[str] = set()
        for source in player.played_today:
            if source is card:
                break
            granted = source.effective_behavior.granted_after_tags(
                player, source
            )
            if granted:
                extra_tags.update(granted)
        return frozenset(extra_tags)

    @staticmethod
    def _sync_played_today_tags(player: PlayerState) -> None:
        tomorrow_all = Game._tomorrow_grants_all_tags(player)
        seen_after_all = False
        accumulated_extra_tags: set[str] = set()
        for played_card in player.played_today:
            if tomorrow_all or seen_after_all:
                played_card.markers["_all_tags"] = True
            elif "_all_tags" in played_card.markers:
                played_card.markers.pop("_all_tags", None)
            if accumulated_extra_tags:
                played_card.markers["_extra_tags"] = frozenset(
                    accumulated_extra_tags
                )
            elif "_extra_tags" in played_card.markers:
                played_card.markers.pop("_extra_tags", None)
            if getattr(played_card.effective_behavior, "after_all_tags", False):
                seen_after_all = True
            granted = played_card.effective_behavior.granted_after_tags(
                player, played_card
            )
            if granted:
                accumulated_extra_tags.update(granted)

    @staticmethod
    def _apply_tomorrow_tag_effects(
        player: PlayerState,
        card: CardInstance,
    ) -> None:
        if Game._grants_all_tags(player, card):
            card.markers["_all_tags"] = True
        extra_tags = Game._granted_extra_tags(player, card)
        if extra_tags:
            card.markers["_extra_tags"] = extra_tags

    def playable_hand_indices(self, player_index: int) -> list[int]:
        player = self.players[player_index]
        if player.asleep:
            return []
        return [
            index
            for index, card in enumerate(player.hand)
            if card.effective_behavior.can_play(self, player, card)
            and self.energy_cost(player_index, card) <= player.energy
        ]

    def play_card(self, player_index: int, hand_index: int) -> CardInstance:
        player = self.players[player_index]
        if player.asleep:
            raise ValueError(f"{player.name} has already gone to bed")
        if hand_index < 0 or hand_index >= len(player.hand):
            raise ValueError(f"Invalid hand index: {hand_index}")
        card = player.hand[hand_index]
        if not card.effective_behavior.can_play(self, player, card):
            raise ValueError(f"{card.title} cannot legally be played")
        cost = self.energy_cost(player_index, card)
        if cost > player.energy:
            raise ValueError(f"Not enough Energy to play {card.title}")

        self._capture_day_start_fun()
        player.energy -= cost
        player.hand.pop(hand_index)
        player.played_today.append(card)
        self._apply_tomorrow_tag_effects(player, card)
        self.stats.card_plays[card.title] += 1
        card.effective_behavior.on_play(self, player, card)
        for source in tuple(player.tomorrow_cards):
            source.effective_behavior.on_tomorrow_card_play(
                self, player, source, card
            )
        for source in tuple(player.played_today):
            source.effective_behavior.on_card_play(self, player, source, card)
        return card

    def play_card_from_trunk(
        self,
        player_index: int,
        *,
        ignore_restrictions: bool = False,
    ) -> CardInstance:
        """Play the Trunk's top card for an effect without paying Energy.

        A card that cannot legally be played is returned to the player's hand
        unless the source effect explicitly ignores play restrictions.
        """
        card = self._draw_from_trunk()
        return self.play_card_for_effect(
            player_index,
            card,
            ignore_restrictions=ignore_restrictions,
        )

    def play_card_for_effect(
        self,
        player_index: int,
        card: CardInstance,
        *,
        cost_adjustment: int = 0,
        pay_energy: bool = False,
        ignore_restrictions: bool = False,
    ) -> CardInstance:
        """Play a card for an effect, optionally adjusting its Energy cost.

        A card that cannot legally be played is returned to the player's hand
        without a cost. If ``card`` is already in the player's hand, it is
        removed when successfully played; otherwise the caller owns removing
        it from its source zone. When ``pay_energy`` is true, an adjustment is
        applied after the normal visible-card cost modifiers and the result is
        clamped at zero.
        """
        player = self.players[player_index]
        if (
            not ignore_restrictions
            and not card.effective_behavior.can_play(self, player, card)
        ):
            if card not in player.hand:
                self.give_card(player_index, card)
            return card

        cost = (
            max(0, self.energy_cost(player_index, card) + cost_adjustment)
            if pay_energy
            else 0
        )
        if cost > player.energy:
            if card not in player.hand:
                self.give_card(player_index, card)
            return card

        acquired_from_effect = card not in player.hand
        self._capture_day_start_fun()
        if card in player.hand:
            player.hand.remove(card)
        player.energy -= cost
        player.played_today.append(card)
        self._apply_tomorrow_tag_effects(player, card)
        self.stats.seen_suitcase_ids.add(card.instance_id)
        self.stats.card_plays[card.title] += 1
        if acquired_from_effect:
            self.stats.card_plays_without_acquisition[card.title] += 1
        card.effective_behavior.on_play(self, player, card)
        for source in tuple(player.tomorrow_cards):
            source.effective_behavior.on_tomorrow_card_play(
                self, player, source, card
            )
        for source in tuple(player.played_today):
            source.effective_behavior.on_card_play(self, player, source, card)
        return card

    def copy_card_effect(
        self,
        player_index: int,
        source: CardInstance,
        destination: CardInstance,
        *,
        pay_source_cost: bool = True,
    ) -> None:
        """Resolve ``source``'s effect as a new play of ``destination``."""
        player = self.players[player_index]
        copied_cost = (
            source.definition.cost
            if pay_source_cost
            else destination.effective_cost
        )
        if pay_source_cost:
            if copied_cost > player.energy:
                raise ValueError(f"Not enough Energy to copy {source.title}")
            player.energy -= copied_cost

        copied_definition = CardDefinition(
            slug=destination.definition.slug,
            title=destination.definition.title,
            tags=destination.definition.tags,
            cost=copied_cost,
            base_fun=source.definition.base_fun,
            behavior=source.definition.behavior,
        )
        destination.markers["_copied_definition"] = copied_definition
        destination.markers["_copying_effect"] = True
        previous_chain = destination.markers.get("_copy_chain", ())
        if not isinstance(previous_chain, tuple):
            previous_chain = ()
        destination.markers["_copy_chain"] = (*previous_chain, source.instance_id)
        source.definition.behavior.on_play(self, player, destination)

    def playing_phase(self) -> None:
        order = self.player_order()

        while any(not player.asleep for player in self.players):
            for player_index in order:
                player = self.players[player_index]
                if player.asleep:
                    continue
                if player.skipped_turns:
                    player.skipped_turns -= 1
                    continue
                playable = self.playable_hand_indices(player_index)
                if not playable:
                    self.go_to_bed(player_index)
                    continue

                if self.ais[player_index].choose_to_go_to_bed(
                    self, player_index, tuple(playable)
                ):
                    self.go_to_bed(player_index)
                    continue

                choice = self.ais[player_index].choose_card_to_play(
                    self, player_index, tuple(playable)
                )
                if choice not in playable:
                    raise ValueError(f"AI selected unplayable hand index: {choice}")
                turn_start = len(player.played_today)
                self.play_card(player_index, choice)

                if player.asleep:
                    continue

                # A normal turn ends after one card.  Some cards explicitly
                # let their player continue playing during this same turn.
                cards_played_this_turn = player.played_today[turn_start:]
                extra_plays = any(
                    played_card.effective_behavior.allows_extra_card_plays(
                        self, player, played_card
                    )
                    for played_card in cards_played_this_turn
                )
                while extra_plays:
                    playable = self.playable_hand_indices(player_index)
                    if not playable:
                        break
                    choice = self.ais[player_index].choose_extra_card_to_play(
                        self, player_index, tuple(playable)
                    )
                    if choice is None:
                        break
                    if choice not in playable:
                        raise ValueError(
                            f"AI selected unplayable hand index: {choice}"
                        )
                    self.play_card(player_index, choice)
                    if player.asleep:
                        break

    def card_fun(self, player_index: int, target: CardInstance) -> int:
        # Active Tomorrow cards apply only their Tomorrow text. Their printed
        # Fun and ordinary scoring effects do not trigger again.
        if target.is_tomorrow:
            return 0
        player = self.players[player_index]
        if any(played_card is target for played_card in player.played_today):
            self._sync_played_today_tags(player)
        value = target.effective_behavior.fun_value(self, player, target)
        if self.daily_condition:
            value = self.daily_condition.modify_fun(target.tags, value)
        if player.character:
            value = player.character.modify_fun(target.tags, value)
        for source in player.tomorrow_cards:
            value = source.effective_behavior.modify_tomorrow_fun(
                self, player, source, target, value
            )
        for source in player.played_today:
            value = source.effective_behavior.modify_fun(
                self, player, source, target, value
            )
        if player.character:
            value = player.character.finalize_fun(target.tags, value)
        return value

    def end_day(self) -> None:
        start_of_scoring = tuple(player.fun for player in self.players)
        self._fun_at_start_of_scoring = start_of_scoring
        scored_card_fun: dict[int, int] = {}
        self._scored_card_fun = scored_card_fun
        for player_index, player in enumerate(self.players):
            # Active Tomorrow cards remain visible as sources for their
            # Tomorrow modifiers, but only cards played today score.
            for card in player.played_today:
                scored = self.card_fun(player_index, card)
                scored_card_fun[id(card)] = scored
                player.fun += scored
                card.effective_behavior.on_score(self, player, card)
        self._fun_at_start_of_scoring = None
        baseline = (
            self._fun_at_start_of_day
            if self._fun_at_start_of_day is not None
            else start_of_scoring
        )
        for player_index, player in enumerate(self.players):
            day_fun = player.fun - baseline[player_index]
            for card in player.tomorrow_cards:
                new_day_fun = card.effective_behavior.modify_tomorrow_day_fun(
                    self, player, card, day_fun
                )
                if new_day_fun != day_fun:
                    player.fun += new_day_fun - day_fun
                    day_fun = new_day_fun
        self._fun_scored_today = tuple(
            player.fun - base
            for player, base in zip(self.players, baseline, strict=True)
        )
        for player in self.players:
            self._sync_played_today_tags(player)
        self._end_day_played_tags = tuple(
            tuple(card.tags for card in player.played_today)
            for player in self.players
        )
        self._end_day_hand_empty = tuple(
            not player.hand for player in self.players
        )

        for player_index in self.player_order():
            player = self.players[player_index]
            # Ordinary end-of-day effects likewise belong only to cards
            # played today, never to cards resolving Tomorrow text.
            for card in tuple(player.played_today):
                card.effective_behavior.on_end_day(self, player, card)

        for player_index in self.player_order():
            player = self.players[player_index]
            for card in tuple(player.played_today):
                card.effective_behavior.on_after_end_day(self, player, card)

        for suitcase_card in self.suitcase:
            suitcase_card.markers.clear()

        for player in self.players:
            player.skipped_turns = 0
            previous_tomorrow = player.tomorrow_cards
            player.tomorrow_cards = []
            for card in previous_tomorrow:
                self.discard_card(card)

            for card in tuple(player.played_today):
                if card.effective_behavior.has_tomorrow_action:
                    card.is_tomorrow = True
                    player.tomorrow_cards.append(card)
                else:
                    self.discard_card(card)
            player.played_today = []
        self._fun_at_start_of_day = None
        self._fun_scored_today = None
        self._end_day_played_tags = None
        self._end_day_hand_empty = None
        self._scored_card_fun = None

    def run_day(self) -> None:
        if not self._is_setup:
            raise RuntimeError("Call setup() before running a day")
        if self.day >= DAYS_PER_GAME:
            raise RuntimeError("All days have already been played")
        self.day += 1
        fun_before_day = sum(player.fun for player in self.players)
        self.start_day()
        self.draw_phase()
        self.playing_phase()
        self.end_day()
        if self.daily_conditions and self.daily_condition is not None:
            title = self.daily_condition.title
            self.stats.condition_days[title] += 1
            self.stats.condition_fun[title] += (
                sum(player.fun for player in self.players) - fun_before_day
            )

    def result(self) -> GameResult:
        scores = tuple(player.fun for player in self.players)
        return GameResult(scores, fractional_wins(scores), self.day)

    def run(self) -> GameResult:
        if not self._is_setup:
            self.setup()
        while self.day < DAYS_PER_GAME:
            self.run_day()
        return self.result()
