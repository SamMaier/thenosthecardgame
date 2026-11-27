"""Thread-safe interactive game session, ObservableGame, and HumanAI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import random
import threading
from typing import Any

from thenos.ais import (
    GreedyAI,
    IridiumAI,
    OsmiumAI,
    PlannerAI,
    PlayerAI,
    RandomAI,
)
from thenos.cards.base import CardInstance
from thenos.cards.catalog import create_default_deck
from thenos.daily_conditions import DailyCondition
from thenos.game import DAYS_PER_GAME, PLAYER_COUNT, Game, fractional_wins
from thenos.models import PlayerState
from thenos.ui.cards_meta import get_card_meta

AI_PRESETS: dict[str, tuple[str, type]] = {
    "iridium": ("Iridium (Strongest)", IridiumAI),
    "osmium": ("Osmium", OsmiumAI),
    "planner": ("Planner", PlannerAI),
    "greedy": ("Greedy", GreedyAI),
    "random": ("Random (Fast/Easy)", RandomAI),
}

_MAX_EVENTS = 400
_AI_INIT_LOCK = threading.Lock()


class InvalidActionError(ValueError):
    """Raised when an action payload fails validation (HTTP 400)."""


class StalePromptError(RuntimeError):
    """Raised when submitting to a non-matching or inactive prompt (HTTP 409)."""


class _SessionAborted(BaseException):
    """Internal control-flow signal to cleanly exit an aborted game thread."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_card_markers(game: Game, card: CardInstance) -> list[str]:
    badges: list[str] = []
    markers = card.markers
    if not markers:
        return badges
    if "energy_cubes" in markers:
        badges.append(f"Cubes: {markers['energy_cubes']}")
    if markers.get("energy_cube"):
        badges.append("Marked Cube")
    target_idx = markers.get("target_player_index")
    if _is_int(target_idx) and 0 <= target_idx < len(game.players):
        badges.append(f"Target: {game.players[target_idx].name}")
    target_card = markers.get("target_card")
    if isinstance(target_card, CardInstance):
        badges.append(f"Target: {target_card.title}")
    suitcase_target = markers.get("suitcase_target")
    if isinstance(suitcase_target, CardInstance):
        badges.append(f"Marked Suitcase: {suitcase_target.title}")
    if "poker_success" in markers:
        badges.append(
            "Poker: Hit (+4 Fun)"
            if markers["poker_success"]
            else "Poker: Miss"
        )
    if markers.get("_quacks_outdoors"):
        badges.append("Quacks: Busted (0 Fun)")
    if markers.get("_gave_energy"):
        badges.append("Gave Energy")
    return badges


def _serialize_basic_card(card: CardInstance) -> dict[str, Any]:
    eff = card.effective_definition
    meta = get_card_meta(eff.slug)
    return {
        "instance_id": card.instance_id,
        "slug": card.definition.slug,
        "title": card.title,
        "tags": sorted(card.definition.tags),
        "all_tags": sorted(card.tags),
        "printed_cost": card.definition.cost,
        "base_fun": eff.base_fun,
        "effect": meta.effect,
        "flavor": meta.flavor,
        "has_tomorrow_action": bool(card.effective_behavior.has_tomorrow_action),
    }


def _find_card_context(game: Game, card: CardInstance) -> str:
    if any(c is card for c in game.suitcase):
        return "Suitcase"
    for idx, player in enumerate(game.players):
        if any(c is card for c in player.played_today):
            return f"{player.name} — Played Today"
        if any(c is card for c in player.tomorrow_cards):
            return f"{player.name} — Tomorrow"
        if any(c is card for c in player.hand):
            return f"{player.name} — Hand"
    return "Other"


class ObservableGame(Game):
    """Game subclass that emits human-safe UI events without altering rules."""

    # Class-level defaults ensure copies created via object.__new__ remain safe.
    _event_sink: Callable[[str], None] | None = None
    _active_card_stack: list[CardInstance] | None = None
    _quacks_revealed: list[dict[str, Any]] | None = None
    _copied_titles: dict[int, str] | None = None
    _last_day_summary: dict[str, Any] | None = None
    _phase: str = ""
    _in_pick_from_suitcase: int = 0
    _in_suitcase_take: int = 0
    _human_seat: int = -1

    def attach_observer(
        self,
        event_sink: Callable[[str], None],
        human_seat: int,
    ) -> None:
        self._event_sink = event_sink
        self._active_card_stack = []
        self._quacks_revealed = []
        self._copied_titles = {}
        self._last_day_summary = None
        self._phase = "setup"
        self._in_pick_from_suitcase = 0
        self._in_suitcase_take = 0
        self._human_seat = human_seat

    def _emit(self, message: str) -> None:
        if self._event_sink is not None:
            self._event_sink(message)

    def copy_for_simulation(self) -> Game:
        sim = super().copy_for_simulation()
        if isinstance(sim, ObservableGame):
            sim._event_sink = None
            sim._active_card_stack = None
            sim._quacks_revealed = None
            sim._copied_titles = None
            sim._last_day_summary = None
            sim._phase = ""
            sim._in_pick_from_suitcase = 0
            sim._in_suitcase_take = 0
            sim._human_seat = -1
        return sim

    def __deepcopy__(self, memo: dict[int, object]) -> Game:
        sim = self.copy_for_simulation()
        memo[id(self)] = sim
        return sim

    def start_day(self) -> None:
        if self._event_sink is None:
            super().start_day()
            return
        self._phase = "start_day"
        super().start_day()
        self._emit(f"=== Day {self.day} ===")
        if self.daily_conditions and self.daily_condition is not None:
            self._emit(
                f"Daily Condition: {self.daily_condition.title} — "
                f"{self.daily_condition.effect}"
            )
        for player in self.players:
            if player.tomorrow_cards:
                titles = ", ".join(c.title for c in player.tomorrow_cards)
                self._emit(f"{player.name} active Tomorrow: {titles}")

    def draw_phase(self) -> None:
        if self._event_sink is None:
            super().draw_phase()
            return
        self._phase = "draw"
        starter = self.next_starting_player()
        self._emit(
            f"Draw Phase (Starting player: {self.players[starter].name})"
        )
        super().draw_phase()

    def pick_from_suitcase(self, player_index: int) -> CardInstance:
        if self._event_sink is None:
            return super().pick_from_suitcase(player_index)
        self._in_pick_from_suitcase += 1
        try:
            card = super().pick_from_suitcase(player_index)
        finally:
            self._in_pick_from_suitcase -= 1
        self._emit(
            f"{self.players[player_index].name} picked {card.title} from Suitcase"
        )
        return card

    def pick_suitcase_cards(
        self,
        player_index: int,
        cards: Sequence[CardInstance],
    ) -> list[CardInstance]:
        if self._event_sink is None:
            return super().pick_suitcase_cards(player_index, cards)
        self._in_suitcase_take += 1
        try:
            picked = super().pick_suitcase_cards(player_index, cards)
        finally:
            self._in_suitcase_take -= 1
        if self._in_pick_from_suitcase == 0 and picked:
            titles = ", ".join(c.title for c in picked)
            self._emit(
                f"{self.players[player_index].name} picked {titles} from Suitcase"
            )
        return picked

    def acquire_suitcase_cards(
        self,
        player_index: int,
        cards: Sequence[CardInstance],
        *,
        track_acquisition: bool = True,
    ) -> list[CardInstance]:
        if self._event_sink is None:
            return super().acquire_suitcase_cards(
                player_index, cards, track_acquisition=track_acquisition
            )
        self._in_suitcase_take += 1
        try:
            acquired = super().acquire_suitcase_cards(
                player_index, cards, track_acquisition=track_acquisition
            )
        finally:
            self._in_suitcase_take -= 1
        if acquired:
            titles = ", ".join(c.title for c in acquired)
            self._emit(
                f"{self.players[player_index].name} acquired {titles} from Suitcase"
            )
        return acquired

    def playing_phase(self) -> None:
        if self._event_sink is not None:
            self._phase = "play"
            self._emit("Playing Phase")
        super().playing_phase()

    def play_card(self, player_index: int, hand_index: int) -> CardInstance:
        if self._event_sink is None:
            return super().play_card(player_index, hand_index)
        player = self.players[player_index]
        card = player.hand[hand_index]
        cost = self.energy_cost(player_index, card)
        assert self._active_card_stack is not None
        self._active_card_stack.append(card)
        if card.effective_definition.slug == "quacks":
            self._quacks_revealed = []
        self._emit(f"{player.name} played {card.title} (cost {cost} Energy)")
        try:
            played = super().play_card(player_index, hand_index)
        finally:
            self._active_card_stack.pop()
        if card.effective_definition.slug == "poker":
            self._emit(
                "Poker: Hit (+4 Fun)!"
                if card.markers.get("poker_success")
                else "Poker: Miss."
            )
        return played

    def play_card_for_effect(
        self,
        player_index: int,
        card: CardInstance,
        *,
        cost_adjustment: int = 0,
        pay_energy: bool = False,
        ignore_restrictions: bool = False,
    ) -> CardInstance:
        if self._event_sink is None:
            return super().play_card_for_effect(
                player_index,
                card,
                cost_adjustment=cost_adjustment,
                pay_energy=pay_energy,
                ignore_restrictions=ignore_restrictions,
            )
        player = self.players[player_index]
        can_play = ignore_restrictions or card.effective_behavior.can_play(
            self, player, card
        )
        cost = (
            max(0, self.energy_cost(player_index, card) + cost_adjustment)
            if pay_energy
            else 0
        )
        will_play = can_play and cost <= player.energy
        if not will_play:
            result = super().play_card_for_effect(
                player_index,
                card,
                cost_adjustment=cost_adjustment,
                pay_energy=pay_energy,
                ignore_restrictions=ignore_restrictions,
            )
            self._emit(
                f"{player.name} could not play {card.title} (added to hand)"
            )
            return result

        assert self._active_card_stack is not None
        self._active_card_stack.append(card)
        if card.effective_definition.slug == "quacks":
            self._quacks_revealed = []
        self._emit(
            f"{player.name} played {card.title} via effect (cost {cost} Energy)"
        )
        try:
            result = super().play_card_for_effect(
                player_index,
                card,
                cost_adjustment=cost_adjustment,
                pay_energy=pay_energy,
                ignore_restrictions=ignore_restrictions,
            )
        finally:
            self._active_card_stack.pop()
        if card.effective_definition.slug == "poker":
            self._emit(
                "Poker: Hit (+4 Fun)!"
                if card.markers.get("poker_success")
                else "Poker: Miss."
            )
        return result

    def copy_card_effect(
        self,
        player_index: int,
        source: CardInstance,
        destination: CardInstance,
        *,
        pay_source_cost: bool = True,
    ) -> None:
        if self._event_sink is None:
            super().copy_card_effect(
                player_index,
                source,
                destination,
                pay_source_cost=pay_source_cost,
            )
            return
        if self._copied_titles is not None:
            self._copied_titles[destination.instance_id] = source.title
        assert self._active_card_stack is not None
        self._active_card_stack.append(source)
        if source.definition.slug == "quacks":
            self._quacks_revealed = []
        self._emit(
            f"{self.players[player_index].name}'s {destination.title} "
            f"copied {source.title}"
        )
        try:
            super().copy_card_effect(
                player_index,
                source,
                destination,
                pay_source_cost=pay_source_cost,
            )
        finally:
            self._active_card_stack.pop()
        if source.definition.slug == "poker":
            self._emit(
                "Poker: Hit (+4 Fun)!"
                if destination.markers.get("poker_success")
                else "Poker: Miss."
            )

    def reveal_from_trunk(self, count: int) -> list[CardInstance]:
        cards = super().reveal_from_trunk(count)
        if self._event_sink is not None and self._active_card_stack:
            top = self._active_card_stack[-1]
            slug = top.effective_definition.slug
            if slug == "quacks":
                if self._quacks_revealed is None:
                    self._quacks_revealed = []
                for card in cards:
                    busted = "Outdoors" in card.tags
                    self._quacks_revealed.append(
                        {
                            "title": card.title,
                            "tags": sorted(card.tags),
                            "busted": busted,
                        }
                    )
                    tag_str = ", ".join(sorted(card.tags))
                    status_str = "BUST! (Outdoors)" if busted else "Safe"
                    self._emit(
                        f"Quacks revealed {card.title} [{tag_str}] — {status_str}"
                    )
            elif slug == "poker":
                for card in cards:
                    tag_str = ", ".join(sorted(card.tags))
                    self._emit(f"Poker revealed {card.title} [{tag_str}]")
        return cards

    def give_card(self, player_index: int, card: CardInstance) -> None:
        super().give_card(player_index, card)
        if (
            self._event_sink is not None
            and player_index == self._human_seat
            and self._active_card_stack
            and self._in_suitcase_take == 0
        ):
            self._emit(f"You drew/received {card.title}")

    def go_to_bed(self, player_index: int) -> None:
        if self._event_sink is not None:
            self._emit(f"{self.players[player_index].name} went to bed")
        super().go_to_bed(player_index)

    def skip_next_turn(self, player: PlayerState) -> None:
        if self._event_sink is not None:
            self._emit(f"{player.name} will skip their next turn")
        super().skip_next_turn(player)

    def unpack(self, player_index: int, fun_delta: int = -1) -> None:
        if self._event_sink is not None:
            self._emit(
                f"{self.players[player_index].name} unpacked the Suitcase "
                f"({fun_delta:+d} Fun)"
            )
        super().unpack(player_index, fun_delta)

    def end_day(self) -> None:
        if self._event_sink is None:
            super().end_day()
            return
        self._phase = "end_day"
        fun_before_scoring = [p.fun for p in self.players]
        fun_before_day = (
            list(self._fun_at_start_of_day)
            if self._fun_at_start_of_day is not None
            else list(fun_before_scoring)
        )
        copied_titles = self._copied_titles or {}
        card_breakdowns = [
            [
                {
                    "title": card.title,
                    "copied_from": copied_titles.get(card.instance_id),
                    "fun": self.card_fun(i, card),
                }
                for card in player.played_today
            ]
            for i, player in enumerate(self.players)
        ]

        super().end_day()

        # Keep copied title labels only for cards still active in Tomorrow.
        if self._copied_titles is not None:
            active_tomorrow_ids = {
                card.instance_id
                for player in self.players
                for card in player.tomorrow_cards
            }
            self._copied_titles = {
                cid: title
                for cid, title in self._copied_titles.items()
                if cid in active_tomorrow_ids
            }

        summary_players: list[dict[str, Any]] = []
        self._emit(f"--- End of Day {self.day} ---")
        for i, player in enumerate(self.players):
            day_delta = player.fun - fun_before_day[i]
            scoring_delta = player.fun - fun_before_scoring[i]
            summary_players.append(
                {
                    "player_index": i,
                    "name": player.name,
                    "day_fun_delta": day_delta,
                    "scoring_fun_delta": scoring_delta,
                    "total_fun": player.fun,
                    "cards": card_breakdowns[i],
                }
            )
            self._emit(
                f"{player.name}: {day_delta:+d} Fun today (Total: {player.fun})"
            )

        self._last_day_summary = {
            "day": self.day,
            "players": summary_players,
        }


class HumanAI:
    """PlayerAI implementation that pauses and delegates choices to a GameSession."""

    # IMPORTANT: Must NOT have an `rng` attribute so Game.copy_for_simulation
    # delegates cloning to __deepcopy__, returning a fast RandomAI for search.
    def __init__(self, session: GameSession) -> None:
        self._session = session
        self._queued_play_choice: int | None = None

    def __deepcopy__(self, memo: dict[int, object]) -> RandomAI:
        clone = RandomAI(random.Random(0))
        memo[id(self)] = clone
        return clone

    @staticmethod
    def _active_slug(game: Game) -> str:
        if isinstance(game, ObservableGame) and game._active_card_stack:
            return game._active_card_stack[-1].effective_definition.slug
        return ""

    @staticmethod
    def _active_title(game: Game) -> str:
        if isinstance(game, ObservableGame) and game._active_card_stack:
            return game._active_card_stack[-1].title
        return ""

    def choose_to_go_to_bed(
        self,
        game: Game,
        player_index: int,
        playable_hand_indices: Sequence[int],
    ) -> bool:
        playable = list(playable_hand_indices)
        prompt_data = {
            "kind": "play_or_bed",
            "title": "Your Turn: Play a Card or Go to Bed",
            "message": (
                "Click a highlighted playable card in your hand to play it, "
                "or click Go to Bed to end your day."
            ),
            "playable_indices": playable,
        }

        def validate(choice: Any) -> tuple[str, int | None]:
            if not isinstance(choice, dict):
                raise InvalidActionError("Choice must be an object")
            action = choice.get("action")
            if action == "bed":
                return ("bed", None)
            if action == "play":
                idx = choice.get("hand_index")
                if not _is_int(idx) or idx not in playable:
                    raise InvalidActionError("Selected card is not playable")
                return ("play", idx)
            raise InvalidActionError("Action must be 'play' or 'bed'")

        action, hand_index = self._session._await_human_choice(
            game, prompt_data, validate
        )
        if action == "bed":
            self._queued_play_choice = None
            return True
        self._queued_play_choice = hand_index
        return False

    def choose_card_to_play(
        self,
        game: Game,
        player_index: int,
        playable_hand_indices: Sequence[int],
    ) -> int:
        playable = list(playable_hand_indices)
        queued = self._queued_play_choice
        self._queued_play_choice = None
        if queued is not None and queued in playable:
            return queued

        prompt_data = {
            "kind": "choose_card_to_play",
            "title": "Choose a Card to Play",
            "message": "Click a highlighted playable card in your hand.",
            "playable_indices": playable,
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or choice not in playable:
                raise InvalidActionError("Selected card is not playable")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_extra_card_to_play(
        self,
        game: Game,
        player_index: int,
        playable_hand_indices: Sequence[int],
    ) -> int | None:
        playable = list(playable_hand_indices)
        prompt_data = {
            "kind": "choose_extra_card_to_play",
            "title": "Extra Play Available",
            "message": (
                "You may play another card this turn, or finish your turn "
                "(you will stay awake for your next turn)."
            ),
            "playable_indices": playable,
        }

        def validate(choice: Any) -> int | None:
            if choice is None:
                return None
            if isinstance(choice, dict):
                if choice.get("action") == "stop":
                    return None
                if choice.get("action") == "play":
                    choice = choice.get("hand_index")
            if not _is_int(choice) or choice not in playable:
                raise InvalidActionError("Selected extra card is not playable")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_suitcase_card(
        self,
        game: Game,
        player_index: int,
        suitcase: Sequence[CardInstance],
    ) -> int:
        count = len(suitcase)
        source = self._active_title(game)
        prefix = f"{source}: " if source else ""
        prompt_data = {
            "kind": "choose_suitcase_card",
            "title": f"{prefix}Pick a Card from the Suitcase",
            "message": "Click one of the Suitcase cards to add it to your hand.",
            "suitcase_indices": list(range(count)),
            "source_card": source or None,
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or not (0 <= choice < count):
                raise InvalidActionError("Invalid Suitcase index")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_suitcase_target(
        self,
        game: Game,
        player_index: int,
        suitcase: Sequence[CardInstance],
    ) -> int:
        count = len(suitcase)
        source = self._active_title(game)
        prefix = f"{source}: " if source else ""
        prompt_data = {
            "kind": "choose_suitcase_target",
            "title": f"{prefix}Mark a Suitcase Card",
            "message": "Click a Suitcase card to mark it (without taking it).",
            "suitcase_indices": list(range(count)),
            "source_card": source or None,
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or not (0 <= choice < count):
                raise InvalidActionError("Invalid Suitcase target index")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_extra_suitcase_pick(
        self,
        game: Game,
        player_index: int,
        suitcase: Sequence[CardInstance],
    ) -> bool:
        prompt_data = {
            "kind": "choose_extra_suitcase_pick",
            "title": "Extra Suitcase Pick",
            "message": "Pay 1 Energy for an extra Suitcase pick this turn?",
            "yes_label": "Yes (Pay 1 Energy)",
            "no_label": "No",
        }

        def validate(choice: Any) -> bool:
            if not isinstance(choice, bool):
                raise InvalidActionError("Choice must be true or false")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_player(
        self,
        game: Game,
        player_index: int,
        eligible_player_indices: Sequence[int],
    ) -> int:
        eligible = list(eligible_player_indices)
        source = self._active_title(game)
        prefix = f"{source}: " if source else ""
        candidates = [
            {
                "player_index": idx,
                "name": game.players[idx].name,
                "is_you": idx == player_index,
                "fun": game.players[idx].fun,
                "energy": game.players[idx].energy,
                "played_count": len(game.players[idx].played_today),
                "asleep": game.players[idx].asleep,
            }
            for idx in eligible
        ]
        prompt_data = {
            "kind": "choose_player",
            "title": f"{prefix}Choose a Player",
            "message": "Select an eligible player.",
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or choice not in eligible:
                raise InvalidActionError("Selected player is not eligible")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_card_to_copy(
        self,
        game: Game,
        player_index: int,
        eligible_cards: Sequence[CardInstance],
    ) -> int:
        count = len(eligible_cards)
        source = self._active_title(game)
        slug = self._active_slug(game)
        pay_cost = slug != "leftovers"
        candidates = []
        for idx, card in enumerate(eligible_cards):
            info = _serialize_basic_card(card)
            info["index"] = idx
            info["context"] = _find_card_context(game, card)
            info["copy_cost"] = card.definition.cost if pay_cost else 0
            candidates.append(info)

        prompt_data = {
            "kind": "choose_card_to_copy",
            "title": f"{source or 'Copy Effect'}: Choose a Card to Copy",
            "message": (
                "Select a card to copy (you will pay its printed Energy cost)."
                if pay_cost
                else "Select a Food card you played earlier to copy for free."
            ),
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or not (0 <= choice < count):
                raise InvalidActionError("Invalid copy target index")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_card_target(
        self,
        game: Game,
        player_index: int,
        eligible_cards: Sequence[CardInstance],
    ) -> int:
        count = len(eligible_cards)
        source = self._active_title(game)
        slug = self._active_slug(game)
        candidates = []
        for idx, card in enumerate(eligible_cards):
            info = _serialize_basic_card(card)
            info["index"] = idx
            info["context"] = _find_card_context(game, card)
            candidates.append(info)

        if slug == "address-the-food":
            message = "Pick a playable Food card from the Suitcase to play for free."
        elif slug == "christmas-name-draw":
            message = "Choose an opponent's played card to mark."
        else:
            message = "Choose a target card."

        prompt_data = {
            "kind": "choose_card_target",
            "title": f"{source or 'Target'}: Choose a Card",
            "message": message,
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or not (0 <= choice < count):
                raise InvalidActionError("Invalid target card index")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_card_to_discard(
        self,
        game: Game,
        player_index: int,
        hand: Sequence[CardInstance],
    ) -> int:
        count = len(hand)
        source = self._active_title(game)
        slug = self._active_slug(game)
        candidates = []
        for idx, card in enumerate(hand):
            info = _serialize_basic_card(card)
            info["index"] = idx
            candidates.append(info)

        if slug in ("tell-a-story", "last-years-shirt"):
            title = f"{source}: Place a Hand Card on Top of Trunk"
            message = "Choose one card from your hand to put on top of the Trunk."
        else:
            title = f"{source + ': ' if source else ''}Discard a Card"
            message = "Choose one card from your hand to discard."

        prompt_data = {
            "kind": "choose_card_to_discard",
            "title": title,
            "message": message,
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or not (0 <= choice < count):
                raise InvalidActionError("Invalid card index")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_cards_to_discard(
        self,
        game: Game,
        player_index: int,
        hand: Sequence[CardInstance],
    ) -> Sequence[int]:
        count = len(hand)
        source = self._active_title(game)
        slug = self._active_slug(game)
        candidates = []
        for idx, card in enumerate(hand):
            info = _serialize_basic_card(card)
            info["index"] = idx
            candidates.append(info)

        if slug == "bohnanza":
            title = f"{source}: Choose Earlier Played Cards to Trash"
            message = (
                "Select any number of earlier played cards to trash "
                "(+3 Fun each; their effects and base Fun will no longer count)."
            )
        elif slug == "scrabble":
            title = f"{source}: Discard Cards to Pick from Suitcase"
            message = (
                "Select any number of hand cards to discard "
                "(you will pick 1 Suitcase card per discarded card)."
            )
        elif slug == "navy-sealing":
            title = f"{source}: Discard Cards for Fun"
            message = "Select any number of hand cards to discard (+2 Fun each)."
        elif slug == "istanbul":
            title = f"{source}: Discard Cards for Energy"
            message = (
                "Select any number of hand cards to discard (+2 Energy each)."
            )
        else:
            title = f"{source + ': ' if source else ''}Choose Cards to Discard"
            message = "Select zero or more cards to discard."

        prompt_data = {
            "kind": "choose_cards_to_discard",
            "title": title,
            "message": message,
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> list[int]:
            if not isinstance(choice, list):
                raise InvalidActionError("Selection must be a list of indices")
            if any(not _is_int(idx) or not (0 <= idx < count) for idx in choice):
                raise InvalidActionError("Selection contains an invalid index")
            if len(set(choice)) != len(choice):
                raise InvalidActionError("Duplicate index in selection")
            return list(choice)

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_energy_to_spend(
        self,
        game: Game,
        player_index: int,
        card: CardInstance,
        maximum: int,
    ) -> int:
        if maximum <= 0:
            if isinstance(game, ObservableGame):
                game._emit(f"{card.title}: 0 Energy available to spend")
            return 0

        prompt_data = {
            "kind": "choose_energy_to_spend",
            "title": f"{card.title}: Spend Extra Energy",
            "message": (
                f"Choose how much additional Energy to spend on {card.title} "
                f"(0 to {maximum})."
            ),
            "maximum": maximum,
            "card": _serialize_basic_card(card),
        }

        def validate(choice: Any) -> int:
            if not _is_int(choice) or not (0 <= choice <= maximum):
                raise InvalidActionError(
                    f"Energy amount must be between 0 and {maximum}"
                )
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_tag(
        self,
        game: Game,
        player_index: int,
        tags: Sequence[str],
    ) -> str:
        tag_list = list(tags)
        source = self._active_title(game)
        prompt_data = {
            "kind": "choose_tag",
            "title": f"{source + ': ' if source else ''}Name a Tag",
            "message": "Choose one card tag before revealing from the Trunk.",
            "tags": tag_list,
            "source_card": source or None,
        }

        def validate(choice: Any) -> str:
            if not isinstance(choice, str) or choice not in tag_list:
                raise InvalidActionError("Invalid tag selected")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_optional_action(
        self,
        game: Game,
        player_index: int,
        action: str,
    ) -> bool:
        slug = self._active_slug(game)
        source = self._active_title(game)
        quacks_revealed: list[dict[str, Any]] = []
        potential_fun: int | None = None
        if slug == "quacks" and isinstance(game, ObservableGame):
            quacks_revealed = list(game._quacks_revealed or [])
            top = game._active_card_stack[-1] if game._active_card_stack else None
            base_fun = top.definition.base_fun if top is not None else 0
            potential_fun = base_fun + 2 * len(quacks_revealed)

        prompt_data = {
            "kind": "choose_optional_action",
            "title": f"{source}: Optional Action" if source else "Optional Action",
            "message": f"Do you want to {action}?",
            "action": action,
            "yes_label": "Reveal Card" if slug == "quacks" else "Yes",
            "no_label": "Stop & Keep Fun" if slug == "quacks" else "No",
            "quacks_revealed": quacks_revealed,
            "potential_fun": potential_fun,
            "source_card": source or None,
        }

        def validate(choice: Any) -> bool:
            if not isinstance(choice, bool):
                raise InvalidActionError("Choice must be true or false")
            return choice

        return self._session._await_human_choice(game, prompt_data, validate)

    def order_cards_for_trunk(
        self,
        game: Game,
        player_index: int,
        cards: Sequence[CardInstance],
    ) -> Sequence[int]:
        count = len(cards)
        if count == 0:
            return ()
        if count == 1:
            if isinstance(game, ObservableGame):
                game._emit(f"Placed {cards[0].title} on top of the Trunk")
            return (0,)

        source = self._active_title(game)
        candidates = []
        for idx, card in enumerate(cards):
            info = _serialize_basic_card(card)
            info["index"] = idx
            candidates.append(info)

        prompt_data = {
            "kind": "order_cards_for_trunk",
            "title": f"{source + ': ' if source else ''}Order Cards on Top of Trunk",
            "message": (
                "Arrange these cards from Top (drawn first) to Bottom "
                "(drawn last)."
            ),
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> list[int]:
            if not isinstance(choice, list):
                raise InvalidActionError("Order must be a list of indices")
            if any(not _is_int(idx) for idx in choice):
                raise InvalidActionError("Order must contain integer indices")
            if sorted(choice) != list(range(count)):
                raise InvalidActionError(
                    f"Order must be a permutation of 0..{count - 1}"
                )
            return list(choice)

        return self._session._await_human_choice(game, prompt_data, validate)

    def choose_cards_for_trunk(
        self,
        game: Game,
        player_index: int,
        cards: Sequence[CardInstance],
    ) -> Sequence[int]:
        count = len(cards)
        if count == 0:
            return ()
        source = self._active_title(game)
        candidates = []
        for idx, card in enumerate(cards):
            info = _serialize_basic_card(card)
            info["index"] = idx
            candidates.append(info)

        prompt_data = {
            "kind": "choose_cards_for_trunk",
            "title": f"{source + ': ' if source else ''}Choose Cards for Trunk",
            "message": "Select zero or more cards to return to the Trunk.",
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> list[int]:
            if not isinstance(choice, list):
                raise InvalidActionError("Selection must be a list of indices")
            if any(not _is_int(idx) or not (0 <= idx < count) for idx in choice):
                raise InvalidActionError("Selection contains an invalid index")
            if len(set(choice)) != len(choice):
                raise InvalidActionError("Duplicate index in selection")
            return list(choice)

        return self._session._await_human_choice(game, prompt_data, validate)

    def order_daily_conditions(
        self,
        game: Game,
        player_index: int,
        cards: Sequence[DailyCondition],
    ) -> Sequence[int]:
        count = len(cards)
        if count == 0:
            return ()
        source = self._active_title(game)
        candidates = [
            {
                "index": idx,
                "title": cond.title,
                "effect": cond.effect,
            }
            for idx, cond in enumerate(cards)
        ]
        prompt_data = {
            "kind": "order_daily_conditions",
            "title": f"{source + ': ' if source else ''}Order Upcoming Daily Conditions",
            "message": (
                "Privately arrange these upcoming Daily Conditions from "
                "Next Day (top) to Later."
            ),
            "candidates": candidates,
            "source_card": source or None,
        }

        def validate(choice: Any) -> list[int]:
            if not isinstance(choice, list):
                raise InvalidActionError("Order must be a list of indices")
            if any(not _is_int(idx) for idx in choice):
                raise InvalidActionError("Order must contain integer indices")
            if sorted(choice) != list(range(count)):
                raise InvalidActionError(
                    f"Order must be a permutation of 0..{count - 1}"
                )
            return list(choice)

        return self._session._await_human_choice(game, prompt_data, validate)


class GameSession:
    """Runs a 4-player game (1 human + 3 CPUs) on a background thread."""

    def __init__(
        self,
        *,
        ai_preset: str = "iridium",
        human_seat: int = 0,
        characters: bool = False,
        daily_conditions: bool = False,
        seed: int | None = None,
        deck: list[CardInstance] | None = None,
        game_setup_hook: Callable[[ObservableGame], None] | None = None,
    ) -> None:
        if ai_preset not in AI_PRESETS:
            raise ValueError(f"Unknown AI preset: {ai_preset}")
        if not (0 <= human_seat < PLAYER_COUNT):
            raise ValueError(f"human_seat must be in 0..{PLAYER_COUNT - 1}")

        self.ai_preset = ai_preset
        self.human_seat = human_seat
        self.characters = characters
        self.daily_conditions = daily_conditions
        self.seed = seed if seed is not None else random.SystemRandom().randrange(
            1, 10_000_000
        )

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._aborted = False
        self._status = "thinking"  # "thinking" | "waiting" | "finished" | "error"
        self._error_message: str | None = None
        self._events: list[dict[str, Any]] = []
        self._next_event_id = 1
        self._prompt_seq = 0
        self._active_prompt: dict[str, Any] | None = None
        self._pending_validator: Callable[[Any], Any] | None = None
        self._pending_response: Any = None
        self._has_response = False

        rng = random.Random(self.seed)
        _, ai_cls = AI_PRESETS[ai_preset]
        ais: list[PlayerAI] = []
        with _AI_INIT_LOCK:
            for seat in range(PLAYER_COUNT):
                if seat == human_seat:
                    ais.append(HumanAI(self))
                else:
                    ais.append(ai_cls(random.Random(rng.getrandbits(64))))

        game_deck = (
            list(deck)
            if deck is not None
            else create_default_deck(daily_conditions=daily_conditions)
        )
        self._game = ObservableGame(
            game_deck,
            ais,
            rng,
            daily_conditions=daily_conditions,
            characters=characters,
        )
        self._game.attach_observer(self._append_event, human_seat)
        for seat in range(PLAYER_COUNT):
            if seat == human_seat:
                self._game.players[seat].name = f"You (P{seat + 1})"
            else:
                self._game.players[seat].name = (
                    f"CPU {seat + 1} ({AI_PRESETS[ai_preset][0].split()[0]})"
                )

        if game_setup_hook is not None:
            game_setup_hook(self._game)

        self._cached_snapshot: dict[str, Any] = self._build_snapshot_unlocked(
            status="thinking", prompt=None, error=None
        )
        self._thread = threading.Thread(
            target=self._run_game,
            name=f"thenos-ui-session-{self.seed}",
            daemon=True,
        )
        self._thread.start()

    def _append_event(self, message: str) -> None:
        with self._lock:
            self._events.append(
                {"id": self._next_event_id, "text": message}
            )
            self._next_event_id += 1
            if len(self._events) > _MAX_EVENTS:
                self._events = self._events[-_MAX_EVENTS:]

    def _build_snapshot_unlocked(
        self,
        *,
        status: str,
        prompt: dict[str, Any] | None,
        error: str | None,
    ) -> dict[str, Any]:
        game = self._game
        human_seat = self.human_seat
        human_player = game.players[human_seat]

        playable_set = set(game.playable_hand_indices(human_seat))
        hand_payload: list[dict[str, Any]] = []
        for idx, card in enumerate(human_player.hand):
            info = _serialize_basic_card(card)
            eff_cost = game.energy_cost(human_seat, card)
            can_play_rule = card.effective_behavior.can_play(
                game, human_player, card
            )
            if not can_play_rule:
                reason = "Play restriction not met"
            elif eff_cost > human_player.energy:
                reason = f"Needs {eff_cost} Energy (have {human_player.energy})"
            else:
                reason = None
            info.update(
                {
                    "hand_index": idx,
                    "effective_cost": eff_cost,
                    "playable": idx in playable_set,
                    "unplayable_reason": reason,
                }
            )
            hand_payload.append(info)

        copied_titles = game._copied_titles or {}
        players_payload: list[dict[str, Any]] = []
        for idx, player in enumerate(game.players):
            played_payload = []
            projected_today = 0
            for card in player.played_today:
                c_fun = game.card_fun(idx, card)
                if game._phase != "end_day":
                    projected_today += c_fun
                c_info = _serialize_basic_card(card)
                c_info.update(
                    {
                        "current_fun": c_fun,
                        "copied_from": copied_titles.get(card.instance_id),
                        "markers": _format_card_markers(game, card),
                    }
                )
                played_payload.append(c_info)

            tomorrow_payload = []
            for card in player.tomorrow_cards:
                c_info = _serialize_basic_card(card)
                c_info.update(
                    {
                        "copied_from": copied_titles.get(card.instance_id),
                        "markers": _format_card_markers(game, card),
                    }
                )
                tomorrow_payload.append(c_info)

            players_payload.append(
                {
                    "player_index": idx,
                    "name": player.name,
                    "is_human": idx == human_seat,
                    "is_starting_player": idx == game.starting_player,
                    "character": (
                        {
                            "title": player.character.title,
                            "effect": player.character.effect,
                        }
                        if player.character is not None
                        else None
                    ),
                    "energy": player.energy,
                    "fun": player.fun,
                    "projected_today_fun": projected_today,
                    "asleep": player.asleep,
                    "skipped_turns": player.skipped_turns,
                    "hand_count": len(player.hand),
                    "hand": hand_payload if idx == human_seat else None,
                    "played_today": played_payload,
                    "tomorrow_cards": tomorrow_payload,
                }
            )

        suitcase_payload = []
        for idx, card in enumerate(game.suitcase):
            s_info = _serialize_basic_card(card)
            s_info["index"] = idx
            s_info["marked"] = bool(
                card.markers and card.markers.get("energy_cube")
            )
            suitcase_payload.append(s_info)

        discard_payload = [_serialize_basic_card(c) for c in game.discard]

        daily_condition_payload = None
        if game.daily_conditions and game.daily_condition is not None:
            daily_condition_payload = {
                "title": game.daily_condition.title,
                "effect": game.daily_condition.effect,
            }

        known_conditions_payload = None
        if game.daily_conditions:
            known_conditions_payload = [
                {"title": cond.title, "effect": cond.effect}
                if cond is not None
                else None
                for cond in game.known_daily_conditions(human_seat)
            ]

        standings = None
        if status == "finished":
            scores = [p.fun for p in game.players]
            shares = fractional_wins(scores)
            standings = sorted(
                [
                    {
                        "player_index": i,
                        "name": game.players[i].name,
                        "is_human": i == human_seat,
                        "fun": scores[i],
                        "win_share": shares[i],
                        "is_winner": shares[i] > 0.0,
                    }
                    for i in range(PLAYER_COUNT)
                ],
                key=lambda row: (-row["fun"], row["player_index"]),
            )

        return {
            "status": status,
            "error": error,
            "day": game.day,
            "days_per_game": DAYS_PER_GAME,
            "phase": game._phase,
            "human_seat": human_seat,
            "ai_preset": self.ai_preset,
            "seed": self.seed,
            "characters_enabled": self.characters,
            "daily_conditions_enabled": self.daily_conditions,
            "daily_condition": daily_condition_payload,
            "known_conditions": known_conditions_payload,
            "starting_player": game.starting_player,
            "trunk_count": len(game.trunk),
            "discard_count": len(game.discard),
            "discard_pile": discard_payload,
            "suitcase": suitcase_payload,
            "players": players_payload,
            "prompt": prompt,
            "last_day_summary": game._last_day_summary,
            "standings": standings,
        }

    def _run_game(self) -> None:
        try:
            self._game.run()
        except _SessionAborted:
            return
        except Exception as exc:
            with self._cond:
                self._status = "error"
                self._error_message = f"{type(exc).__name__}: {exc}"
                self._active_prompt = None
                self._pending_validator = None
                self._cached_snapshot = self._build_snapshot_unlocked(
                    status="error", prompt=None, error=self._error_message
                )
                self._cond.notify_all()
            return

        with self._cond:
            self._status = "finished"
            self._active_prompt = None
            self._pending_validator = None
            self._cached_snapshot = self._build_snapshot_unlocked(
                status="finished", prompt=None, error=None
            )
            self._cond.notify_all()

    def _await_human_choice(
        self,
        game: Game,
        prompt_data: dict[str, Any],
        validator: Callable[[Any], Any],
    ) -> Any:
        with self._cond:
            if self._aborted:
                raise _SessionAborted()
            self._prompt_seq += 1
            prompt = dict(prompt_data)
            prompt["prompt_id"] = self._prompt_seq
            self._active_prompt = prompt
            self._pending_validator = validator
            self._has_response = False
            self._pending_response = None
            self._status = "waiting"
            self._cached_snapshot = self._build_snapshot_unlocked(
                status="waiting", prompt=prompt, error=None
            )
            self._cond.notify_all()

            while not self._has_response and not self._aborted:
                self._cond.wait()

            if self._aborted:
                raise _SessionAborted()

            result = self._pending_response
            self._has_response = False
            self._pending_response = None
            self._status = "thinking"
            self._cond.notify_all()
            return result

    def wait_for_idle(self, timeout: float = 0.5) -> dict[str, Any]:
        """Wait briefly for the game to reach a prompt, finish, or error."""
        with self._cond:
            if self._status == "thinking":
                self._cond.wait_for(
                    lambda: self._status != "thinking" or self._aborted,
                    timeout=timeout,
                )
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        snap = dict(self._cached_snapshot)
        if self._status == "thinking":
            snap["status"] = "thinking"
            snap["prompt"] = None
        snap["events"] = list(self._events)
        return snap

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe serialized snapshot of the current session."""
        with self._lock:
            return self._snapshot_locked()

    def submit_action(
        self,
        prompt_id: int,
        choice: Any,
        *,
        wait_timeout: float = 0.5,
    ) -> dict[str, Any]:
        """Validate and submit a human decision, then wait briefly for next state."""
        with self._cond:
            if self._aborted:
                raise StalePromptError("Session has been aborted")
            if self._status != "waiting" or self._active_prompt is None:
                raise StalePromptError("Game is not waiting for player input")
            if prompt_id != self._active_prompt["prompt_id"]:
                raise StalePromptError(
                    f"Stale prompt_id {prompt_id}; active prompt is "
                    f"{self._active_prompt['prompt_id']}"
                )
            assert self._pending_validator is not None
            validated = self._pending_validator(choice)
            self._pending_response = validated
            self._has_response = True
            self._active_prompt = None
            self._pending_validator = None
            self._status = "thinking"
            self._cond.notify_all()

            self._cond.wait_for(
                lambda: self._status != "thinking" or self._aborted,
                timeout=wait_timeout,
            )
            return self._snapshot_locked()

    def abort(self) -> None:
        """Stop the game session cleanly and join the background thread."""
        with self._cond:
            self._aborted = True
            self._cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
