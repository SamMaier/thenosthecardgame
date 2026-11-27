"""Run batches of games and aggregate balance statistics."""

from __future__ import annotations

import csv
import gc
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Mapping, Sequence

from thenos.ais import (
    ArgonbrainAI,
    BerylliumbrainAI,
    CarbonAI,
    GalaxybrainAI,
    GreedyAI,
    HydrogenAI,
    IridiumAI,
    OsmiumAI,
    PlannerAI,
    PlayerAI,
    RandomAI,
)
from thenos.cards.catalog import CARD_REGISTRY, create_default_deck
from thenos.characters import CHARACTERS
from thenos.game import Game, PLAYER_COUNT
from thenos.daily_conditions import DAILY_CONDITIONS


AIFactory = Callable[[random.Random], PlayerAI]


@dataclass(frozen=True, slots=True)
class Competitor:
    """A named AI factory occupying one seat in every simulated game."""

    name: str
    factory: AIFactory


@dataclass(slots=True)
class AIStatistics:
    games: int = 0
    score_total: int = 0
    win_credit: float = 0.0
    outright_wins: int = 0
    shared_wins: int = 0

    @property
    def average_score(self) -> float:
        return self.score_total / self.games if self.games else 0.0

    @property
    def win_rate(self) -> float:
        """Fractional win rate, with tied winners splitting one win."""
        return self.win_credit / self.games if self.games else 0.0


@dataclass(slots=True)
class CardStatistics:
    free_pick_offers: int = 0
    free_picks: int = 0
    offers: int = 0
    picks: int = 0
    acquisitions: int = 0
    plays: int = 0
    plays_without_acquisition: int = 0
    win_credit_when_picked: float = 0.0
    win_credit_when_acquired: float = 0.0
    player_games_with_card: int = 0
    win_credit_when_first_seen: float = 0.0
    player_games_first_seen: int = 0
    fun_total_with_card: int = 0
    player_games_without_card: int = 0
    fun_total_without_card: int = 0

    @property
    def free_pick_rate(self) -> float:
        return (
            self.free_picks / self.free_pick_offers
            if self.free_pick_offers
            else 0.0
        )

    @property
    def pick_rate(self) -> float:
        return self.picks / self.offers if self.offers else 0.0

    @property
    def play_rate(self) -> float:
        denominator = self.acquisitions + self.plays_without_acquisition
        return self.plays / denominator if denominator else 0.0

    @property
    def win_rate_when_picked(self) -> float:
        return self.win_credit_when_picked / self.picks if self.picks else 0.0

    @property
    def win_rate_when_acquired(self) -> float:
        return (
            self.win_credit_when_acquired / self.player_games_with_card
            if self.player_games_with_card
            else 0.0
        )

    @property
    def win_rate(self) -> float:
        """Fractional win rate among player-games that acquired this card."""
        return self.win_rate_when_acquired

    @property
    def first_seen_win_rate(self) -> float:
        """Fractional win rate for the first player offered a Suitcase card."""
        return (
            self.win_credit_when_first_seen / self.player_games_first_seen
            if self.player_games_first_seen
            else 0.0
        )

    @property
    def fun_added(self) -> float:
        """Final-Fun difference for player-games with versus without the card."""
        if not self.player_games_with_card or not self.player_games_without_card:
            return 0.0
        fun_with = self.fun_total_with_card / self.player_games_with_card
        fun_without = self.fun_total_without_card / self.player_games_without_card
        return fun_with - fun_without


@dataclass(slots=True)
class SimulationReport:
    games: int
    cards: dict[str, CardStatistics] = field(default_factory=dict)
    score_totals: Counter[str] = field(default_factory=Counter)
    ais: dict[str, AIStatistics] = field(default_factory=dict)
    daily_conditions: bool = False
    condition_days: Counter[str] = field(default_factory=Counter)
    condition_fun: Counter[str] = field(default_factory=Counter)
    characters: bool = False
    character_games: Counter[str] = field(default_factory=Counter)
    character_fun: Counter[str] = field(default_factory=Counter)
    character_win_credit: Counter[str] = field(default_factory=Counter)

    def condition_rows(self) -> list[dict[str, int | float | str | None]]:
        """Observed net daily Fun per player, relative to all condition-days.

        Includes immediate and end-day Fun. This is an association, not a
        counterfactual estimate of how much the condition itself caused.
        """
        if not self.daily_conditions:
            return []
        total_player_days = PLAYER_COUNT * sum(self.condition_days.values())
        total_fun = sum(self.condition_fun.values())
        baseline = total_fun / total_player_days if total_player_days else None
        rows = []
        for condition in DAILY_CONDITIONS:
            days = self.condition_days[condition.title]
            player_days = PLAYER_COUNT * days
            fun = self.condition_fun[condition.title]
            average = fun / player_days if player_days else None
            rows.append({
                "condition": condition.title,
                "days": days,
                "player_days": player_days,
                "fun_total": fun,
                "average_daily_fun": average,
                "overall_player_days": total_player_days,
                "overall_fun_total": total_fun,
                "overall_average_daily_fun": baseline,
                "fun_difference": average - baseline if average is not None and baseline is not None else None,
            })
        return rows

    def character_rows(self) -> list[dict[str, int | float | str | None]]:
        """Final results for player-games assigned each character."""
        if not self.characters:
            return []
        overall_games = sum(self.character_games.values())
        overall_fun = sum(self.character_fun.values())
        overall_average = overall_fun / overall_games if overall_games else None
        rows = []
        for character in CHARACTERS:
            games = self.character_games[character.title]
            fun = self.character_fun[character.title]
            win_credit = self.character_win_credit[character.title]
            average = fun / games if games else None
            rows.append({
                "character": character.title,
                "player_games": games,
                "fun_total": fun,
                "average_fun": average,
                "win_credit": win_credit,
                "win_rate": win_credit / games if games else None,
                "overall_player_games": overall_games,
                "overall_fun_total": overall_fun,
                "overall_average_fun": overall_average,
                "fun_difference": average - overall_average if average is not None and overall_average is not None else None,
            })
        return rows

    def rows(self) -> list[dict[str, int | float | str]]:
        return [
            {
                "card": title,
                "free_pick_rate": stats.free_pick_rate,
                "win_rate": stats.win_rate,
                "fun_added": stats.fun_added,
                "play_rate": stats.play_rate,
                "win_credit_when_acquired": stats.win_credit_when_acquired,
                "first_seen_win_rate": stats.first_seen_win_rate,
            }
            for title, stats in sorted(self.cards.items())
        ]


def write_report_csv(
    report: SimulationReport,
    output: str | Path,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Persist card CSV and any enabled optional-effect companion CSVs.

    Each file is replaced atomically before returning to human formatting.
    """
    destination = Path(output)
    rows = report.rows()
    if not rows:
        raise ValueError("simulation report contains no card rows")
    run_metadata = dict(metadata or {})
    run_metadata["daily_conditions"] = report.daily_conditions
    run_metadata["characters"] = report.characters
    condition_rows = report.condition_rows()
    character_rows = report.character_rows()
    # Validate every schema before replacing any file.
    for table in (condition_rows, character_rows):
        if table and set(run_metadata).intersection(table[0]):
            raise ValueError("metadata duplicates report fields")
    _write_rows_csv(destination, rows, {})
    if condition_rows:
        _write_rows_csv(condition_report_path(destination), condition_rows, run_metadata)
    if character_rows:
        _write_rows_csv(character_report_path(destination), character_rows, run_metadata)
    return destination


def condition_report_path(output: str | Path) -> Path:
    destination = Path(output)
    return destination.with_name(f"{destination.stem}.daily_conditions.csv")


def character_report_path(output: str | Path) -> Path:
    destination = Path(output)
    return destination.with_name(f"{destination.stem}.characters.csv")


def _write_rows_csv(destination: Path, rows: list[dict], run_metadata: dict) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    duplicate_fields = set(run_metadata).intersection(rows[0])
    if duplicate_fields:
        duplicates = ", ".join(sorted(duplicate_fields))
        raise ValueError(f"metadata duplicates report fields: {duplicates}")
    fieldnames = [*run_metadata, *rows[0]]

    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({**run_metadata, **row})
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(destination)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return destination


@dataclass(frozen=True, slots=True)
class _GameJob:
    seed: int
    competitors: tuple[Competitor, ...]
    daily_conditions: bool = False
    characters: bool = False


@dataclass(frozen=True, slots=True)
class _PlayerOutcome:
    player_name: str
    competitor_name: str
    fun: int
    win_share: float
    picked_cards: Counter[str]
    acquired_cards: Counter[str]
    first_seen_cards: Counter[str] = field(default_factory=Counter)
    character_name: str | None = None


@dataclass(frozen=True, slots=True)
class _GameOutcome:
    free_pick_offers: Counter[str]
    free_picks: Counter[str]
    suitcase_offers: Counter[str]
    suitcase_picks: Counter[str]
    card_acquisitions: Counter[str]
    card_plays: Counter[str]
    card_plays_without_acquisition: Counter[str]
    players: tuple[_PlayerOutcome, ...]
    condition_days: Counter[str] = field(default_factory=Counter)
    condition_fun: Counter[str] = field(default_factory=Counter)


_WORKER_GAMES_RUN = 0


def _run_game(job: _GameJob) -> _GameOutcome:
    """Run one self-contained game; safe to call in a worker process."""
    global _WORKER_GAMES_RUN
    from thenos.ais.hydrogen import _HYDROGEN_ISTANBUL_CACHE

    if _HYDROGEN_ISTANBUL_CACHE:
        _HYDROGEN_ISTANBUL_CACHE.clear()
    game_rng = random.Random(job.seed)
    ais = [
        competitor.factory(random.Random(game_rng.getrandbits(64)))
        for competitor in job.competitors
    ]
    game = Game(
        create_default_deck(daily_conditions=job.daily_conditions),
        ais,
        game_rng,
        daily_conditions=job.daily_conditions,
        characters=job.characters,
    )
    was_gc = gc.isenabled()
    if was_gc:
        gc.disable()
    try:
        result = game.run()
    finally:
        if was_gc:
            gc.enable()
    outcome = _GameOutcome(
        condition_days=game.stats.condition_days,
        condition_fun=game.stats.condition_fun,
        free_pick_offers=game.stats.free_pick_offers,
        free_picks=game.stats.free_picks,
        suitcase_offers=game.stats.suitcase_offers,
        suitcase_picks=game.stats.suitcase_picks,
        card_acquisitions=game.stats.card_acquisitions,
        card_plays=game.stats.card_plays,
        card_plays_without_acquisition=(
            game.stats.card_plays_without_acquisition
        ),
        players=tuple(
            _PlayerOutcome(
                player_name=player.name,
                competitor_name=competitor.name,
                fun=player.fun,
                win_share=win_share,
                picked_cards=player.picked_cards,
                acquired_cards=player.acquired_cards,
                first_seen_cards=first_seen_cards,
                character_name=(
                    player.character.title if player.character else None
                ),
            )
            for player, win_share, competitor, first_seen_cards in zip(
                game.players,
                result.win_shares,
                job.competitors,
                game.stats.first_seen_by_player,
                strict=True,
            )
        ),
    )
    del game, ais, result
    _WORKER_GAMES_RUN += 1
    if (_WORKER_GAMES_RUN & 63) == 0:
        if (_WORKER_GAMES_RUN & 511) == 0:
            gc.collect()
        else:
            gc.collect(1)
    return outcome


def _merge_outcome(report: SimulationReport, outcome: _GameOutcome) -> None:
    report.condition_days.update(outcome.condition_days)
    report.condition_fun.update(outcome.condition_fun)
    titles = set(outcome.free_pick_offers)
    titles.update(outcome.free_picks)
    titles.update(outcome.suitcase_offers)
    titles.update(outcome.suitcase_picks)
    titles.update(outcome.card_acquisitions)
    titles.update(outcome.card_plays)
    titles.update(outcome.card_plays_without_acquisition)
    for player in outcome.players:
        titles.update(player.picked_cards)
        titles.update(player.acquired_cards)
        titles.update(
            title
            for title, count in player.first_seen_cards.items()
            if count > 0
        )
    for title in titles:
        stats = report.cards.setdefault(title, CardStatistics())
        stats.free_pick_offers += outcome.free_pick_offers[title]
        stats.free_picks += outcome.free_picks[title]
        stats.offers += outcome.suitcase_offers[title]
        stats.picks += outcome.suitcase_picks[title]
        stats.acquisitions += outcome.card_acquisitions[title]
        stats.plays += outcome.card_plays[title]
        stats.plays_without_acquisition += (
            outcome.card_plays_without_acquisition[title]
        )

    for player in outcome.players:
        for title, copies_picked in player.picked_cards.items():
            report.cards[title].win_credit_when_picked += (
                player.win_share * copies_picked
            )
        for title, first_seen_count in player.first_seen_cards.items():
            if first_seen_count > 0:
                first_seen_stats = report.cards[title]
                first_seen_stats.player_games_first_seen += 1
                first_seen_stats.win_credit_when_first_seen += player.win_share
        acquired_titles = {
            title
            for title, copies in player.acquired_cards.items()
            if copies > 0
        }
        for title, stats in report.cards.items():
            if title in acquired_titles:
                stats.player_games_with_card += 1
                stats.win_credit_when_acquired += player.win_share
                stats.fun_total_with_card += player.fun
            else:
                stats.player_games_without_card += 1
                stats.fun_total_without_card += player.fun

        ai_stats = report.ais.setdefault(player.competitor_name, AIStatistics())
        ai_stats.games += 1
        ai_stats.score_total += player.fun
        ai_stats.win_credit += player.win_share
        ai_stats.outright_wins += player.win_share == 1.0
        ai_stats.shared_wins += 0.0 < player.win_share < 1.0
        report.score_totals[player.player_name] += player.fun
        if player.character_name is not None:
            report.character_games[player.character_name] += 1
            report.character_fun[player.character_name] += player.fun
            report.character_win_credit[player.character_name] += player.win_share


def simulate_games(
    games: int,
    seed: int | None = None,
    competitors: Sequence[Competitor] | None = None,
    *,
    rotate_seats: bool = False,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run games and aggregate card and AI results.

    With no competitors supplied this preserves the original four-random-AI
    simulation. Named duplicate competitors are aggregated, which makes a
    three-Random-versus-one-Greedy report concise. Optional seat rotation
    removes fixed first-seat bias from head-to-head experiments. Set ``workers``
    above one to distribute games across processes and use multiple CPU cores.
    Parallel competitor factories must be picklable (normally a top-level class
    or function).
    """
    if games < 1:
        raise ValueError("games must be positive")
    if competitors is None:
        competitors = tuple(
            Competitor(f"Player {index + 1}", RandomAI)
            for index in range(PLAYER_COUNT)
        )
    else:
        competitors = tuple(competitors)
    if len(competitors) != PLAYER_COUNT:
        raise ValueError(f"The Nos requires exactly {PLAYER_COUNT} competitors")
    if workers < 1:
        raise ValueError("workers must be positive")

    master_rng = random.Random(seed)
    report = SimulationReport(
        games=games,
        daily_conditions=daily_conditions,
        characters=characters,
        cards={
            card.title: CardStatistics()
            for card in CARD_REGISTRY.values()
        },
    )
    jobs: list[_GameJob] = []
    for game_number in range(games):
        if rotate_seats:
            offset = game_number % PLAYER_COUNT
            seated_competitors = (
                competitors[offset:] + competitors[:offset]
            )
        else:
            seated_competitors = competitors
        jobs.append(
            _GameJob(
                master_rng.getrandbits(64),
                seated_competitors,
                daily_conditions,
                characters,
            )
        )

    progress_interval = 8 if games <= 100 else 64
    completed_games = 0
    if workers == 1:
        outcomes = map(_run_game, jobs)
        for outcome in outcomes:
            _merge_outcome(report, outcome)
            completed_games += 1
            if completed_games % progress_interval == 0:
                print(f"Run {completed_games} complete", flush=True)
    else:
        if any(
            isinstance(c.factory, type) and issubclass(c.factory, IridiumAI)
            for c in competitors
        ):
            from thenos.ais.iridium import _ensure_iridium_caches

            _ensure_iridium_caches()
        elif any(
            isinstance(c.factory, type) and issubclass(c.factory, OsmiumAI)
            for c in competitors
        ):
            from thenos.ais.osmium import _ensure_osmium_caches

            _ensure_osmium_caches()
        elif any(
            isinstance(c.factory, type) and issubclass(c.factory, HydrogenAI)
            for c in competitors
        ):
            from thenos.ais.hydrogen import (
                _ensure_hydrogen_caches,
                _get_hydrogen_sim_game_cls,
            )

            _ensure_hydrogen_caches()
            _get_hydrogen_sim_game_cls()
        with ProcessPoolExecutor(
            max_workers=min(workers, games, os.cpu_count() or workers)
        ) as executor:
            future_indices = {
                executor.submit(_run_game, job): index
                for index, job in enumerate(jobs)
            }
            completed_outcomes: dict[int, _GameOutcome] = {}
            next_index = 0
            for future in as_completed(future_indices):
                index = future_indices[future]
                completed_outcomes[index] = future.result()
                completed_games += 1
                if completed_games % progress_interval == 0:
                    print(f"Run {completed_games} complete", flush=True)

                # Merge in submission order so parallel reports retain the
                # exact same floating-point accumulation order as serial runs.
                while next_index in completed_outcomes:
                    _merge_outcome(
                        report, completed_outcomes.pop(next_index)
                    )
                    next_index += 1

    return report


def simulate_greedy_vs_random(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Greedy AI against three Random AIs."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Greedy", GreedyAI),
            Competitor("Random", RandomAI),
            Competitor("Random", RandomAI),
            Competitor("Random", RandomAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


def simulate_four_carbon(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated four-Carbon card-data batch."""
    return simulate_games(
        games,
        seed,
        tuple(
            Competitor("Carbon", CarbonAI)
            for _ in range(PLAYER_COUNT)
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_four_carbonbrain = simulate_four_carbon


def simulate_four_hydrogen(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated four-Hydrogen card-data batch."""
    return simulate_games(
        games,
        seed,
        tuple(
            Competitor("Hydrogen", HydrogenAI)
            for _ in range(PLAYER_COUNT)
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_four_hydrogenbrain = simulate_four_hydrogen


def simulate_two_hydrogen_two_carbon(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated two-Hydrogen, two-Carbon card-data batch."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Hydrogen", HydrogenAI),
            Competitor("Carbon", CarbonAI),
            Competitor("Hydrogen", HydrogenAI),
            Competitor("Carbon", CarbonAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_two_hydrogenbrain_two_carbonbrain = simulate_two_hydrogen_two_carbon


def simulate_four_iridium(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 32,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run the standard seat-rotated four-Iridium card-data batch."""
    return simulate_games(
        games,
        seed,
        tuple(
            Competitor("Iridium", IridiumAI)
            for _ in range(PLAYER_COUNT)
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_four_iridiumbrain = simulate_four_iridium


def simulate_two_iridium_two_osmium(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated two-Iridium, two-Osmium matchup batch."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Iridium", IridiumAI),
            Competitor("Osmium", OsmiumAI),
            Competitor("Iridium", IridiumAI),
            Competitor("Osmium", OsmiumAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_two_iridiumbrain_two_osmiumbrain = simulate_two_iridium_two_osmium


def simulate_four_osmium(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 32,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated four-Osmium card-data batch."""
    return simulate_games(
        games,
        seed,
        tuple(
            Competitor("Osmium", OsmiumAI)
            for _ in range(PLAYER_COUNT)
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_four_osmiumbrain = simulate_four_osmium


def simulate_two_osmium_two_hydrogen(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated two-Osmium, two-Hydrogen card-data batch."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Osmium", OsmiumAI),
            Competitor("Hydrogen", HydrogenAI),
            Competitor("Osmium", OsmiumAI),
            Competitor("Hydrogen", HydrogenAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_two_osmiumbrain_two_hydrogenbrain = simulate_two_osmium_two_hydrogen


def simulate_four_beryllium(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated four-Beryllium batch."""
    return simulate_games(
        games,
        seed,
        tuple(
            Competitor("Beryllium", BerylliumbrainAI)
            for _ in range(PLAYER_COUNT)
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_four_berylliumbrain = simulate_four_beryllium


def simulate_four_argonbrain(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated four-Argonbrain batch."""
    return simulate_games(
        games,
        seed,
        tuple(
            Competitor("Argonbrain", ArgonbrainAI)
            for _ in range(PLAYER_COUNT)
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


def simulate_four_galaxybrain(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-rotated four-Galaxybrain batch."""
    return simulate_games(
        games,
        seed,
        tuple(
            Competitor("Galaxybrain", GalaxybrainAI)
            for _ in range(PLAYER_COUNT)
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


def simulate_planner_vs_greedy(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Planner against three Greedy AIs."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Planner", PlannerAI),
            Competitor("Greedy", GreedyAI),
            Competitor("Greedy", GreedyAI),
            Competitor("Greedy", GreedyAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


def simulate_carbon_vs_planner(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Carbon against three Planners."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Carbon", CarbonAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_carbonbrain_vs_planner = simulate_carbon_vs_planner


def simulate_hydrogen_vs_planner(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Hydrogen against three Planners."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Hydrogen", HydrogenAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_hydrogenbrain_vs_planner = simulate_hydrogen_vs_planner


def simulate_iridium_vs_planner(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Iridium against three Planners."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Iridium", IridiumAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_iridiumbrain_vs_planner = simulate_iridium_vs_planner


def simulate_osmium_vs_planner(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Osmium against three Planners."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Osmium", OsmiumAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_osmiumbrain_vs_planner = simulate_osmium_vs_planner


def simulate_beryllium_vs_planner(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Beryllium against three Planners."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Beryllium", BerylliumbrainAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


simulate_berylliumbrain_vs_planner = simulate_beryllium_vs_planner


def simulate_argonbrain_vs_planner(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Argonbrain against three Planners."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Argonbrain", ArgonbrainAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )


def simulate_galaxybrain_vs_planner(
    games: int,
    seed: int | None = None,
    *,
    workers: int = 16,
    daily_conditions: bool = False,
    characters: bool = False,
) -> SimulationReport:
    """Run a seat-balanced match of one Galaxybrain against three Planners."""
    return simulate_games(
        games,
        seed,
        (
            Competitor("Galaxybrain", GalaxybrainAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
            Competitor("Planner", PlannerAI),
        ),
        rotate_seats=True,
        workers=workers,
        daily_conditions=daily_conditions,
        characters=characters,
    )
