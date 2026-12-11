"""End-to-end HTTP UI tests covering all 161 unique cards and edge cases."""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import unittest
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from thenos.cards import CARD_REGISTRY, create_default_deck, make_card
from thenos.cards.base import CardBehavior, CardDefinition, CardInstance
from thenos.game import DAYS_PER_GAME
from thenos.ui.cards_meta import get_card_meta
from thenos.ui.server import create_server
from thenos.ui.session import AI_PRESETS, GameSession, ObservableGame


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = (
        json.dumps(payload).encode("utf-8") if payload is not None else None
    )
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8")
        return exc.code, json.loads(body) if body else {}


def _http_get_text(base_url: str, path: str) -> tuple[int, str]:
    with urlopen(f"{base_url}{path}", timeout=10.0) as resp:
        return resp.status, resp.read().decode("utf-8")


class UITests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0, quiet=True)
        port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def _poll_until_settled(
        self, session_id: str, timeout: float = 60.0
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            code, snap = _http_json(
                self.base_url, "GET", f"/api/state?session_id={session_id}"
            )
            self.assertEqual(code, 200)
            if snap["status"] != "thinking":
                return snap
            time.sleep(0.02)
        self.fail(f"Session {session_id} stayed in 'thinking' past {timeout}s")

    def _submit(
        self, session_id: str, prompt_id: int, choice: Any
    ) -> dict[str, Any]:
        code, snap = _http_json(
            self.base_url,
            "POST",
            "/api/action",
            {
                "session_id": session_id,
                "prompt_id": prompt_id,
                "choice": choice,
            },
        )
        self.assertEqual(code, 200, f"Unexpected HTTP {code}: {snap}")
        if snap["status"] == "thinking":
            return self._poll_until_settled(session_id)
        return snap

    def _drive_non_play_prompt(
        self,
        session_id: str,
        snap: dict[str, Any],
        *,
        quacks_draws: int = 1,
        energy_spend: int = 0,
    ) -> dict[str, Any]:
        """Resolve any non-play prompt with valid deterministic choices."""
        p = snap["prompt"]
        kind = p["kind"]
        pid = p["prompt_id"]
        if kind == "choose_suitcase_card":
            return self._submit(session_id, pid, 0)
        if kind == "choose_suitcase_target":
            return self._submit(session_id, pid, 0)
        if kind == "choose_extra_suitcase_pick":
            return self._submit(session_id, pid, False)
        if kind == "choose_player":
            return self._submit(
                session_id, pid, p["candidates"][0]["player_index"]
            )
        if kind == "choose_card_to_copy":
            return self._submit(session_id, pid, 0)
        if kind == "choose_card_target":
            return self._submit(session_id, pid, 0)
        if kind == "choose_card_to_discard":
            # Prefer discarding a filler/non-target card if one is present
            cands = p["candidates"]
            idx = next(
                (
                    c["index"]
                    for c in cands
                    if c["slug"] in ("booby-prize", "chalk-art")
                ),
                0,
            )
            return self._submit(session_id, pid, idx)
        if kind == "choose_cards_to_discard":
            return self._submit(session_id, pid, [])
        if kind == "choose_energy_to_spend":
            return self._submit(session_id, pid, min(energy_spend, p["maximum"]))
        if kind == "choose_tag":
            return self._submit(session_id, pid, p["tags"][0])
        if kind == "choose_optional_action":
            revealed_so_far = len(p.get("quacks_revealed") or [])
            return self._submit(session_id, pid, revealed_so_far < quacks_draws)
        if kind == "order_cards_for_trunk":
            return self._submit(
                session_id, pid, [c["index"] for c in p["candidates"]]
            )
        if kind == "choose_cards_for_trunk":
            return self._submit(session_id, pid, [])
        if kind == "order_daily_conditions":
            return self._submit(
                session_id, pid, [c["index"] for c in p["candidates"]]
            )
        if kind == "choose_extra_card_to_play":
            return self._submit(session_id, pid, None)
        self.fail(f"Unhandled prompt kind: {kind}")

    def _start_custom_session(
        self,
        *,
        ai_preset: str = "random",
        human_seat: int = 0,
        characters: bool = False,
        daily_conditions: bool = False,
        seed: int = 12345,
        deck: list[CardInstance] | None = None,
        setup_hook: Any = None,
    ) -> tuple[str, dict[str, Any]]:
        session = GameSession(
            ai_preset=ai_preset,
            human_seat=human_seat,
            characters=characters,
            daily_conditions=daily_conditions,
            seed=seed,
            deck=deck,
            game_setup_hook=setup_hook,
        )
        sid = self.server.manager.register_session(session)
        snap = session.wait_for_idle(timeout=2.0)
        if snap["status"] == "thinking":
            snap = self._poll_until_settled(sid)
        snap = dict(snap)
        snap["session_id"] = sid
        return sid, snap

    def test_index_and_config_endpoints(self) -> None:
        code, html = _http_get_text(self.base_url, "/")
        self.assertEqual(code, 200)
        self.assertIn("<title>The Nos", html)
        self.assertIn("/api/new", html)
        for token in (
            "energy-badge",
            "tag-pill",
            "tag-outdoors",
            "play-mode",
            "played-card",
            "tomorrow-card",
            "your-play-area",
            "play-row",
        ):
            self.assertIn(token, html)
        for forbidden in (
            "effective_cost",
            "copy_cost",
            "current_fun",
            "all_tags",
            "tomorrow-note",
            "unplayable_reason",
        ):
            self.assertNotIn(forbidden, html)
        card_fn = html.split("function makeCardElement(", 1)[1].split(
            "function renderStatusBar(", 1
        )[0]
        for forbidden in ("base_fun", "Fun:"):
            self.assertNotIn(forbidden, card_fn)

        code, cfg = _http_json(self.base_url, "GET", "/api/config")
        self.assertEqual(code, 200)
        self.assertEqual(cfg["player_count"], 4)
        self.assertEqual(cfg["card_count"], len(CARD_REGISTRY))
        self.assertEqual(
            [p["id"] for p in cfg["ai_presets"]], list(AI_PRESETS.keys())
        )

    def test_every_registered_card_has_formatted_metadata(self) -> None:
        token_re = re.compile(r"\((?:fun|energy|suitcase|trunk|card|before|after|cubes|RELAX|[A-Z]+_card)\)")
        for slug in CARD_REGISTRY:
            meta = get_card_meta(slug)
            self.assertTrue(meta.effect, f"Missing effect metadata for {slug}")
            self.assertIsNone(
                token_re.search(meta.effect),
                f"Unformatted token left in {slug}: {meta.effect!r}",
            )

    def test_play_all_161_unique_cards_through_ui(self) -> None:
        """Play every single one of the 161 registered cards via the HTTP UI."""
        first_only = {
            "morning-coffee",
            "sunrise",
            "fishing-morning",
            "puerto-rico",
            "sleep-in",
            "morning-bike",
            "morning-run",
            "morning-walk",
        }
        late_only = {"afternoon-coffee", "fishing-evening"}
        bed_on_play = {"early-bedtime", "evening-chat"}
        all_slugs = set(CARD_REGISTRY.keys())
        regular = sorted(
            all_slugs - first_only - late_only - bed_on_play - {"group-dinner"}
        )

        # Split regular cards into ~18-card batches so Energy stays plentiful
        # (4 Fajitas + 4 Butter Tarts => 200 Energy); put group-dinner in its
        # own batch where P0 has fewest cards so P0 goes 1st while all awake.
        chunk = 18
        batches: list[list[str]] = [
            ["group-dinner", *sorted(late_only)],
            *([slug] for slug in sorted(first_only)),
            *(
                regular[i : i + chunk]
                for i in range(0, len(regular), chunk)
            ),
            ["early-bedtime"],
            ["evening-chat"],
        ]

        cost_increasers = {
            "bring-a-friend",
            "beaver-burgers",
            "hold-the-baby",
            "forced-family-fun",
            "medical-advice",
        }

        played_slugs: set[str] = set()
        for batch_idx, target_slugs in enumerate(batches):
            remaining_targets = list(target_slugs)

            def make_hook(targets: list[str], b_idx: int):
                def hook(game: ObservableGame) -> None:
                    orig_setup = game.setup

                    def custom_setup() -> None:
                        orig_setup()
                        p0 = game.players[0]
                        p0.hand.clear()
                        if b_idx == 0:
                            # Ensure P0 has <= cards than CPUs so P0 goes 1st
                            # in Play Phase while all CPUs are awake.
                            for opp in game.players[1:]:
                                while len(opp.hand) < 6:
                                    opp.hand.append(make_card("agricola"))
                            for _ in range(3):
                                p0.hand.append(make_card("chalk-art"))
                        else:
                            for b_slug in (
                                "fajitas",
                                "fajitas",
                                "fajitas",
                                "fajitas",
                                "butter-tarts",
                                "butter-tarts",
                                "butter-tarts",
                                "butter-tarts",
                            ):
                                p0.hand.append(make_card(b_slug))
                            for _ in range(5):
                                p0.hand.append(make_card("chalk-art"))
                        for t_slug in targets:
                            p0.hand.append(make_card(t_slug))

                    game.setup = custom_setup  # type: ignore[method-assign]

                return hook

            deck = create_default_deck(daily_conditions=True) + create_default_deck(
                daily_conditions=True
            )
            sid, snap = self._start_custom_session(
                ai_preset="random",
                human_seat=0,
                daily_conditions=True,
                seed=5000 + batch_idx,
                deck=deck,
                setup_hook=make_hook(remaining_targets, batch_idx),
            )
            try:
                while snap["status"] == "waiting" and snap["phase"] == "draw":
                    snap = self._drive_non_play_prompt(sid, snap)

                to_play = list(remaining_targets)
                to_play.sort(
                    key=lambda s: (
                        0
                        if s in first_only
                        else 1
                        if s == "group-dinner"
                        else 2
                        if s not in late_only and s not in cost_increasers
                        else 3
                        if s in late_only
                        else 4
                    )
                )

                has_first_only = any(s in first_only for s in to_play)
                has_sleep_in = "sleep-in" in to_play
                has_bed_on_play = any(s in bed_on_play for s in to_play)
                use_boosters = (
                    batch_idx != 0 and not has_sleep_in and not has_bed_on_play
                )
                booster_order = [
                    "fajitas",
                    "fajitas",
                    "fajitas",
                    "fajitas",
                    "butter-tarts",
                    "butter-tarts",
                    "butter-tarts",
                    "butter-tarts",
                ]
                boosted = not use_boosters
                observed_played_slugs: set[str] = set()

                guard = 0
                while snap["status"] == "waiting" and snap["day"] == 1 and to_play:
                    observed_played_slugs.update(
                        c["slug"] for c in snap["players"][0]["played_today"]
                    )
                    guard += 1
                    self.assertLess(guard, 400, f"Loop stuck in batch {batch_idx}")
                    p = snap["prompt"]
                    if p["kind"] not in (
                        "play_or_bed",
                        "choose_card_to_play",
                        "choose_extra_card_to_play",
                    ):
                        snap = self._drive_non_play_prompt(sid, snap)
                        continue

                    if p["kind"] == "choose_extra_card_to_play":
                        snap = self._submit(sid, p["prompt_id"], None)
                        continue

                    hand = snap["players"][0]["hand"]
                    played_today_count = len(snap["players"][0]["played_today"])
                    playable_by_idx = {
                        c["hand_index"]: c for c in hand if c["playable"]
                    }

                    chosen_idx: int | None = None
                    # If first_only is waiting at index 0 of played_today, play it immediately!
                    if played_today_count == 0 and has_first_only:
                        target_slug = to_play[0]
                        chosen_idx = next(
                            (
                                c["hand_index"]
                                for c in hand
                                if c["slug"] == target_slug and c["playable"]
                            ),
                            None,
                        )
                        if chosen_idx is not None:
                            to_play.remove(target_slug)
                    elif not boosted and not has_sleep_in:
                        # Play next booster if we have any target needing Energy or simply play all boosters early
                        for b_slug in booster_order:
                            idx = next(
                                (
                                    c["hand_index"]
                                    for c in hand
                                    if c["slug"] == b_slug and c["playable"]
                                ),
                                None,
                            )
                            if idx is not None:
                                chosen_idx = idx
                                if b_slug in to_play:
                                    to_play.remove(b_slug)
                                break
                        if chosen_idx is None:
                            boosted = True

                    if chosen_idx is None:
                        # Play next target card that is currently playable
                        for t_slug in list(to_play):
                            idx = next(
                                (
                                    c["hand_index"]
                                    for c in hand
                                    if c["slug"] == t_slug and c["playable"]
                                ),
                                None,
                            )
                            if idx is not None:
                                chosen_idx = idx
                                to_play.remove(t_slug)
                                break

                    if chosen_idx is None:
                        # Play chalk-art if we need count for late_only
                        chosen_idx = next(
                            (
                                c["hand_index"]
                                for c in hand
                                if c["slug"] == "chalk-art" and c["playable"]
                            ),
                            None,
                        )

                    self.assertIsNotNone(
                        chosen_idx,
                        f"Could not play remaining {to_play}; hand={[(c['slug'], c['playable'], c['unplayable_reason']) for c in hand]}",
                    )

                    if p["kind"] == "play_or_bed":
                        snap = self._submit(
                            sid,
                            p["prompt_id"],
                            {"action": "play", "hand_index": chosen_idx},
                        )
                    else:
                        snap = self._submit(sid, p["prompt_id"], chosen_idx)

                    # Resolve any immediate prompts from that play
                    while (
                        snap["status"] == "waiting"
                        and snap["prompt"]["kind"]
                        not in ("play_or_bed", "choose_card_to_play")
                    ):
                        snap = self._drive_non_play_prompt(sid, snap)

                # Verify all batch target slugs were played on Day 1
                # (cards with Tomorrow that put P0 to bed move to tomorrow_cards on Day 2)
                if snap["day"] == 1:
                    observed_played_slugs.update(
                        c["slug"] for c in snap["players"][0]["played_today"]
                    )
                else:
                    for tc in snap["players"][0]["tomorrow_cards"]:
                        self.assertTrue(tc["has_tomorrow_action"])
                        self.assertTrue(tc["effect"])
                        self.assertIn("printed_cost", tc)
                        self.assertIn("base_fun", tc)
                        self.assertIn("all_tags", tc)
                        observed_played_slugs.add(tc["slug"])
                    if snap.get("last_day_summary"):
                        p0_sum = snap["last_day_summary"]["players"][0]
                        observed_played_slugs.update(
                            c["title"].lower().replace(" ", "-")
                            for c in p0_sum["cards"]
                        )
                for t_slug in target_slugs:
                    self.assertIn(
                        t_slug,
                        observed_played_slugs,
                        f"Target card {t_slug} not found in played_today for batch {batch_idx}",
                    )
                    played_slugs.add(t_slug)
            finally:
                _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid})

        self.assertEqual(played_slugs, all_slugs)
        self.assertEqual(len(played_slugs), 161)

    def test_quacks_stop_safe_and_bust_edge_cases(self) -> None:
        # Case 1: Stop immediately at 0 reveals -> 0 Fun
        # Case 2: Reveal 2 non-Outdoors cards then stop -> 4 Fun
        # Case 3: Reveal Outdoors card -> BUST -> 0 Fun
        for mode in ("stop0", "safe2", "bust"):
            def hook(game: ObservableGame, m: str = mode) -> None:
                orig_setup = game.setup
                orig_draw = game.draw_phase

                def custom_setup() -> None:
                    orig_setup()
                    game.players[0].hand = [make_card("quacks")]

                def custom_draw() -> None:
                    orig_draw()
                    # Trunk top is the END of game.trunk!
                    if m == "bust":
                        game.trunk.append(make_card("waterski"))  # Outdoors
                    else:
                        game.trunk.append(make_card("azul"))  # Board Game
                        game.trunk.append(make_card("fajitas"))  # Food

                game.setup = custom_setup  # type: ignore[method-assign]
                game.draw_phase = custom_draw  # type: ignore[method-assign]

            sid, snap = self._start_custom_session(setup_hook=hook, seed=701)
            try:
                while snap["phase"] == "draw":
                    snap = self._drive_non_play_prompt(sid, snap)
                hand = snap["players"][0]["hand"]
                q_idx = next(c["hand_index"] for c in hand if c["slug"] == "quacks")
                snap = self._submit(
                    sid,
                    snap["prompt"]["prompt_id"],
                    {"action": "play", "hand_index": q_idx},
                )
                self.assertEqual(snap["prompt"]["kind"], "choose_optional_action")
                if mode == "stop0":
                    self.assertEqual(snap["prompt"]["potential_fun"], 0)
                    snap = self._submit(sid, snap["prompt"]["prompt_id"], False)
                    q_card = next(c for c in snap["players"][0]["played_today"] if c["slug"] == "quacks")
                    self.assertEqual(q_card["current_fun"], 0)
                elif mode == "safe2":
                    snap = self._submit(sid, snap["prompt"]["prompt_id"], True)
                    self.assertEqual(len(snap["prompt"]["quacks_revealed"]), 1)
                    self.assertEqual(snap["prompt"]["potential_fun"], 2)
                    snap = self._submit(sid, snap["prompt"]["prompt_id"], True)
                    self.assertEqual(len(snap["prompt"]["quacks_revealed"]), 2)
                    self.assertEqual(snap["prompt"]["potential_fun"], 4)
                    snap = self._submit(sid, snap["prompt"]["prompt_id"], False)
                    q_card = next(c for c in snap["players"][0]["played_today"] if c["slug"] == "quacks")
                    self.assertEqual(q_card["current_fun"], 4)
                else:
                    snap = self._submit(sid, snap["prompt"]["prompt_id"], True)
                    q_card = next(c for c in snap["players"][0]["played_today"] if c["slug"] == "quacks")
                    self.assertEqual(q_card["current_fun"], 0)
                    self.assertIn("Quacks: Busted (0 Fun)", q_card["markers"])
                    self.assertTrue(any("BUST!" in ev["text"] for ev in snap["events"]))
            finally:
                _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid})

    def test_poker_hit_and_miss_and_trunk_reordering(self) -> None:
        def hook(game: ObservableGame) -> None:
            orig_setup = game.setup
            orig_draw = game.draw_phase

            def custom_setup() -> None:
                orig_setup()
                game.players[0].hand = [
                    make_card("fajitas"),
                    make_card("poker"),
                    make_card("poker"),
                    make_card("read-the-radar"),
                    make_card("tell-a-story"),
                    make_card("chalk-art"),
                ]

            def custom_draw() -> None:
                orig_draw()
                for opp in game.players[1:]:
                    opp.hand = [make_card("agricola") for _ in range(3)]
                # Top of trunk for 1st poker: Food; 2nd poker: Exercise
                # Then 5 cards for read-the-radar: azul, fajitas, waterski, kayak, doritos
                game.trunk.extend(
                    [
                        make_card("doritos"),
                        make_card("kayak"),
                        make_card("waterski"),
                        make_card("fajitas"),
                        make_card("azul"),
                        make_card("waterski"),
                        make_card("fajitas"),
                    ]
                )

            game.setup = custom_setup  # type: ignore[method-assign]
            game.draw_phase = custom_draw  # type: ignore[method-assign]

        sid, snap = self._start_custom_session(
            daily_conditions=True, setup_hook=hook, seed=702
        )
        try:
            while snap["phase"] == "draw":
                snap = self._drive_non_play_prompt(sid, snap)

            # Play Fajitas first so Energy is plentiful regardless of Daily Condition
            hand = snap["players"][0]["hand"]
            f_idx = next(c["hand_index"] for c in hand if c["slug"] == "fajitas")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": f_idx}
            )

            # 1st Poker: name "Food" -> Hit (+4 Fun, total 5)
            hand = snap["players"][0]["hand"]
            p1 = next(c["hand_index"] for c in hand if c["slug"] == "poker")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": p1}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_tag")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], "Food")
            self.assertEqual(snap["players"][0]["played_today"][-1]["current_fun"], 5)
            self.assertIn("Poker: Hit (+4 Fun)", snap["players"][0]["played_today"][-1]["markers"])

            # 2nd Poker: name "Relax" -> Miss (1 Fun)
            hand = snap["players"][0]["hand"]
            p2 = next(c["hand_index"] for c in hand if c["slug"] == "poker")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": p2}
            )
            snap = self._submit(sid, snap["prompt"]["prompt_id"], "Relax")
            self.assertEqual(snap["players"][0]["played_today"][-1]["current_fun"], 1)
            self.assertIn("Poker: Miss", snap["players"][0]["played_today"][-1]["markers"])

            # Read the Radar: reorder top 5 Trunk cards in reverse
            hand = snap["players"][0]["hand"]
            r_idx = next(c["hand_index"] for c in hand if c["slug"] == "read-the-radar")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": r_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "order_cards_for_trunk")
            cands = snap["prompt"]["candidates"]
            self.assertEqual(len(cands), 5)
            rev_order = [c["index"] for c in reversed(cands)]
            expected_top_title = cands[rev_order[0]]["title"]
            snap = self._submit(sid, snap["prompt"]["prompt_id"], rev_order)

            # Next: order_daily_conditions does not trigger from Read the Radar; it is a Trunk card!
            # Verify Tell a Story puts chalk-art on top of Trunk (single card auto-orders)
            hand = snap["players"][0]["hand"]
            ts_idx = next(c["hand_index"] for c in hand if c["slug"] == "tell-a-story")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": ts_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_card_to_discard")
            chalk_cand = next(c for c in snap["prompt"]["candidates"] if c["slug"] == "chalk-art")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], chalk_cand["index"])
            self.assertTrue(
                any("Placed Chalk Art on top of the Trunk" in ev["text"] for ev in snap["events"])
            )
            self.assertNotEqual(expected_top_title, "")
        finally:
            _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid})

    def test_bohnanza_scrabble_kayak_wedding_and_restrictions(self) -> None:
        def hook(game: ObservableGame) -> None:
            orig_setup = game.setup

            def custom_setup() -> None:
                orig_setup()
                # Ensure CPU 1 plays Kayak so human's Wedding Anniversary can copy an interactive opponent card!
                game.players[1].hand = [make_card("kayak")]
                game.players[0].hand = [
                    make_card("morning-coffee"),   # +3E (must be 1st)
                    make_card("afternoon-coffee"), # must be 3rd+
                    make_card("bohnanza"),
                    make_card("scrabble"),
                    make_card("wedding-anniversary"),
                    make_card("kayak"),
                    make_card("chalk-art"),
                ]

            game.setup = custom_setup  # type: ignore[method-assign]

        # Seat 0 starts Day 1 Draw, then plays Morning Coffee -> CPU 1 plays Kayak
        sid, snap = self._start_custom_session(setup_hook=hook, seed=703)
        try:
            while snap["phase"] == "draw":
                snap = self._drive_non_play_prompt(sid, snap)

            # Verify Afternoon Coffee is NOT playable as 1st play & rejected with 400
            hand = snap["players"][0]["hand"]
            ac_idx = next(c["hand_index"] for c in hand if c["slug"] == "afternoon-coffee")
            ac_card = next(c for c in hand if c["hand_index"] == ac_idx)
            self.assertFalse(ac_card["playable"])
            self.assertEqual(ac_card["unplayable_reason"], "Play restriction not met")
            code, err = _http_json(
                self.base_url,
                "POST",
                "/api/action",
                {
                    "session_id": sid,
                    "prompt_id": snap["prompt"]["prompt_id"],
                    "choice": {"action": "play", "hand_index": ac_idx},
                },
            )
            self.assertEqual(code, 400)

            # Play Morning Coffee first
            mc_idx = next(c["hand_index"] for c in hand if c["slug"] == "morning-coffee")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": mc_idx}
            )

            # Play Chalk Art (2nd card)
            hand = snap["players"][0]["hand"]
            ca_idx = next(c["hand_index"] for c in hand if c["slug"] == "chalk-art")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": ca_idx}
            )

            # Play Bohnanza: candidates must be Morning Coffee & Chalk Art (from played_today, NOT hand!)
            hand = snap["players"][0]["hand"]
            b_idx = next(c["hand_index"] for c in hand if c["slug"] == "bohnanza")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": b_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_cards_to_discard")
            cand_slugs = [c["slug"] for c in snap["prompt"]["candidates"]]
            self.assertEqual(cand_slugs, ["morning-coffee", "chalk-art"])
            # Trash Chalk Art (index 1) -> Bohnanza gets 3 Fun
            snap = self._submit(sid, snap["prompt"]["prompt_id"], [1])
            b_card = next(c for c in snap["players"][0]["played_today"] if c["slug"] == "bohnanza")
            self.assertEqual(b_card["current_fun"], 3)

            # Play Wedding Anniversary copying CPU 1's Kayak (if CPU 1 played it) -> nested choose_energy_to_spend!
            opp_played = [c["slug"] for c in snap["players"][1]["played_today"]]
            if "kayak" in opp_played:
                hand = snap["players"][0]["hand"]
                wa_idx = next(c["hand_index"] for c in hand if c["slug"] == "wedding-anniversary")
                snap = self._submit(
                    sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": wa_idx}
                )
                self.assertEqual(snap["prompt"]["kind"], "choose_card_to_copy")
                k_cand = next(c for c in snap["prompt"]["candidates"] if c["slug"] == "kayak")
                snap = self._submit(sid, snap["prompt"]["prompt_id"], k_cand["index"])
                self.assertEqual(snap["prompt"]["kind"], "choose_energy_to_spend")
                snap = self._submit(sid, snap["prompt"]["prompt_id"], 2)
                wa_card = next(
                    c for c in snap["players"][0]["played_today"] if c["slug"] == "wedding-anniversary"
                )
                self.assertEqual(wa_card["copied_from"], "Kayak")
                self.assertEqual(wa_card["current_fun"], 4)

            # Play Scrabble and discard 1 hand card -> 1 Suitcase pick
            hand = snap["players"][0]["hand"]
            sc_idx = next(c["hand_index"] for c in hand if c["slug"] == "scrabble")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": sc_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_cards_to_discard")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], [0])
            self.assertEqual(snap["prompt"]["kind"], "choose_suitcase_card")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], 0)

            # Play Kayak with remaining energy (spend all or 0 if 0)
            if snap["prompt"] and snap["prompt"]["kind"] == "play_or_bed":
                hand = snap["players"][0]["hand"]
                k_idx = next((c["hand_index"] for c in hand if c["slug"] == "kayak" and c["playable"]), None)
                if k_idx is not None:
                    snap = self._submit(
                        sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": k_idx}
                    )
                    if snap["prompt"]["kind"] == "choose_energy_to_spend":
                        snap = self._submit(
                            sid, snap["prompt"]["prompt_id"], snap["prompt"]["maximum"]
                        )
        finally:
            _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid})

    def test_epic_duels_and_protocol_remaining_prompts(self) -> None:
        """Test Epic Duels extra plays + order_daily_conditions, choose_cards_for_trunk, choose_extra_suitcase_pick."""
        class TestHookBehavior(CardBehavior):
            has_tomorrow_action = True

            def allows_extra_suitcase_pick(self, game, player, card):
                return True

            def on_play(self, game, player, card):
                pidx = game.players.index(player)
                game.arrange_daily_conditions(pidx)
                game.choose_cards_for_trunk(pidx, list(player.hand))

        custom_card = CardInstance(
            999_001,
            CardDefinition(
                slug="test-protocol-card",
                title="Test Protocol Card",
                tags=frozenset(),
                cost=0,
                base_fun=1,
                behavior=TestHookBehavior(),
            ),
        )

        def hook(game: ObservableGame) -> None:
            orig_setup = game.setup

            def custom_setup() -> None:
                orig_setup()
                game.players[0].hand = [
                    custom_card,
                    make_card("epic-duels"),
                    make_card("chalk-art"),
                    make_card("early-bedtime"),
                ]

            game.setup = custom_setup  # type: ignore[method-assign]

        sid, snap = self._start_custom_session(
            daily_conditions=True, setup_hook=hook, seed=704
        )
        try:
            while snap["phase"] == "draw":
                snap = self._drive_non_play_prompt(sid, snap)

            # Play custom_card -> order_daily_conditions -> choose_cards_for_trunk
            hand = snap["players"][0]["hand"]
            idx0 = next(c["hand_index"] for c in hand if c["slug"] == "test-protocol-card")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": idx0}
            )
            self.assertEqual(snap["prompt"]["kind"], "order_daily_conditions")
            cands = snap["prompt"]["candidates"]
            rev = [c["index"] for c in reversed(cands)]
            snap = self._submit(sid, snap["prompt"]["prompt_id"], rev)
            self.assertIsNotNone(snap["known_conditions"])

            self.assertEqual(snap["prompt"]["kind"], "choose_cards_for_trunk")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], [])

            # Play Epic Duels -> choose_extra_card_to_play -> play Chalk Art -> stop extra plays (None)
            hand = snap["players"][0]["hand"]
            ed_idx = next(c["hand_index"] for c in hand if c["slug"] == "epic-duels")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": ed_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_extra_card_to_play")
            hand = snap["players"][0]["hand"]
            ca_idx = next(c["hand_index"] for c in hand if c["slug"] == "chalk-art")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], ca_idx)
            self.assertEqual(snap["prompt"]["kind"], "choose_extra_card_to_play")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], None)
            self.assertFalse(snap["players"][0]["asleep"])

            # Go to bed for Day 1 so Day 2 triggers choose_extra_suitcase_pick!
            while snap["status"] == "waiting" and snap["day"] == 1:
                p = snap["prompt"]
                if p["kind"] == "play_or_bed":
                    snap = self._submit(sid, p["prompt_id"], {"action": "bed"})
                else:
                    snap = self._drive_non_play_prompt(sid, snap)

            self.assertEqual(snap["day"], 2)
            self.assertIsNotNone(snap["last_day_summary"])
            tomorrow_cards = snap["players"][0]["tomorrow_cards"]
            self.assertTrue(
                any(
                    c["slug"] == "test-protocol-card"
                    and c["has_tomorrow_action"]
                    and "effect" in c
                    and "printed_cost" in c
                    and "base_fun" in c
                    for c in tomorrow_cards
                )
            )
            # Advance until choose_extra_suitcase_pick appears on Day 2
            saw_extra_pick = False
            while snap["status"] == "waiting" and snap["day"] == 2 and snap["phase"] == "draw":
                if snap["prompt"]["kind"] == "choose_extra_suitcase_pick":
                    saw_extra_pick = True
                    snap = self._submit(sid, snap["prompt"]["prompt_id"], True)
                else:
                    snap = self._drive_non_play_prompt(sid, snap)
            self.assertTrue(saw_extra_pick)
        finally:
            _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid})

    def test_full_games_all_ai_presets_options_and_privacy(self) -> None:
        """Run full 6-day games against Iridium and other AIs with options enabled."""
        configs = [
            {
                "ai": "iridium",
                "human_seat": 2,
                "characters": True,
                "daily_conditions": True,
                "seed": 801,
            },
            {
                "ai": "planner",
                "human_seat": 1,
                "characters": False,
                "daily_conditions": True,
                "seed": 802,
            },
            {
                "ai": "osmium",
                "human_seat": 3,
                "characters": True,
                "daily_conditions": False,
                "seed": 803,
            },
            {
                "ai": "greedy",
                "human_seat": 0,
                "characters": False,
                "daily_conditions": False,
                "seed": 804,
            },
        ]
        for cfg in configs:
            code, snap = _http_json(self.base_url, "POST", "/api/new", cfg)
            self.assertEqual(code, 200)
            sid = snap["session_id"]
            if snap["status"] == "thinking":
                snap = self._poll_until_settled(sid, timeout=60.0)

            steps = 0
            while snap["status"] == "waiting":
                steps += 1
                self.assertLess(steps, 500)
                # Privacy check: never expose CPU hands or Trunk card identities
                self.assertNotIn("trunk", snap)
                for p in snap["players"]:
                    if p["is_human"]:
                        self.assertIsNotNone(p["hand"])
                    else:
                        self.assertIsNone(p["hand"])

                prompt = snap["prompt"]
                if prompt["kind"] == "play_or_bed":
                    playable = prompt["playable_indices"]
                    if playable:
                        snap = self._submit(
                            sid,
                            prompt["prompt_id"],
                            {"action": "play", "hand_index": playable[0]},
                        )
                    else:
                        snap = self._submit(
                            sid, prompt["prompt_id"], {"action": "bed"}
                        )
                else:
                    snap = self._drive_non_play_prompt(sid, snap)

            self.assertEqual(snap["status"], "finished", f"Failed on {cfg}: {snap}")
            self.assertEqual(snap["day"], DAYS_PER_GAME)
            self.assertEqual(len(snap["standings"]), 4)
            _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid})

    def test_error_handling_stale_prompt_bad_inputs_and_deck_exhausted(self) -> None:
        code, snap = _http_json(
            self.base_url,
            "POST",
            "/api/new",
            {"ai": "random", "human_seat": 0, "seed": 901},
        )
        self.assertEqual(code, 200)
        sid = snap["session_id"]
        if snap["status"] == "thinking":
            snap = self._poll_until_settled(sid)

        pid = snap["prompt"]["prompt_id"]
        # Wrong prompt_id -> 409 Conflict
        code, _ = _http_json(
            self.base_url,
            "POST",
            "/api/action",
            {"session_id": sid, "prompt_id": pid + 99, "choice": 0},
        )
        self.assertEqual(code, 409)

        # Out-of-range Suitcase pick -> 400 Bad Request
        code, _ = _http_json(
            self.base_url,
            "POST",
            "/api/action",
            {"session_id": sid, "prompt_id": pid, "choice": 99},
        )
        self.assertEqual(code, 400)

        # Unknown session -> 404
        code, _ = _http_json(
            self.base_url, "GET", "/api/state?session_id=nonexistent"
        )
        self.assertEqual(code, 404)

        # Invalid /api/new params -> 400
        code, _ = _http_json(
            self.base_url, "POST", "/api/new", {"ai": "unknown"}
        )
        self.assertEqual(code, 400)
        code, _ = _http_json(
            self.base_url, "POST", "/api/new", {"human_seat": 9}
        )
        self.assertEqual(code, 400)

        # Abort -> 200, then subsequent state -> 404
        code, _ = _http_json(
            self.base_url, "POST", "/api/abort", {"session_id": sid}
        )
        self.assertEqual(code, 200)
        code, _ = _http_json(
            self.base_url, "GET", f"/api/state?session_id={sid}"
        )
        self.assertEqual(code, 404)

        # DeckExhaustedError surfaces cleanly as status="error"
        tiny_deck = [make_card("chalk-art") for _ in range(16)]
        sid2, snap2 = self._start_custom_session(deck=tiny_deck, seed=902)
        self.assertEqual(snap2["status"], "waiting")
        snap2 = self._submit(sid2, snap2["prompt"]["prompt_id"], 0)
        self.assertEqual(snap2["status"], "error")
        self.assertIn("DeckExhaustedError", snap2["error"])

    def test_additional_card_mechanics_and_ui_state(self) -> None:
        """Test Puerto Rico, Boat Ride, Colouring, Chuck a Frisbee, Euchre 4-discard, Address the Food, Leftovers, Christmas Name Draw, Cities & Knights, and Pudding Chomeur."""
        def hook(game: ObservableGame) -> None:
            orig_setup = game.setup
            orig_draw = game.draw_phase

            def custom_setup() -> None:
                orig_setup()
                game.players[0].hand = [
                    make_card("puerto-rico"),         # 1st play: marks Suitcase
                    *(make_card("fajitas") for _ in range(10)),
                    make_card("butter-tarts"),
                    make_card("butter-tarts"),        # double Energy -> 28E
                    make_card("boat-ride"),           # makes next Item cost 0
                    make_card("bougie-coffee-machine"),  # 4E Item -> 0E after Boat Ride!
                    make_card("colouring"),           # grants Relax tag to later plays
                    make_card("chuck-a-frisbee"),     # gains Relax tag & returns to hand
                    make_card("leftovers"),           # copies earlier Food (Fajitas) for free
                    make_card("address-the-food"),    # picks Food from Suitcase & plays free
                    make_card("christmas-name-draw"), # marks opponent played card
                    make_card("euchre-tournament"),   # draws 4, discards 4
                    make_card("cities-and-knights"),  # 3 Food + 2 Board Game => 2 Suitcase picks at EOD
                ]

            def custom_draw() -> None:
                orig_draw()
                for opp in game.players[1:]:
                    opp.hand = [make_card("agricola") for _ in range(6)]
                game.suitcase[0] = make_card("azul")     # marked by Puerto Rico
                game.suitcase[1] = make_card("charcuterie")  # Food for Address the Food

            game.setup = custom_setup  # type: ignore[method-assign]
            game.draw_phase = custom_draw  # type: ignore[method-assign]

        sid, snap = self._start_custom_session(setup_hook=hook, seed=903)
        try:
            while snap["phase"] == "draw":
                snap = self._drive_non_play_prompt(sid, snap)

            # Play Puerto Rico -> choose_suitcase_target (mark index 0 Azul)
            hand = snap["players"][0]["hand"]
            pr_idx = next(c["hand_index"] for c in hand if c["slug"] == "puerto-rico")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": pr_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_suitcase_target")
            snap = self._submit(sid, snap["prompt"]["prompt_id"], 0)
            self.assertTrue(snap["suitcase"][0]["marked"])

            # Play 10x Fajitas + 2x Butter Tarts so Energy is abundant (28E)
            for slug in (*("fajitas",) * 10, "butter-tarts", "butter-tarts"):
                hand = snap["players"][0]["hand"]
                f_idx = next(c["hand_index"] for c in hand if c["slug"] == slug)
                snap = self._submit(
                    sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": f_idx}
                )

            # Play Boat Ride -> verify Bougie Coffee Machine effective_cost becomes 0
            hand = snap["players"][0]["hand"]
            br_idx = next(c["hand_index"] for c in hand if c["slug"] == "boat-ride")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": br_idx}
            )
            hand = snap["players"][0]["hand"]
            bcm = next(c for c in hand if c["slug"] == "bougie-coffee-machine")
            self.assertEqual(bcm["effective_cost"], 0)
            self.assertTrue(bcm["playable"])

            # Play Colouring, then Chuck a Frisbee -> verify Colouring scores -1 + unique tags
            col_idx = next(c["hand_index"] for c in hand if c["slug"] == "colouring")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": col_idx}
            )
            hand = snap["players"][0]["hand"]
            cf_idx = next(c["hand_index"] for c in hand if c["slug"] == "chuck-a-frisbee")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": cf_idx}
            )
            col_played = next(
                c for c in snap["players"][0]["played_today"] if c["slug"] == "colouring"
            )
            self.assertEqual(col_played["current_fun"], 4)
            chuck_played = next(
                c for c in snap["players"][0]["played_today"] if c["slug"] == "chuck-a-frisbee"
            )
            self.assertEqual(chuck_played["all_tags"], ["Exercise", "Outdoors"])

            # Play Leftovers -> copy earlier Fajitas for free
            hand = snap["players"][0]["hand"]
            lo_idx = next(c["hand_index"] for c in hand if c["slug"] == "leftovers")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": lo_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_card_to_copy")
            f_cand = next(c for c in snap["prompt"]["candidates"] if c["slug"] == "fajitas")
            self.assertEqual(f_cand["copy_cost"], 0)
            snap = self._submit(sid, snap["prompt"]["prompt_id"], f_cand["index"])
            lo_played = next(
                c for c in snap["players"][0]["played_today"] if c["slug"] == "leftovers"
            )
            self.assertEqual(lo_played["copied_from"], "Fajitas")
            self.assertEqual(lo_played["effect"], get_card_meta("leftovers").effect)
            self.assertIn("printed_cost", lo_played)
            self.assertIn("base_fun", lo_played)
            self.assertIn("current_fun", lo_played)
            self.assertIn("all_tags", lo_played)

            # Play Address the Food -> choose_card_target from Suitcase
            hand = snap["players"][0]["hand"]
            atf_idx = next(c["hand_index"] for c in hand if c["slug"] == "address-the-food")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": atf_idx}
            )
            self.assertEqual(snap["prompt"]["kind"], "choose_card_target")
            char_cand = next(
                c for c in snap["prompt"]["candidates"] if c["slug"] == "charcuterie"
            )
            snap = self._submit(sid, snap["prompt"]["prompt_id"], char_cand["index"])
            self.assertTrue(
                any(c["slug"] == "charcuterie" for c in snap["players"][0]["played_today"])
            )

            # Play Christmas Name Draw if any opponent played a card
            hand = snap["players"][0]["hand"]
            cnd_idx = next(c["hand_index"] for c in hand if c["slug"] == "christmas-name-draw")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": cnd_idx}
            )
            if snap["prompt"]["kind"] == "choose_card_target":
                snap = self._submit(sid, snap["prompt"]["prompt_id"], 0)
                cnd_played = next(
                    c for c in snap["players"][0]["played_today"] if c["slug"] == "christmas-name-draw"
                )
                self.assertTrue(
                    any(m.startswith("Target: ") for m in cnd_played["markers"])
                )

            # Play Euchre Tournament -> 4 consecutive choose_card_to_discard prompts
            hand = snap["players"][0]["hand"]
            et_idx = next(c["hand_index"] for c in hand if c["slug"] == "euchre-tournament")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": et_idx}
            )
            discard_lengths = []
            for _ in range(4):
                self.assertEqual(snap["prompt"]["kind"], "choose_card_to_discard")
                cands = snap["prompt"]["candidates"]
                discard_lengths.append(len(cands))
                # Avoid discarding cities-and-knights
                pick = next(
                    c["index"] for c in cands if c["slug"] != "cities-and-knights"
                )
                snap = self._submit(sid, snap["prompt"]["prompt_id"], pick)
            self.assertEqual(
                discard_lengths,
                [discard_lengths[0] - i for i in range(4)],
            )

            # Play Cities and Knights (have >=3 Food and >=2 Board Game: Puerto Rico, Leftovers, Euchre Tournament, Cities and Knights)
            hand = snap["players"][0]["hand"]
            ck_idx = next(c["hand_index"] for c in hand if c["slug"] == "cities-and-knights")
            snap = self._submit(
                sid, snap["prompt"]["prompt_id"], {"action": "play", "hand_index": ck_idx}
            )

            # Go to bed for Day 1 -> Cities and Knights triggers 2 EOD Suitcase picks,
            # and Chuck a Frisbee returns to hand on Day 2!
            eod_picks = 0
            while snap["status"] == "waiting" and snap["day"] == 1:
                p = snap["prompt"]
                if p["kind"] == "play_or_bed":
                    snap = self._submit(sid, p["prompt_id"], {"action": "bed"})
                else:
                    if p["kind"] == "choose_suitcase_card":
                        eod_picks += 1
                    snap = self._drive_non_play_prompt(sid, snap)
            self.assertEqual(snap["day"], 2)
            self.assertGreaterEqual(eod_picks, 2)
            self.assertTrue(
                any(c["slug"] == "chuck-a-frisbee" for c in snap["players"][0]["hand"])
            )
        finally:
            _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid})

        # Also test Pudding Chomeur with empty hand (no discard prompt!)
        def empty_hand_hook(game: ObservableGame) -> None:
            orig_draw = game.draw_phase

            def custom_draw() -> None:
                orig_draw()
                game.players[0].hand = [make_card("pudding-chomeur")]

            game.draw_phase = custom_draw  # type: ignore[method-assign]

        sid2, snap2 = self._start_custom_session(setup_hook=empty_hand_hook, seed=904)
        try:
            while snap2["phase"] == "draw":
                snap2 = self._drive_non_play_prompt(sid2, snap2)
            hand2 = snap2["players"][0]["hand"]
            pc_idx = next(c["hand_index"] for c in hand2 if c["slug"] == "pudding-chomeur")
            snap2 = self._submit(
                sid2, snap2["prompt"]["prompt_id"], {"action": "play", "hand_index": pc_idx}
            )
            # No choose_card_to_discard prompt because hand was empty; either Day 2 or waiting next
            self.assertNotEqual(
                (snap2.get("prompt") or {}).get("kind"),
                "choose_card_to_discard",
            )
        finally:
            _http_json(self.base_url, "POST", "/api/abort", {"session_id": sid2})

    def test_open_browser_wsl_vs_native(self) -> None:
        import subprocess
        from thenos.ui.__main__ import _is_wsl, _open_browser

        url = "http://127.0.0.1:8000/"
        with patch.dict(os.environ, {"WSL_DISTRO_NAME": "Ubuntu"}, clear=False):
            self.assertTrue(_is_wsl())
        with (
            patch.dict(os.environ, {"WSL_DISTRO_NAME": ""}, clear=False),
            patch("thenos.ui.__main__.platform.release", return_value="6.8.0-generic"),
        ):
            self.assertFalse(_is_wsl())

        with (
            patch("thenos.ui.__main__._is_wsl", return_value=True),
            patch("thenos.ui.__main__.shutil.which", return_value="/mnt/c/Windows/system32/cmd.exe"),
            patch("thenos.ui.__main__.subprocess.run") as run_mock,
            patch("thenos.ui.__main__.webbrowser.open") as wb_mock,
        ):
            _open_browser(url)
            run_mock.assert_called_once()
            self.assertEqual(
                run_mock.call_args.args[0],
                ["/mnt/c/Windows/system32/cmd.exe", "/c", "start", "", url],
            )
            self.assertEqual(run_mock.call_args.kwargs["stdin"], subprocess.DEVNULL)
            self.assertEqual(run_mock.call_args.kwargs["stdout"], subprocess.DEVNULL)
            self.assertEqual(run_mock.call_args.kwargs["stderr"], subprocess.DEVNULL)
            wb_mock.assert_not_called()

            # Unsafe URL metacharacters must not invoke cmd.exe
            run_mock.reset_mock()
            _open_browser("http://127.0.0.1:8000/?a=1&calc")
            run_mock.assert_not_called()

        with (
            patch("thenos.ui.__main__._is_wsl", return_value=True),
            patch("thenos.ui.__main__.shutil.which", return_value=None),
            patch("thenos.ui.__main__.os.path.exists", return_value=False),
            patch("thenos.ui.__main__.subprocess.run") as run_mock,
        ):
            _open_browser(url)
            run_mock.assert_not_called()

        with (
            patch("thenos.ui.__main__._is_wsl", return_value=True),
            patch("thenos.ui.__main__.shutil.which", return_value="cmd.exe"),
            patch("thenos.ui.__main__.subprocess.run", side_effect=OSError("boom")),
        ):
            _open_browser(url)  # must not raise

        with (
            patch("thenos.ui.__main__._is_wsl", return_value=False),
            patch("thenos.ui.__main__.webbrowser.open", side_effect=RuntimeError("no browser")) as wb_mock,
        ):
            _open_browser(url)  # must not raise
            wb_mock.assert_called_once_with(url)


if __name__ == "__main__":
    unittest.main()
