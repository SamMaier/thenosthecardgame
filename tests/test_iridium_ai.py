from contextlib import redirect_stderr
import io
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

from thenos import (
    simulate_four_iridium,
    simulate_four_iridiumbrain,
    simulate_iridium_vs_planner,
    simulate_iridiumbrain_vs_planner,
    simulate_two_iridium_two_osmium,
    simulate_two_iridiumbrain_two_osmiumbrain,
)
from thenos.ai import (
    Iridium as IridiumFromAIModule,
    IridiumAI as IridiumAIFromAIModule,
    IridiumBrain as IridiumBrainFromAIModule,
    IridiumbrainAI as IridiumbrainAIFromAIModule,
)
from thenos.ais import (
    Iridium,
    IridiumAI,
    IridiumBrain,
    IridiumbrainAI,
    OsmiumAI,
)
import thenos.ais.iridium as iridium_mod
from thenos.ais.iridium import (
    _IRIDIUM_INFO_EARLY_TITLES,
    _IRIDIUM_LARGE_RESERVE_CACHE,
    _IRIDIUM_RESERVE_EVAL_CACHE,
    _IRIDIUM_SPEC_BY_SLUG,
    _ensure_iridium_caches,
    _iridium_card_day_prior,
    _iridium_feature_dim,
    _iridium_marginal_bomb_denial,
    _iridium_reserve_score,
    _iridium_reserve_score_plain_specs,
    _quacks_ev_and_should_draw,
)
from thenos.ais.osmium import (
    _OSMIUM_LARGE_RESERVE_CACHE,
    _OSMIUM_RESERVE_EVAL_CACHE,
    _OSMIUM_SPEC_BY_SLUG,
)
from thenos.cards import make_card
from thenos.cards.base import CardBehavior, CardDefinition, CardInstance
from thenos.cards.catalog import create_default_deck
from thenos.characters import CHARACTERS
from thenos.game import DAYS_PER_GAME, Game
from thenos.simulation import Competitor, simulate_games


class _FastIridiumAI(IridiumAI):
    BEAM_WIDTH = 6
    DAY35_BEAM_WIDTH = 6
    DAY6_BEAM_WIDTH = 8
    DAY6_BRANCH_LIMIT = 6
    DAY6_MAX_PLAYS = 8
    BRANCH_LIMIT = 5
    DRAFT_BEAM_WIDTH = 5
    DAY6_DRAFT_BEAM_WIDTH = 6
    DRAFT_STAGE1_SAMPLES = 1
    DRAFT_STAGE2_SAMPLES = 0
    PLAY_SAMPLES = 1


def _dummy_card(
    instance_id: int,
    title: str,
    cost: int,
    fun: int,
    tags: frozenset[str] = frozenset(),
) -> CardInstance:
    return CardInstance(
        instance_id,
        CardDefinition(
            slug=title.lower().replace(" ", "-"),
            title=title,
            tags=tags,
            cost=cost,
            base_fun=fun,
            behavior=CardBehavior(),
        ),
    )


def _iridium_game(seed: int = 41) -> Game:
    return Game(
        [],
        [IridiumAI(random.Random(seed + idx)) for idx in range(4)],
        random.Random(seed + 100),
    )


class IridiumAITests(unittest.TestCase):
    def test_alias_exports_and_simulation_wiring(self) -> None:
        self.assertIs(Iridium, IridiumAI)
        self.assertIs(IridiumBrain, IridiumAI)
        self.assertIs(IridiumbrainAI, IridiumAI)
        self.assertIs(IridiumFromAIModule, IridiumAI)
        self.assertIs(IridiumAIFromAIModule, IridiumAI)
        self.assertIs(IridiumBrainFromAIModule, IridiumAI)
        self.assertIs(IridiumbrainAIFromAIModule, IridiumAI)
        self.assertIsNot(IridiumAI, OsmiumAI)
        self.assertIs(simulate_four_iridiumbrain, simulate_four_iridium)
        self.assertIs(simulate_iridiumbrain_vs_planner, simulate_iridium_vs_planner)
        self.assertIs(
            simulate_two_iridiumbrain_two_osmiumbrain,
            simulate_two_iridium_two_osmium,
        )

    def test_cli_flags_and_default_mode(self) -> None:
        from thenos.__main__ import main

        report_vs_planner = simulate_iridium_vs_planner(1, seed=108, workers=1)
        self.assertEqual(report_vs_planner.ais["Iridium"].games, 1)
        self.assertEqual(report_vs_planner.ais["Planner"].games, 3)

        report_four = simulate_four_iridium(1, seed=109, workers=1)
        self.assertEqual(report_four.ais["Iridium"].games, 4)
        self.assertAlmostEqual(report_four.ais["Iridium"].win_credit, 1.0)

        report_two = simulate_two_iridium_two_osmium(1, seed=110, workers=1)
        self.assertEqual(report_two.ais["Iridium"].games, 2)
        self.assertEqual(report_two.ais["Osmium"].games, 2)

        for flag in ("--four-iridium", "--two-iridium-two-osmium"):
            with patch.object(sys, "argv", ["thenos", "4", flag]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main()

        fake_report = simulate_games(1, seed=201, workers=1)
        for flag, patch_target, exp_mode, exp_comp in (
            (
                "--four-iridiumbrain",
                "thenos.__main__.simulate_four_iridium",
                "four-iridium",
                "Iridium,Iridium,Iridium,Iridium",
            ),
            (
                "--2-iridium-2-osmium",
                "thenos.__main__.simulate_two_iridium_two_osmium",
                "two-iridium-two-osmium",
                "Iridium,Osmium,Iridium,Osmium",
            ),
            (
                "--iridiumbrain-vs-planner",
                "thenos.__main__.simulate_iridium_vs_planner",
                "iridium-vs-planner",
                "Iridium,Planner,Planner,Planner",
            ),
        ):
            with (
                patch.object(sys, "argv", ["thenos", "4", flag, "--output", "u.csv"]),
                patch(patch_target, return_value=fake_report) as run_mock,
                patch("thenos.__main__._code_revision", return_value="test"),
                patch("thenos.__main__.write_report_csv", return_value=Path("u.csv")) as write_mock,
                patch("builtins.print"),
            ):
                main()
            run_mock.assert_called_once()
            meta = write_mock.call_args.kwargs["metadata"]
            self.assertEqual(meta["run_mode"], exp_mode)
            self.assertEqual(meta["competitors"], exp_comp)
            self.assertTrue(meta["rotate_seats"])

        with (
            patch.object(sys, "argv", ["thenos"]),
            patch("thenos.__main__._next_default_iridium_run", return_value=(999, Path("results/four-iridium-1-999.csv"))),
            patch("thenos.__main__.simulate_four_iridium", return_value=fake_report) as def_mock,
            patch("thenos.__main__._code_revision", return_value="test"),
            patch("thenos.__main__.write_report_csv", return_value=Path("results/four-iridium-1-999.csv")) as write_mock,
            patch("builtins.print"),
        ):
            main()
        def_mock.assert_called_once()
        meta = write_mock.call_args.kwargs["metadata"]
        self.assertEqual(meta["run_mode"], "four-iridium")
        self.assertEqual(meta["competitors"], "Iridium,Iridium,Iridium,Iridium")

    def test_embedded_weights_and_cache_isolation(self) -> None:
        _ensure_iridium_caches()
        self.assertTrue(iridium_mod._IRIDIUM_WEIGHTS_LOADED)
        self.assertEqual(len(iridium_mod._IRIDIUM_WEIGHTS), _iridium_feature_dim())

        ai = IridiumAI(random.Random(7))
        self.assertIs(ai._reserve_eval_cache, _IRIDIUM_RESERVE_EVAL_CACHE)
        self.assertIsNot(_IRIDIUM_RESERVE_EVAL_CACHE, _OSMIUM_RESERVE_EVAL_CACHE)
        self.assertIsNot(_IRIDIUM_LARGE_RESERVE_CACHE, _OSMIUM_LARGE_RESERVE_CACHE)

        class _SubIridium(IridiumAI):
            pass

        sub_ai = _SubIridium(random.Random(8))
        self.assertIsNot(sub_ai._reserve_eval_cache, _IRIDIUM_RESERVE_EVAL_CACHE)
        self.assertIsNot(sub_ai._large_reserve_eval_cache, _IRIDIUM_LARGE_RESERVE_CACHE)
        self.assertIsNot(sub_ai._large_reserve_eval_cache, sub_ai._reserve_eval_cache)
        self.assertIn("Read the Radar", _IRIDIUM_INFO_EARLY_TITLES)
        self.assertNotIn("Go", _IRIDIUM_INFO_EARLY_TITLES)

        g1 = _iridium_game(seed=11)
        ai._ensure_live_game(g1)
        ai._iridium_pending_double_pick = (id(g1), 1, 0, 0)
        g2 = _iridium_game(seed=12)
        ai._ensure_live_game(g2)
        self.assertIsNone(ai._iridium_pending_double_pick)

        orig_w = list(iridium_mod._IRIDIUM_WEIGHTS)
        try:
            iridium_mod.set_iridium_weights(None)
            spec = _OSMIUM_SPEC_BY_SLUG["waterski"]
            self.assertAlmostEqual(
                _iridium_card_day_prior("waterski", 1),
                spec.w_slug + spec.w_slug_d1,
            )
        finally:
            iridium_mod.set_iridium_weights(orig_w)

    def test_packed_spec_parity_and_custom_cards_and_characters(self) -> None:
        _ensure_iridium_caches()
        rng = random.Random(303)
        deck = create_default_deck()
        for days_left in (1, 3, 5):
            game = _iridium_game(seed=10 + days_left)
            game.day = DAYS_PER_GAME - days_left
            rng.shuffle(deck)
            hand = [CardInstance(c.instance_id, c.definition) for c in deck[:6]]
            toms = [CardInstance(c.instance_id, c.definition) for c in deck[6:8]]
            game.players[0].hand = hand
            v_feat = _iridium_reserve_score(game, 0, toms, days_left)
            h_specs = tuple(
                sorted(
                    (_IRIDIUM_SPEC_BY_SLUG[c.definition.slug] for c in hand),
                    key=lambda sp: sp.slug_rank,
                )
            )
            t_specs = tuple(_IRIDIUM_SPEC_BY_SLUG[c.definition.slug] for c in toms)
            v_fast = _iridium_reserve_score_plain_specs(h_specs, t_specs, days_left)
            self.assertAlmostEqual(v_feat, v_fast, places=9)

        # Custom unknown cards, marked cards, and Characters must evaluate cleanly.
        g_custom = _iridium_game(seed=55)
        g_custom.day = 4
        g_custom.players[0].character = CHARACTERS[0]
        marked_card = make_card("waterski")
        marked_card.markers["_extra_tags"] = frozenset({"Food"})
        g_custom.players[0].hand = [
            _dummy_card(9001, "Unknown Alpha", 2, 5, frozenset({"Food"})),
            marked_card,
        ]
        g_custom.suitcase = [
            _dummy_card(9010 + i, f"Unknown Suit {i}", i, 2 + i, frozenset({"Relax"}))
            for i in range(4)
        ]
        g_custom.trunk = [
            _dummy_card(9100 + i, f"Unknown Trunk {i}", 1, 2, frozenset({"Outdoors"}))
            for i in range(16)
        ]
        g_custom._is_setup = True
        ai = g_custom.ais[0]
        val = ai._evaluate_tomorrow_and_reserve_fast(g_custom, 0, [], days_left=2)
        pick = ai.choose_suitcase_card(g_custom, 0, g_custom.suitcase)
        self.assertIsInstance(val, float)
        self.assertIn(pick, range(len(g_custom.suitcase)))

    def test_observable_state_invariance_including_day5_bomb_denial(self) -> None:
        def snap(day: int, scramble_seed: int) -> tuple[int, bool, int]:
            g = Game(
                create_default_deck(daily_conditions=True),
                [IridiumAI(random.Random(20 + i)) for i in range(4)],
                random.Random(500 + day),
                daily_conditions=True,
                characters=True,
            )
            g.setup()
            g.day = day
            g.start_day()
            sc_rng = random.Random(scramble_seed)
            for opp_i in range(1, 4):
                sc_rng.shuffle(g.players[opp_i].hand)
                if g.players[opp_i].hand and len(g.trunk) >= 4:
                    g.players[opp_i].hand[0], g.trunk[-1] = (
                        g.trunk[-1],
                        g.players[opp_i].hand[0],
                    )
            sc_rng.shuffle(g.trunk)
            sc_rng.shuffle(g._condition_deck)
            g.rng.seed(scramble_seed + 999)
            ai = g.ais[0]
            pick = ai.choose_suitcase_card(g, 0, g.suitcase)
            playable = tuple(g.playable_hand_indices(0))
            bed = ai.choose_to_go_to_bed(g, 0, playable)
            play = ai.choose_card_to_play(g, 0, playable)
            return pick, bed, play

        self.assertEqual(snap(2, 1), snap(2, 987654))
        self.assertEqual(snap(5, 2), snap(5, 123456))

    def test_live_non_mutation_across_decisions(self) -> None:
        game = _iridium_game(seed=77)
        game.day = 3
        player = game.players[0]
        player.energy = 7
        player.hand = [
            make_card("scout-other-cottages"),
            make_card("puerto-rico"),
            make_card("wedding-anniversary"),
            make_card("kayak"),
            make_card("istanbul"),
        ]
        game.players[1].played_today = [make_card("carcassonne"), make_card("movie")]
        game.suitcase = [
            _dummy_card(10 + i, f"Suitcase {i}", 3, 2, frozenset({"Relax"}))
            for i in range(4)
        ]
        game.trunk = [
            _dummy_card(100 + i, f"Trunk {i}", 2, 2, frozenset({"Relax"}))
            for i in range(20)
        ]
        game._is_setup = True
        rng_before = game.rng.getstate()

        ai = game.ais[0]
        _ = ai.choose_suitcase_card(game, 0, game.suitcase)
        playable = tuple(game.playable_hand_indices(0))
        _ = ai.choose_to_go_to_bed(game, 0, playable)
        _ = ai.choose_card_to_play(game, 0, playable)
        _ = ai.choose_card_to_discard(game, 0, tuple(player.hand[:3]))
        _ = ai.choose_cards_to_discard(game, 0, tuple(player.hand[:3]))
        _ = ai.choose_card_to_copy(game, 0, tuple(game.players[1].played_today))
        _ = ai.choose_energy_to_spend(game, 0, player.hand[3], 3)
        prank_card = make_card("epic-prank")
        player.played_today.append(prank_card)
        _ = ai.choose_player(game, 0, (1, 2, 3))
        player.played_today.pop()
        food_opt1, food_opt2 = make_card("doritos"), make_card("fajitas")
        game.suitcase[:2] = [food_opt1, food_opt2]
        atf_card = make_card("address-the-food")
        player.played_today.append(atf_card)
        _ = ai.choose_card_target(game, 0, (food_opt1, food_opt2))
        player.played_today.pop()

        self.assertEqual(game.rng.getstate(), rng_before)
        for c in (*player.hand, *game.suitcase, *game.trunk, prank_card, atf_card):
            self.assertEqual(c.markers, {})

    def test_serial_matches_parallel_and_variants_smoke(self) -> None:
        comps = tuple(Competitor("Iridium", _FastIridiumAI) for _ in range(4))
        s = simulate_games(
            4,
            seed=20261288,
            competitors=comps,
            rotate_seats=True,
            workers=1,
            daily_conditions=True,
            characters=True,
        )
        p = simulate_games(
            4,
            seed=20261288,
            competitors=comps,
            rotate_seats=True,
            workers=2,
            daily_conditions=True,
            characters=True,
        )
        self.assertEqual(p, s)
        self.assertEqual(s.ais["Iridium"].games, 16)
        self.assertTrue(s.daily_conditions)
        self.assertTrue(s.characters)

    def test_tactical_quacks_dp_and_marginal_bomb_denial(self) -> None:
        ev_safe, draw_safe = _quacks_ev_and_should_draw(outdoors_rem=1, total_rem=20, draws=0)
        ev_risky, draw_risky = _quacks_ev_and_should_draw(outdoors_rem=12, total_rem=16, draws=2)
        self.assertTrue(draw_safe)
        self.assertGreater(ev_safe, 1.0)
        self.assertFalse(draw_risky)
        self.assertEqual(ev_risky, 5.0)

        g = _iridium_game(seed=91)
        g.day = 5
        g.players[0].fun = 60
        g.players[1].fun = 62  # Threatening next opponent on Day 5
        unique_opts = [
            make_card("navy-sealing"),
            make_card("waterski"),
            make_card("doritos"),
            make_card("carcassonne"),
        ]
        den_unique = _iridium_marginal_bomb_denial(g, 0, unique_opts, days_left=1)
        self.assertGreater(den_unique[0], 0.0)
        self.assertEqual(den_unique[2], 0.0)

        dup_opts = [
            make_card("navy-sealing"),
            make_card("navy-sealing"),
            make_card("doritos"),
            make_card("carcassonne"),
        ]
        den_dup = _iridium_marginal_bomb_denial(g, 0, dup_opts, days_left=1)
        self.assertEqual(den_dup[0], 0.0)
        self.assertEqual(den_dup[1], 0.0)

    def test_review_regressions_bohnanza_blind_terminal_and_rollout(self) -> None:
        # 1. Bohnanza margin calculation must not mutate shared base_sim markers
        # and must evaluate trashing all prior cards when Couch Tube is affordable.
        g_boh = _iridium_game(seed=131)
        g_boh.day = 4
        p_boh = g_boh.players[0]
        p_boh.energy = 0
        dor = make_card("doritos")
        baf = make_card("bring-a-friend")
        boh = make_card("bohnanza")
        p_boh.played_today = [dor, baf, boh]
        p_boh.hand = []
        g_boh.trunk = create_default_deck()[:20]
        g_boh._is_setup = True
        disc_boh = g_boh.ais[0].choose_cards_to_discard(g_boh, 0, (dor, baf))
        self.assertEqual(disc_boh, (0,))
        self.assertEqual(boh.markers, {})

        g_ct = _iridium_game(seed=132)
        g_ct.day = 4
        p_ct = g_ct.players[0]
        p_ct.energy = 3
        rtr0 = make_card("read-the-radar")
        rtr1 = make_card("read-the-radar")
        boh2 = make_card("bohnanza")
        ct = make_card("couch-tube")
        p_ct.played_today = [rtr0, rtr1, boh2]
        p_ct.hand = [ct]
        g_ct.trunk = create_default_deck()[:20]
        g_ct._is_setup = True
        disc_ct = g_ct.ais[0].choose_cards_to_discard(g_ct, 0, (rtr0, rtr1))
        self.assertEqual(disc_ct, (0, 1))

        # 2. Blind Poker / Quacks must not get phantom bonus from later Read the Radar.
        ai_term = IridiumAI(random.Random(141))
        deck_t = create_default_deck()
        g_t0 = Game(deck_t, [IridiumAI(random.Random(140 + i)) for i in range(4)], random.Random(142))
        g_t0.setup()
        g_t0.day = 3
        g_t0.start_day()
        pk = make_card("poker")
        pk.markers["poker_success"] = False
        pk.markers["_blind_poker"] = True
        qk = make_card("quacks")
        qk.markers["energy_cubes"] = 1
        qk.markers["_blind_quacks"] = True
        rtr_after = make_card("read-the-radar")
        g_t0.players[0].played_today = [pk, qk, rtr_after]
        g_t0.players[0].hand = [make_card("assorted-cutlery")]
        sim_no_kt = ai_term._prepare_observable_game(g_t0, 0)
        sim_no_kt._known_trunk_state = None
        sim_with_kt = ai_term._prepare_observable_game(g_t0, 0)
        sim_with_kt._known_trunk_state = (0, (make_card("waterski"),))
        v_no_kt = ai_term._evaluate_terminal_day(sim_no_kt, 0)
        v_with_kt = ai_term._evaluate_terminal_day(sim_with_kt, 0)
        self.assertAlmostEqual(v_no_kt, v_with_kt, places=9)

        # 3. Rollout must keep un-evaluated table_0 actions below best_blended
        # and pull from discard cleanly when Trunk has < 14 cards near reshuffle.
        g_ro = Game(
            create_default_deck(),
            [IridiumAI(random.Random(150 + i)) for i in range(4)],
            random.Random(155),
        )
        g_ro.setup()
        g_ro.day = 5
        g_ro.start_day()
        g_ro.discard.extend(g_ro.trunk[3:23])
        del g_ro.trunk[3:]
        ai_ro = g_ro.ais[0]
        base_sim = ai_ro._prepare_observable_game(g_ro, 0)
        best_by_action: dict[int | None, tuple[float, Game]] = {}
        for act_k, score_k in ((0, 20.0), (1, 19.6), (2, 19.2), (3, 18.8), (4, 18.4)):
            st = base_sim.copy_for_simulation()
            st.players[0].energy = max(0, 7 - act_k)
            st.players[0].hand.pop(min(act_k, len(st.players[0].hand) - 1))
            if act_k == 4:
                # 5th contender stays un-evaluated on Day 5 (contenders[:4]).
                st.players[0].energy = 1
            best_by_action[act_k] = (score_k, st)
        best_acts, best_blended = ai_ro._refine_with_next_day_rollout(
            base_sim, 0, best_by_action, 20.0
        )
        self.assertTrue(best_acts)
        for act_k, (sc_k, _) in best_by_action.items():
            if act_k not in best_acts:
                self.assertLess(sc_k, best_blended)

    def test_tactical_overrides_invariance_and_non_mutation(self) -> None:
        def snap_overrides(scramble_seed: int) -> tuple:
            g = Game(
                create_default_deck(daily_conditions=True),
                [IridiumAI(random.Random(210 + i)) for i in range(4)],
                random.Random(215),
                daily_conditions=True,
                characters=True,
            )
            g.setup()
            g.day = 4
            g.start_day()
            sc_rng = random.Random(scramble_seed)
            for opp_i in range(1, 4):
                sc_rng.shuffle(g.players[opp_i].hand)
            sc_rng.shuffle(g.trunk)
            sc_rng.shuffle(g._condition_deck)
            g.rng.seed(scramble_seed + 555)
            rng_before = g.rng.getstate()
            ai = g.ais[0]

            # Navy SEALing discard choice
            ns_opts = tuple(g.players[0].hand[:3])
            g.players[0].played_today.append(make_card("navy-sealing"))
            ns_pick = ai.choose_cards_to_discard(g, 0, ns_opts)
            g.players[0].played_today.pop()

            # Scrabble discard choice
            sc_opts = tuple(g.players[0].hand[:3])
            g.players[0].played_today.append(make_card("scrabble"))
            sc_pick = ai.choose_cards_to_discard(g, 0, sc_opts)
            g.players[0].played_today.pop()

            # Christmas Name Draw card target
            opp_c1, opp_c2 = make_card("waterski"), make_card("doritos")
            g.players[1].played_today.append(opp_c1)
            g.players[2].played_today.append(opp_c2)
            cnd = make_card("christmas-name-draw")
            g.players[0].played_today.append(cnd)
            cnd_pick = ai.choose_card_target(g, 0, (opp_c1, opp_c2))
            g.players[0].played_today.pop()
            g.players[1].played_today.pop()
            g.players[2].played_today.pop()

            # Puerto Rico suitcase target
            pr = make_card("puerto-rico")
            g.players[0].played_today.append(pr)
            pr_pick = ai.choose_suitcase_target(g, 0, g.suitcase)
            g.players[0].played_today.pop()

            # Quacks optional draw
            qk = make_card("quacks")
            qk.markers["energy_cubes"] = 1
            g.players[0].played_today.append(qk)
            qk_opt = ai.choose_optional_action(g, 0, "draw_another_card")
            g.players[0].played_today.pop()

            self.assertEqual(g.rng.getstate(), rng_before)
            for c in (*g.players[0].hand, *g.suitcase, cnd, pr, opp_c1, opp_c2):
                self.assertEqual(c.markers, {})
            self.assertEqual(qk.markers, {"energy_cubes": 1})
            return ns_pick, sc_pick, cnd_pick, pr_pick, qk_opt

        self.assertEqual(snap_overrides(1), snap_overrides(777777))


if __name__ == "__main__":
    unittest.main()
