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
from thenos.ais.hydrogen import _PF_HAS_COMPLEX_END_DAY, _hydrogen_copy_game
import thenos.ais.iridium as iridium_mod
from thenos.ais.iridium import (
    _IRIDIUM_INFO_EARLY_TITLES,
    _IRIDIUM_LARGE_RESERVE_CACHE,
    _IRIDIUM_RESERVE_EVAL_CACHE,
    _IRIDIUM_SPEC_BY_SLUG,
    _ensure_iridium_caches,
    _extract_iridium_features,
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
    _current_day_fun_est,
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
            with self.assertRaises(ValueError):
                iridium_mod.set_iridium_weights([])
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

    def test_inline_photo_shoot_rouladen_euchre_awards_parity(self) -> None:
        _ensure_iridium_caches()
        ai = IridiumAI(random.Random(101))
        osm = OsmiumAI(random.Random(102))

        # 1) Euchre Awards Ceremony fast scoring parity (0, 1, 2+ Board Games + Work Call / Bring a Friend).
        euchre_cases = [
            ["euchre-awards-ceremony"],
            ["euchre", "euchre-awards-ceremony"],
            ["solo", "euchre", "euchre-awards-ceremony"],
            ["euchre", "work-call", "euchre-awards-ceremony"],
            ["bring-a-friend", "euchre", "euchre-awards-ceremony"],
        ]
        for slugs in euchre_cases:
            g = _iridium_game(seed=200)
            g.day = 3
            g._is_setup = True
            g.players[0].played_today = [make_card(s) for s in slugs]
            g._sync_played_today_tags(g.players[0])
            g.trunk = [make_card("bubly") for _ in range(8)]
            sim = _hydrogen_copy_game(g)
            fast_score, _ = sim.score_played_today_fast(0)  # type: ignore[attr-defined]
            ref_score = sum(g.card_fun(0, c) for c in g.players[0].played_today)
            self.assertEqual(fast_score, ref_score, msg=f"Mismatch for {slugs}")

        # 2) Rouladen Tomorrow -1 energy cost reduction floored at 0.
        g_cost = _iridium_game(seed=201)
        g_cost.day = 3
        g_cost._is_setup = True
        roul_tom = make_card("rouladen")
        roul_tom.is_tomorrow = True
        g_cost.players[0].tomorrow_cards = [roul_tom]
        test_hand = [
            make_card("bubly"),
            make_card("quacks"),
            make_card("newfangled-tres-fute"),
            make_card("euchre-tournament"),
        ]
        g_cost.players[0].hand = test_hand
        sim_cost = _hydrogen_copy_game(g_cost)
        for hc, sc in zip(test_hand, sim_cost.players[0].hand):
            self.assertEqual(sim_cost.energy_cost(0, sc), g_cost.energy_cost(0, hc))

        # 3) Inline end-day parity for Photo Shoot (single/double, <=10, >10, neg),
        # Rouladen (<6 / >=6, with Photo Shoot & opponent ahead), Solo + opp Photo Shoot, and Nos Shirt + Photo Shoot.
        def check_end_day_parity(
            day: int,
            p0_played_slugs: list[str],
            p0_tom_slugs: list[str],
            p1_played_slugs: list[str],
            p1_tom_slugs: list[str],
            *,
            p0_hand_slugs: list[str] = (),
        ) -> tuple[int, int]:
            g = _iridium_game(seed=300 + day)
            g.day = day
            g._is_setup = True
            for pi in range(4):
                g.players[pi].asleep = True
                g.players[pi].fun = 0
            g._fun_at_start_of_day = [0, 0, 0, 0]
            g.trunk = [make_card("bubly") for _ in range(16)]
            g.players[0].hand = [make_card(s) for s in p0_hand_slugs]
            g.players[0].played_today = [make_card(s) for s in p0_played_slugs]
            g._sync_played_today_tags(g.players[0])
            for s in p0_tom_slugs:
                tc = make_card(s)
                tc.is_tomorrow = True
                g.players[0].tomorrow_cards.append(tc)
            g.players[1].played_today = [make_card(s) for s in p1_played_slugs]
            g._sync_played_today_tags(g.players[1])
            for s in p1_tom_slugs:
                tc = make_card(s)
                tc.is_tomorrow = True
                g.players[1].tomorrow_cards.append(tc)

            sim = _hydrogen_copy_game(g)
            sim._fun_at_start_of_day = (0, 0, 0, 0)  # type: ignore[attr-defined]
            sim_fb = _hydrogen_copy_game(g)
            sim_fb._fun_at_start_of_day = (0, 0, 0, 0)  # type: ignore[attr-defined]
            sim_fb._p_flags[0] |= _PF_HAS_COMPLEX_END_DAY  # type: ignore[attr-defined]
            val_osm = osm._evaluate_terminal_day(sim, 0, turns_from_root=1, root_skipped_turns=0)
            val_osm_fb = osm._evaluate_terminal_day(sim_fb, 0, turns_from_root=1, root_skipped_turns=0)
            val_iri = ai._evaluate_terminal_day(sim, 0, turns_from_root=1, root_skipped_turns=0)
            self.assertAlmostEqual(val_osm, val_osm_fb, places=7)

            g.end_day()
            ref_fun = g.players[0].fun
            if day == DAYS_PER_GAME:
                self.assertAlmostEqual(val_osm, float(ref_fun), places=7)
                self.assertAlmostEqual(val_iri, float(ref_fun), places=7)
            else:
                g_after_sim = _hydrogen_copy_game(g)
                dl = DAYS_PER_GAME - day
                v_osm_after = osm._evaluate_tomorrow_and_reserve_fast(
                    g_after_sim, 0, g_after_sim.players[0].tomorrow_cards, days_left=dl
                )
                v_iri_after = ai._evaluate_tomorrow_and_reserve_fast(
                    g_after_sim, 0, g_after_sim.players[0].tomorrow_cards, days_left=dl
                )
                ftb_osm = osm._first_to_bed_value(sim, 0)
                ftb_iri = ai._first_to_bed_value(sim, 0)
                self.assertAlmostEqual(val_osm - ftb_osm, float(ref_fun) + v_osm_after, places=7)
                self.assertAlmostEqual(val_iri - ftb_iri, float(ref_fun) + v_iri_after, places=7)
            return ref_fun, len(g.players[0].tomorrow_cards)

        self.assertEqual(check_end_day_parity(DAYS_PER_GAME, ["euchre", "euchre"], ["photo-shoot"], [], []), (8, 0))
        self.assertEqual(check_end_day_parity(DAYS_PER_GAME, ["euchre", "euchre", "euchre", "euchre-tournament"], ["photo-shoot"], [], []), (11, 0))
        self.assertEqual(check_end_day_parity(DAYS_PER_GAME, ["work-call"], ["photo-shoot"], [], []), (-8, 0))
        self.assertEqual(check_end_day_parity(DAYS_PER_GAME, ["euchre", "euchre"], ["photo-shoot", "photo-shoot"], [], []), (16, 0))
        self.assertEqual(check_end_day_parity(DAYS_PER_GAME, ["euchre", "euchre", "euchre"], ["photo-shoot", "photo-shoot"], [], []), (12, 0))
        self.assertEqual(check_end_day_parity(3, ["rouladen", "beaver-burgers"], [], [], []), (5, 0))
        self.assertEqual(check_end_day_parity(3, ["rouladen", "agricola"], [], ["wakeboard"], []), (6, 1))
        self.assertEqual(check_end_day_parity(3, ["rouladen", "euchre"], ["photo-shoot"], ["euchre"], []), (4, 0))
        self.assertEqual(check_end_day_parity(3, ["rouladen", "solo"], ["photo-shoot"], ["wakeboard"], []), (6, 1))
        self.assertEqual(check_end_day_parity(3, ["rouladen", "euchre", "euchre", "nos-shirt"], ["photo-shoot"], ["euchre", "euchre", "euchre"], [], p0_hand_slugs=["bubly"]), (8, 1))
        self.assertEqual(check_end_day_parity(DAYS_PER_GAME, ["solo", "euchre"], ["photo-shoot"], ["solo", "euchre"], ["photo-shoot"]), (13, 0))
        self.assertEqual(check_end_day_parity(DAYS_PER_GAME, ["solo", "euchre"], ["photo-shoot"], ["euchre", "euchre", "euchre"], ["photo-shoot"]), (10, 0))

    def test_iridium_v_theta_new_features_and_unsorted_parity(self) -> None:
        _ensure_iridium_caches()
        ai = IridiumAI(random.Random(404))
        slugs = [
            "adventure-race",
            "colouring",
            "euchre-awards-ceremony",
            "euchre",
            "adventure-race",
            "newfangled-tres-fute",
            "euchre",
            "bubly",
        ]
        for dl in (1, 2, 3, 4, 5):
            g = _iridium_game(seed=500 + dl)
            g.day = DAYS_PER_GAME - dl
            g._is_setup = True
            hand = [make_card(s) for s in slugs]
            random.Random(700 + dl).shuffle(hand)
            g.players[0].hand = hand
            tom_r = make_card("rouladen")
            tom_p = make_card("photo-shoot")
            tom_r.is_tomorrow = True
            tom_p.is_tomorrow = True
            toms = [tom_r, tom_p]

            feats, _ = _extract_iridium_features(g, 0, toms, days_left=dl)
            feat_idx = {idx for idx, _ in feats}
            self.assertTrue(
                {77, 78, 105, 106, 107, 110, 112, 113, 114}.issubset(feat_idx)
            )
            if dl >= 2:
                self.assertTrue(any(116 <= i < 232 for i in feat_idx))
            if dl == 1:
                self.assertIn(104, feat_idx)
                self.assertIn(109, feat_idx)
                self.assertTrue(any(232 <= i < 348 for i in feat_idx))

            v_feat = _iridium_reserve_score(g, 0, toms, dl)
            sim = _hydrogen_copy_game(g)
            ai._reserve_eval_cache.clear()
            v_fast_cold = ai._evaluate_tomorrow_and_reserve_fast(sim, 0, toms, days_left=dl)
            v_fast_warm = ai._evaluate_tomorrow_and_reserve_fast(sim, 0, toms, days_left=dl)
            h_specs = [_IRIDIUM_SPEC_BY_SLUG[c.definition.slug] for c in hand]
            t_specs = [_IRIDIUM_SPEC_BY_SLUG[c.definition.slug] for c in toms]
            v_plain = _iridium_reserve_score_plain_specs(h_specs, t_specs, dl)

            self.assertAlmostEqual(v_feat, v_fast_cold, places=9)
            self.assertAlmostEqual(v_feat, v_fast_warm, places=9)
            self.assertAlmostEqual(v_feat, v_plain, places=9)

        for dl in (1, 3):
            for extra_slugs, req_feats in (
                (["euchre", "newfangled-tres-fute"], {111}),
                (["euchre", "euchre", "euchre", "euchre", "butter-tarts"], {112, 115}),
            ):
                g_sub = _iridium_game(seed=600 + dl + len(extra_slugs))
                g_sub.day = DAYS_PER_GAME - dl
                g_sub._is_setup = True
                sub_hand = [make_card(s) for s in extra_slugs]
                g_sub.players[0].hand = sub_hand
                feats_s, _ = _extract_iridium_features(g_sub, 0, [], days_left=dl)
                self.assertTrue(req_feats.issubset({idx for idx, _ in feats_s}))

                v_feat_s = _iridium_reserve_score(g_sub, 0, [], dl)
                sim_s = _hydrogen_copy_game(g_sub)
                ai._reserve_eval_cache.clear()
                v_fast_s_cold = ai._evaluate_tomorrow_and_reserve_fast(sim_s, 0, [], days_left=dl)
                v_fast_s_warm = ai._evaluate_tomorrow_and_reserve_fast(sim_s, 0, [], days_left=dl)
                h_specs_s = [_IRIDIUM_SPEC_BY_SLUG[c.definition.slug] for c in sub_hand]
                v_plain_s = _iridium_reserve_score_plain_specs(h_specs_s, [], dl)

                self.assertAlmostEqual(v_feat_s, v_fast_s_cold, places=9)
                self.assertAlmostEqual(v_feat_s, v_fast_s_warm, places=9)
                self.assertAlmostEqual(v_feat_s, v_plain_s, places=9)

    def test_loop2_rollout_and_kayak_photo_branch(self) -> None:
        _ensure_iridium_caches()
        ai = IridiumAI(random.Random(606))
        osm = OsmiumAI(random.Random(607))

        g_l2 = _iridium_game(seed=620)
        g_l2.day = 4
        g_l2._is_setup = True
        g_l2.trunk = [make_card("euchre" if i % 2 == 0 else "solo") for i in range(18)]
        g_l2.discard = [make_card("bubly") for _ in range(6)]
        g_l2.suitcase = [make_card("bohnanza") for _ in range(4)]
        c_poker = make_card("poker")
        c_quacks = make_card("quacks")
        c_cutlery = make_card("assorted-cutlery")
        c_cutlery.markers["_blind_cutlery_ev"] = 2.0
        c_cutlery.markers["_trunk_risk_adj"] = -0.5
        g_l2.players[0].played_today = [c_poker, c_quacks, c_cutlery]
        sim_l2_clean = _hydrogen_copy_game(g_l2)
        c_poker.markers["_blind_poker"] = True
        c_quacks.markers["_blind_quacks"] = True
        sim_l2_blind = _hydrogen_copy_game(g_l2)
        loop2_adj = ai._iridium_loop2_adj(sim_l2_blind, 0)
        self.assertIsInstance(loop2_adj, float)
        g_l2.players[0].played_today[0].markers.clear()
        g_l2.players[0].played_today[1].markers.clear()
        sim_base = _hydrogen_copy_game(g_l2)
        _, b_clean = ai._refine_with_next_day_rollout(
            sim_base, 0, {0: (10.0, sim_l2_clean), 1: (10.5, sim_l2_blind)}, 10.5
        )
        self.assertEqual(c_cutlery.markers.get("_blind_cutlery_ev"), 2.0)
        self.assertIsInstance(b_clean, float)

        g_kp = _iridium_game(seed=630)
        g_kp.day = 4
        g_kp._is_setup = True
        g_kp.trunk = [make_card("bubly") for _ in range(12)]
        ps_tom = make_card("photo-shoot")
        ps_tom.is_tomorrow = True
        g_kp.players[0].tomorrow_cards = [ps_tom]
        g_kp.players[0].played_today = [make_card("work-call")]
        g_kp.players[0].energy = 10
        g_kp.players[0].hand = [make_card("kayak")]
        sim_kp = _hydrogen_copy_game(g_kp)
        osm_branches = osm._simulate_play_branches(sim_kp, 0, 0, None)
        iri_branches = ai._simulate_play_branches(sim_kp, 0, 0, None)
        osm_spends = {b.players[0].played_today[-1].markers.get("energy_cubes", 0) for b in osm_branches}
        iri_spends = {b.players[0].played_today[-1].markers.get("energy_cubes", 0): _current_day_fun_est(b, 0) for b in iri_branches}
        self.assertNotIn(5, osm_spends)
        self.assertEqual(iri_spends.get(5), 10.0)


if __name__ == "__main__":
    unittest.main()
