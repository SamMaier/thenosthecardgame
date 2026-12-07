import random
import unittest

from thenos.cards import make_card
from tests.helpers import empty_game


class RouladenTests(unittest.TestCase):
    def test_printed_values_and_tags(self) -> None:
        card = make_card("rouladen")

        self.assertEqual(card.title, "Rouladen")
        self.assertEqual(card.definition.cost, 2)
        self.assertEqual(card.definition.base_fun, 0)
        self.assertEqual(card.definition.tags, frozenset({"Food"}))

    def test_survives_when_scoring_at_least_six_fun_today_and_discounts_tomorrow_cards(
        self,
    ) -> None:
        for opp_slug in ("nap", "wakeboard"):
            with self.subTest(opp_slug=opp_slug):
                game = empty_game()
                p0 = game.players[0]
                p1 = game.players[1]
                # Prior cumulative Fun and opponent Fun must not affect Rouladen's threshold.
                p0.fun = 0
                p1.fun = 20
                p0.energy = 7
                p1.energy = 10
                p0.hand.extend([make_card("rouladen"), make_card("agricola")])
                p1.hand.append(make_card(opp_slug))

                rouladen = game.play_card(0, 0)
                game.play_card(0, 0)  # 6 Fun today (>= 6)
                game.play_card(1, 0)
                game.end_day()

                self.assertEqual(p0.tomorrow_cards, [rouladen])
                self.assertTrue(rouladen.is_tomorrow)

                game.start_day()
                cheap = make_card("cheap-white")
                free_card = make_card("tres-fute")
                p0.hand.extend([cheap, free_card])

                self.assertEqual(game.energy_cost(0, cheap), 1)
                self.assertEqual(game.energy_cost(0, free_card), 0)
                game.play_card(0, 0)
                game.play_card(0, 0)
                self.assertEqual(p0.energy, 6)

                game.end_day()
                self.assertEqual(p0.tomorrow_cards, [])
                self.assertIn(rouladen, game.discard)

    def test_discarded_when_scoring_less_than_six_fun_today(self) -> None:
        game = empty_game()
        p0 = game.players[0]
        p0.fun = 20  # Prior cumulative Fun must not count toward today's 6 Fun.
        p0.energy = 7
        p0.hand.extend([make_card("rouladen"), make_card("beaver-burgers")])

        rouladen = game.play_card(0, 0)
        game.play_card(0, 0)  # 5 Fun today (< 6)
        game.end_day()

        self.assertEqual(p0.tomorrow_cards, [])
        self.assertIn(rouladen, game.discard)
        self.assertFalse(rouladen.is_tomorrow)

    def test_fast_sim_and_osmium_end_day_parity(self) -> None:
        from thenos.ais import OsmiumAI
        from thenos.ais.carbon import _carbon_copy_game
        from thenos.ais.hydrogen import _hydrogen_copy_game

        eval_vals: dict[str, float] = {}
        for partner_slug, expected_survives in (
            ("agricola", True),
            ("beaver-burgers", False),
        ):
            with self.subTest(partner_slug=partner_slug):
                game = empty_game()
                game.day = 3
                game._is_setup = True
                game.suitcase = [make_card("nap") for _ in range(4)]
                game.trunk = [make_card("nap") for _ in range(12)]
                p0 = game.players[0]
                p1 = game.players[1]
                p0.energy = 7
                p1.energy = 7
                p0.played_today = [make_card("rouladen"), make_card(partner_slug)]
                p1.played_today = [make_card("wakeboard")]

                hsim = _hydrogen_copy_game(game)
                hsim.end_day()
                csim = _carbon_copy_game(game)
                csim.end_day()
                game.end_day()

                self.assertEqual(bool(p0.tomorrow_cards), expected_survives)
                self.assertEqual(
                    bool(hsim.players[0].tomorrow_cards), expected_survives
                )
                self.assertEqual(
                    bool(csim.players[0].tomorrow_cards), expected_survives
                )

                # OsmiumAI terminal evaluation sees Tomorrow Rouladen only when it survives,
                # and inline end-day matches the complex-end-day fallback.
                from thenos.ais.hydrogen import _PF_HAS_COMPLEX_END_DAY

                g_eval = empty_game()
                g_eval.day = 3
                g_eval._is_setup = True
                g_eval.suitcase = [make_card("nap") for _ in range(4)]
                g_eval.trunk = [make_card("nap") for _ in range(12)]
                g_eval.players[0].played_today = [
                    make_card("rouladen"),
                    make_card(partner_slug),
                ]
                g_eval.players[1].played_today = [make_card("wakeboard")]
                for p in g_eval.players:
                    p.asleep = True
                ai = OsmiumAI(random.Random(101))
                osim = ai._prepare_observable_game(g_eval, 0)
                osim_fb = _hydrogen_copy_game(osim)
                osim_fb._p_flags[0] |= _PF_HAS_COMPLEX_END_DAY  # type: ignore[attr-defined]
                val_inline = ai._evaluate_terminal_day(osim, 0)
                val_fb = ai._evaluate_terminal_day(osim_fb, 0)
                self.assertAlmostEqual(val_inline, val_fb, places=7)
                eval_vals[partner_slug] = val_inline

        # Margin must strictly exceed the +1 base Fun difference between Agricola (6) and Beaver Burgers (5).
        self.assertGreater(eval_vals["agricola"] - eval_vals["beaver-burgers"], 1.5)

    def test_asleep_choose_suitcase_card_respects_rouladen_survival_pre_end_day(self) -> None:
        from thenos.ais import IridiumAI
        from thenos.ais.osmium import OsmiumAI, _build_asleep_next_tomorrow

        for ai_cls in (OsmiumAI, IridiumAI):
            for partner_slug, expect_kept in (
                ("agricola", True),
                ("beaver-burgers", False),
            ):
                with self.subTest(ai=ai_cls.__name__, partner_slug=partner_slug):
                    game = empty_game()
                    game.day = 3
                    game._is_setup = True
                    game._fun_at_start_of_day = [0, 0, 0, 0]
                    game.players[0].asleep = True
                    game.players[0].played_today = [
                        make_card("rouladen"),
                        make_card(partner_slug),
                    ]
                    game.players[1].played_today = [make_card("wakeboard")]
                    ai = ai_cls(random.Random(202))
                    sim = ai._prepare_observable_game(game, 0)
                    next_tom = _build_asleep_next_tomorrow(
                        game, 0, game.players[0], sim.players[0]
                    )
                    self.assertEqual(
                        any(c.definition.slug == "rouladen" for c in next_tom),
                        expect_kept,
                    )
                    idx = ai.choose_suitcase_card(
                        game,
                        0,
                        [make_card("nap"), make_card("splendor")],
                    )
                    self.assertIn(idx, (0, 1))

    def test_solo_post_end_day_rescore_does_not_count_toward_six_fun_threshold(
        self,
    ) -> None:
        game = empty_game()
        p0 = game.players[0]
        p0.energy = 10
        # Rouladen (0) + Solo (3) + Biography (2) = 5 Fun at END OF DAY (< 6),
        # even though Solo rescores +3 in on_after_end_day for 8 total Fun.
        p0.hand.extend(
            [make_card("rouladen"), make_card("solo"), make_card("biography")]
        )
        rouladen = game.play_card(0, 0)
        game.play_card(0, 0)
        game.play_card(0, 0)
        game.end_day()

        self.assertEqual(p0.fun, 8)
        self.assertEqual(p0.tomorrow_cards, [])
        self.assertIn(rouladen, game.discard)

    def test_leftovers_and_wedding_anniversary_copy_respect_six_fun_threshold(
        self,
    ) -> None:
        for partner_slug, expect_kept in (
            ("beaver-burgers", False),
            ("agricola", True),
        ):
            with self.subTest(copy_via="leftovers", partner_slug=partner_slug):
                game = empty_game()
                p0 = game.players[0]
                p0.energy = 12
                p0.hand.extend(
                    [
                        make_card("rouladen"),
                        make_card("leftovers"),
                        make_card(partner_slug),
                    ]
                )
                game.play_card(0, 0)
                game.play_card(0, 0)  # copies Rouladen (only prior Food)
                game.play_card(0, 0)
                game.end_day()
                self.assertEqual(len(p0.tomorrow_cards), 2 if expect_kept else 0)

            with self.subTest(
                copy_via="wedding-anniversary", partner_slug=partner_slug
            ):
                game = empty_game()
                p0 = game.players[0]
                p1 = game.players[1]
                p0.energy = 12
                p1.played_today.append(make_card("rouladen"))
                p0.hand.extend(
                    [make_card("wedding-anniversary"), make_card(partner_slug)]
                )
                game.play_card(0, 0)  # copies p1's Rouladen
                game.play_card(0, 0)
                game.end_day()
                self.assertEqual(len(p0.tomorrow_cards), 1 if expect_kept else 0)

    def test_continuation_potential_preserves_rouladen_and_matches_fallback(
        self,
    ) -> None:
        from thenos.ais import IridiumAI
        from thenos.ais.hydrogen import _hydrogen_copy_game

        game = empty_game()
        game.day = 2
        game._is_setup = True
        game.suitcase = [make_card("nap") for _ in range(4)]
        game.trunk = [make_card("nap") for _ in range(12)]
        p0 = game.players[0]
        p0.energy = 5
        p0.played_today = [make_card("rouladen")]
        p0.hand = [make_card("agricola")]  # cost 5, 6 Fun -> reaches >= 6

        ai = IridiumAI(random.Random(303))
        hsim = _hydrogen_copy_game(game)
        cp_fast = ai._continuation_potential(hsim, 0)
        cp_fallback = ai._continuation_potential(game, 0)
        self.assertAlmostEqual(cp_fast, cp_fallback, places=9)

        # Stranded Rouladen (cannot reach 6 Fun with remaining hand/energy) gets less continuation.
        game.players[0].hand = [make_card("tres-fute")]  # 1 Fun only
        hsim_low = _hydrogen_copy_game(game)
        cp_low_fast = ai._continuation_potential(hsim_low, 0)
        cp_low_fallback = ai._continuation_potential(game, 0)
        self.assertAlmostEqual(cp_low_fast, cp_low_fallback, places=9)
        self.assertGreater(cp_fast, cp_low_fast)


if __name__ == "__main__":
    unittest.main()
