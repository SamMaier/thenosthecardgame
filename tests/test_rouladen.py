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

    def test_survives_when_leading_or_tied_today_and_discounts_tomorrow_cards(
        self,
    ) -> None:
        for opp_today_fun in (1, 2):
            with self.subTest(opp_today_fun=opp_today_fun):
                game = empty_game()
                p0 = game.players[0]
                p1 = game.players[1]
                # Prior cumulative Fun must not matter for today's Fun comparison.
                p0.fun = 0
                p1.fun = 20
                p0.energy = 7
                p1.energy = 7
                p0.hand.extend([make_card("rouladen"), make_card("biography")])
                p1.hand.append(
                    make_card("tres-fute" if opp_today_fun == 1 else "biography")
                )

                rouladen = game.play_card(0, 0)
                game.play_card(0, 0)  # 2 Fun today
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

    def test_discarded_when_failing_to_score_most_fun_today(self) -> None:
        game = empty_game()
        p0 = game.players[0]
        p1 = game.players[1]
        p0.energy = 7
        p1.energy = 7
        p0.hand.extend([make_card("rouladen"), make_card("biography")])
        p1.hand.append(make_card("waterski"))

        rouladen = game.play_card(0, 0)
        game.play_card(0, 0)  # 2 today
        game.play_card(1, 0)  # 6 today
        game.end_day()

        self.assertEqual(p0.tomorrow_cards, [])
        self.assertIn(rouladen, game.discard)
        self.assertFalse(rouladen.is_tomorrow)

    def test_fast_sim_and_osmium_end_day_parity(self) -> None:
        from thenos.ais import OsmiumAI
        from thenos.ais.carbon import _carbon_copy_game
        from thenos.ais.hydrogen import _hydrogen_copy_game

        eval_vals: dict[str, float] = {}
        for opp_slug, expected_survives in (("biography", True), ("waterski", False)):
            with self.subTest(opp_slug=opp_slug):
                game = empty_game()
                game.day = 3
                game._is_setup = True
                game.suitcase = [make_card("nap") for _ in range(4)]
                game.trunk = [make_card("nap") for _ in range(12)]
                p0 = game.players[0]
                p1 = game.players[1]
                p0.energy = 7
                p1.energy = 7
                p0.played_today = [make_card("rouladen"), make_card("biography")]
                p1.played_today = [make_card(opp_slug)]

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

                # OsmiumAI terminal evaluation sees Tomorrow Rouladen only when it survives.
                g_eval = empty_game()
                g_eval.day = 3
                g_eval._is_setup = True
                g_eval.suitcase = [make_card("nap") for _ in range(4)]
                g_eval.trunk = [make_card("nap") for _ in range(12)]
                g_eval.players[0].played_today = [
                    make_card("rouladen"),
                    make_card("biography"),
                ]
                g_eval.players[1].played_today = [make_card(opp_slug)]
                for p in g_eval.players:
                    p.asleep = True
                ai = OsmiumAI(random.Random(101))
                osim = ai._prepare_observable_game(g_eval, 0)
                eval_vals[opp_slug] = ai._evaluate_terminal_day(osim, 0)

        self.assertGreater(eval_vals["biography"], eval_vals["waterski"])

    def test_asleep_choose_suitcase_card_respects_rouladen_survival_pre_end_day(self) -> None:
        from thenos.ais import IridiumAI
        from thenos.ais.osmium import OsmiumAI, _build_asleep_next_tomorrow

        for ai_cls in (OsmiumAI, IridiumAI):
            for opp_slug, expect_kept in (("nap", True), ("waterski", False)):
                with self.subTest(ai=ai_cls.__name__, opp_slug=opp_slug):
                    game = empty_game()
                    game.day = 3
                    game._is_setup = True
                    game._fun_at_start_of_day = [0, 0, 0, 0]
                    game.players[0].asleep = True
                    game.players[0].played_today = [
                        make_card("rouladen"),
                        make_card("biography"),
                    ]
                    game.players[1].played_today = [make_card(opp_slug)]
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


if __name__ == "__main__":
    unittest.main()
