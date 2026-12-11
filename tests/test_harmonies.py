import unittest

from thenos.ais import OsmiumAI
from thenos.ais.carbon import _carbon_copy_game
from thenos.ais.hydrogen import _hydrogen_copy_game
from thenos.cards import make_card
from tests.helpers import empty_game


class HarmoniesTests(unittest.TestCase):
    def test_printed_values_and_tags(self) -> None:
        card = make_card("harmonies")

        self.assertEqual(card.title, "Harmonies")
        self.assertEqual(card.definition.cost, 3)
        self.assertEqual(card.definition.base_fun, 2)
        self.assertEqual(card.definition.tags, frozenset({"Board Game"}))

    def test_boosts_board_games_and_penalizes_other_main_tags_before_and_after(
        self,
    ) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 20
        player.hand.extend(
            [
                make_card("splendor"),          # Board Game (base 2) -> +2 = 4
                make_card("spa-day"),           # Relax, Social (base 2) -> -1 = 1
                make_card("harmonies"),         # Board Game (base 2) -> 2 (does not modify self)
                make_card("fit-to-print"),      # Board Game, Indoors (base 2 + 4 = 6) -> +2 = 8
                make_card("bend-the-rules"),    # Board Game, Social (base 0) -> +2 - 1 = 1
                make_card("bug-spray"),         # Item, Outdoors (base 0) -> 0 (untouched)
                make_card("waterski"),          # Exercise, Outdoors (base 6) -> -1 = 5
            ]
        )

        splendor = game.play_card(0, 0)
        spa_day = game.play_card(0, 0)
        harmonies = game.play_card(0, 0)
        ftp = game.play_card(0, 0)
        btr = game.play_card(0, 0)
        bug_spray = game.play_card(0, 0)
        waterski = game.play_card(0, 0)

        self.assertEqual(game.card_fun(0, splendor), 4)
        self.assertEqual(game.card_fun(0, spa_day), 1)
        self.assertEqual(game.card_fun(0, harmonies), 2)
        self.assertEqual(game.card_fun(0, ftp), 8)
        self.assertEqual(game.card_fun(0, btr), 1)
        self.assertEqual(game.card_fun(0, bug_spray), 0)
        # Bug Spray gives Outdoors after it +1 -> Waterski: 6 - 1 (Harmonies) + 1 (Bug Spray) = 6
        self.assertEqual(game.card_fun(0, waterski), 6)

    def test_left_to_right_with_multiplier_and_visibility(self) -> None:
        # Harmonies -> Work Call -> Waterski: (6 - 1) * 2 = 10
        g1 = empty_game()
        g1.players[0].energy = 20
        g1.players[0].hand.extend(
            [make_card("harmonies"), make_card("work-call"), make_card("waterski")]
        )
        h1 = g1.play_card(0, 0)
        g1.play_card(0, 0)
        w1 = g1.play_card(0, 0)
        self.assertEqual(g1.card_fun(0, w1), 10)

        # Work Call -> Waterski -> Harmonies: (6 * 2) - 1 = 11
        g2 = empty_game()
        g2.players[0].energy = 20
        g2.players[0].hand.extend(
            [make_card("work-call"), make_card("waterski"), make_card("harmonies")]
        )
        g2.play_card(0, 0)
        w2 = g2.play_card(0, 0)
        h2 = g2.play_card(0, 0)
        self.assertEqual(g2.card_fun(0, w2), 11)

        # Removing Harmonies removes its modifier.
        g2.players[0].played_today.remove(h2)
        g2.discard_card(h2)
        self.assertEqual(g2.card_fun(0, w2), 12)

        # Removing h1 also removes its modifier.
        g1.players[0].played_today.remove(h1)
        g1.discard_card(h1)
        self.assertEqual(g1.card_fun(0, w1), 12)

    def test_fast_sim_scoring_parity(self) -> None:
        osmium = OsmiumAI()
        for slugs in (
            ["splendor", "harmonies", "waterski"],
            ["harmonies", "work-call", "waterski"],
            ["work-call", "waterski", "harmonies"],
            ["bend-the-rules", "harmonies", "bug-spray"],
        ):
            with self.subTest(slugs=slugs):
                g = empty_game()
                g.trunk = [make_card("nap") for _ in range(12)]
                g.suitcase = [make_card("nap") for _ in range(4)]
                g.players[0].energy = 20
                g.players[0].hand.extend(make_card(s) for s in slugs)
                sim = osmium._prepare_observable_game(g, 0)
                for _ in slugs:
                    g.play_card(0, 0)
                    sim.play_card(0, 0)
                exact = sum(g.card_fun(0, c) for c in g.players[0].played_today)
                self.assertEqual(sim.score_played_today_fast(0)[0], exact)
                self.assertEqual(_hydrogen_copy_game(g).score_played_today_fast(0)[0], exact)
                csim = _carbon_copy_game(g)
                csim.end_day()
                self.assertEqual(csim.players[0].fun, exact)


if __name__ == "__main__":
    unittest.main()
