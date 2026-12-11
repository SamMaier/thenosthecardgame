import unittest

from thenos.ais import OsmiumAI
from thenos.ais.carbon import _carbon_copy_game
from thenos.ais.hydrogen import _hydrogen_copy_game
from thenos.cards import make_card
from tests.helpers import empty_game


class LearnWatersportTests(unittest.TestCase):
    def test_printed_values_and_moves_to_tomorrow(self) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 7
        player.hand.append(make_card("learn-watersport"))

        card = game.play_card(0, 0)

        self.assertEqual(card.title, "Learn Watersport")
        self.assertEqual(card.definition.cost, 5)
        self.assertEqual(card.definition.base_fun, 0)
        self.assertEqual(
            card.definition.tags,
            frozenset({"Exercise", "Outdoors"}),
        )
        self.assertEqual(player.energy, 2)
        self.assertEqual(game.card_fun(0, card), 0)

        game.end_day()
        self.assertEqual(player.fun, 0)
        self.assertEqual(player.tomorrow_cards, [card])
        self.assertTrue(card.is_tomorrow)

    def test_tomorrow_doubles_exercise_and_penalizes_other_main_tags(self) -> None:
        game = empty_game()
        player = game.players[0]
        lw = make_card("learn-watersport")
        lw.is_tomorrow = True
        player.tomorrow_cards.append(lw)
        player.energy = 30
        player.hand.extend(
            [
                make_card("waterski"),            # Exercise, Outdoors (6) -> 6*2 = 12
                make_card("family-baseball-game"),# Exercise, Social, Outdoors (5) -> 5*2 - 2 = 8
                make_card("spa-day"),             # Relax, Social (2) -> 2 - 2 = 0 (only -2 once)
                make_card("splendor"),            # Board Game (2) -> 2 - 2 = 0 (and -1 from FBG = -1)
                make_card("fajitas"),             # Food (0) -> 0 - 2 = -2
                make_card("bug-spray"),           # Item, Outdoors (0) -> 0 (untouched)
            ]
        )

        waterski = game.play_card(0, 0)
        fbg = game.play_card(0, 0)
        spa_day = game.play_card(0, 0)
        splendor = game.play_card(0, 0)
        fajitas = game.play_card(0, 0)
        bug_spray = game.play_card(0, 0)

        self.assertEqual(game.card_fun(0, waterski), 12)
        self.assertEqual(game.card_fun(0, fbg), 8)
        # Spa Day: 2 - 2 (LW) - 1 (FBG) = -1
        self.assertEqual(game.card_fun(0, spa_day), -1)
        # Splendor: 2 - 2 (LW) - 1 (FBG) = -1
        self.assertEqual(game.card_fun(0, splendor), -1)
        self.assertEqual(game.card_fun(0, fajitas), -2)
        self.assertEqual(game.card_fun(0, bug_spray), 0)

        # Active Tomorrow card is discarded after its active day.
        game.end_day()
        self.assertEqual(player.tomorrow_cards, [])
        self.assertIn(lw, game.discard)

    def test_left_to_right_with_tomorrow_and_today_modifiers(self) -> None:
        # Teach Kid to Ski (+2 Exercise) before Learn Watersport (*2 Exercise): (6 + 2) * 2 = 16
        g1 = empty_game()
        t1 = make_card("teach-kid-to-ski")
        t1.is_tomorrow = True
        lw1 = make_card("learn-watersport")
        lw1.is_tomorrow = True
        g1.players[0].tomorrow_cards.extend([t1, lw1])
        g1.players[0].energy = 10
        g1.players[0].hand.append(make_card("waterski"))
        ws1 = g1.play_card(0, 0)
        self.assertEqual(g1.card_fun(0, ws1), 16)

        # Learn Watersport before Teach Kid to Ski: (6 * 2) + 2 = 14
        g2 = empty_game()
        lw2 = make_card("learn-watersport")
        lw2.is_tomorrow = True
        t2 = make_card("teach-kid-to-ski")
        t2.is_tomorrow = True
        g2.players[0].tomorrow_cards.extend([lw2, t2])
        g2.players[0].energy = 10
        g2.players[0].hand.append(make_card("waterski"))
        ws2 = g2.play_card(0, 0)
        self.assertEqual(g2.card_fun(0, ws2), 14)

    def test_fast_sim_scoring_parity(self) -> None:
        osmium = OsmiumAI()
        g = empty_game()
        g.trunk = [make_card("nap") for _ in range(12)]
        g.suitcase = [make_card("nap") for _ in range(4)]
        lw = make_card("learn-watersport")
        lw.is_tomorrow = True
        g.players[0].tomorrow_cards.append(lw)
        g.players[0].energy = 25
        slugs = ["stretch", "waterski", "family-baseball-game", "splendor", "bug-spray"]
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

    def test_iridium_preserves_order_with_additive_tomorrow_modifier(self) -> None:
        import random
        from thenos.ais import IridiumAI
        from thenos.ais.hydrogen import _COMM_NONE, _HYDROGEN_META_BY_SLUG
        from thenos.ais.osmium import _ensure_osmium_caches

        _ensure_osmium_caches()
        self.assertEqual(_HYDROGEN_META_BY_SLUG["learn-watersport"].comm_kind, _COMM_NONE)

        g = empty_game()
        g.day = 1
        g._is_setup = True
        g.trunk = [make_card("nap") for _ in range(12)]
        g.suitcase = [make_card("nap") for _ in range(4)]
        for p in g.players[1:]:
            p.asleep = True
        g.players[0].energy = 7
        g.players[0].hand = [
            make_card("learn-watersport"),
            make_card("wildlife-spotting"),
            make_card("waterski"),
        ]
        ai = IridiumAI(random.Random(11))
        choice = ai.choose_card_to_play(g, 0, (0, 1, 2))
        # Wildlife Spotting before Learn Watersport doubles (+2) -> (6 + 2) * 2 = 16 vs 14.
        self.assertEqual(g.players[0].hand[choice].definition.slug, "wildlife-spotting")


if __name__ == "__main__":
    unittest.main()
