import unittest

from thenos.cards import make_card
from tests.helpers import empty_game


class EuchreAwardsCeremonyTests(unittest.TestCase):
    def test_printed_values_and_base_fun(self) -> None:
        card = make_card("euchre-awards-ceremony")

        self.assertEqual(card.title, "Euchre Awards Ceremony")
        self.assertEqual(card.definition.cost, 3)
        self.assertEqual(card.definition.base_fun, 0)
        self.assertEqual(
            card.definition.tags,
            frozenset({"Social", "Outdoors"}),
        )

    def test_doubles_only_last_board_game_before_it_and_no_picks(self) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 15
        tomorrow_bg = make_card("risk")
        tomorrow_bg.is_tomorrow = True
        player.tomorrow_cards.append(tomorrow_bg)

        earlier_bg = make_card("tres-fute")
        last_bg_before = make_card("solo")
        non_bg_between = make_card("m-ms")
        ceremony = make_card("euchre-awards-ceremony")
        bg_after = make_card("splendor")
        player.hand.extend(
            [earlier_bg, last_bg_before, non_bg_between, ceremony, bg_after]
        )

        game.suitcase = [make_card("waterski") for _ in range(4)]
        game.trunk = [make_card("nap") for _ in range(4)]

        for _ in range(5):
            game.play_card(0, 0)

        self.assertEqual(sum(player.picked_cards.values()), 0)
        self.assertEqual(game.card_fun(0, earlier_bg), 1)
        self.assertEqual(game.card_fun(0, last_bg_before), 6)
        self.assertEqual(game.card_fun(0, non_bg_between), 0)
        self.assertEqual(game.card_fun(0, ceremony), 0)
        self.assertEqual(game.card_fun(0, bg_after), 2)
        self.assertEqual(game.card_fun(0, tomorrow_bg), 0)

    def test_left_to_right_modifier_order_and_fast_sim_parity(self) -> None:
        from thenos.ais.carbon import _carbon_copy_game
        from thenos.ais.hydrogen import _hydrogen_copy_game

        game = empty_game()
        player = game.players[0]
        player.energy = 15
        # Left-to-right on Azul (base 2, Board Game):
        # High-End White (+2 Board Games after) -> Azul (2 + 2 = 4) -> Euchre Awards (4 * 2 = 8)
        # -> Nos Book (+1 all cards before) -> Azul becomes 8 + 1 = 9!
        hew = make_card("high-end-white")
        azul = make_card("azul")
        ceremony = make_card("euchre-awards-ceremony")
        nos_book = make_card("nos-book")
        player.hand.extend([hew, azul, ceremony, nos_book])

        for _ in range(4):
            game.play_card(0, 0)

        self.assertEqual(game.card_fun(0, azul), 9)
        exact_total = sum(game.card_fun(0, c) for c in player.played_today)
        self.assertEqual(exact_total, 13)

        hsim = _hydrogen_copy_game(game)
        self.assertEqual(hsim.score_played_today_fast(0)[0], exact_total)

        csim = _carbon_copy_game(game)
        csim.end_day()
        self.assertEqual(csim.players[0].fun, exact_total)

    def test_two_ceremonies_and_wedding_anniversary_copy_and_osmium_order(self) -> None:
        import random
        from thenos.ais.osmium import OsmiumAI
        from thenos.cards import CARD_REGISTRY
        from thenos.models import CardInstance

        game = empty_game()
        p0 = game.players[0]
        p0.energy = 15
        azul = make_card("azul")
        c1 = make_card("euchre-awards-ceremony")
        c2 = make_card("euchre-awards-ceremony")
        p0.hand.extend([azul, c1, c2])
        for _ in range(3):
            game.play_card(0, 0)
        # Azul (4) doubled twice => 16 Fun
        self.assertEqual(game.card_fun(0, azul), 16)

        game_wa = empty_game()
        pw = game_wa.players[0]
        pw.energy = 15
        game_wa.players[1].played_today = [make_card("euchre-awards-ceremony")]
        solo = make_card("solo")
        wa = CardInstance(9901, CARD_REGISTRY["wedding-anniversary"])
        pw.hand.extend([solo, wa])
        game_wa.play_card(0, 0)
        game_wa.play_card(0, 0)
        self.assertEqual(game_wa.card_fun(0, solo), 6)

        # OsmiumAI preserves prefix order while Euchre Awards Ceremony is in hand
        # (Splendor -> Azul -> EAC = 2 + 8 = 10, vs Azul -> Splendor -> EAC = 4 + 4 = 8).
        from thenos.ais.hydrogen import _HYDROGEN_META_BY_SLUG

        self.assertTrue(_HYDROGEN_META_BY_SLUG["euchre-awards-ceremony"].is_adj_prev_hand)
        g_ai = empty_game()
        g_ai.day = 6
        g_ai._is_setup = True
        g_ai.suitcase = [make_card("nap") for _ in range(4)]
        g_ai.trunk = [make_card("nap") for _ in range(10)]
        g_ai.players[0].energy = 7
        g_ai.players[0].hand = [
            make_card("splendor"),
            make_card("azul"),
            make_card("euchre-awards-ceremony"),
        ]
        ai = OsmiumAI(random.Random(303))
        sim = ai._prepare_observable_game(g_ai, 0)
        sim._capture_day_start_fun()
        act, val, _ = ai._search_best_day_plan_with_table(sim, 0, allow_bed_now=False)
        self.assertIn(act, (0, 1))  # Splendor->Azul->EAC or Azul->EAC->Splendor => 10 Fun
        self.assertAlmostEqual(val, 10.0, places=9)


if __name__ == "__main__":
    unittest.main()
