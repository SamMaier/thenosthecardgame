import unittest

from thenos.ais import OsmiumAI
from thenos.ais.carbon import _carbon_copy_game
from thenos.ais.hydrogen import _PF_HAS_COMPLEX_END_DAY, _hydrogen_copy_game
from thenos.ais.osmium import _projected_end_hand_size
from thenos.cards import make_card
from tests.helpers import empty_game


class UltimateFrisbeeTests(unittest.TestCase):
    def test_printed_values_and_tags(self) -> None:
        card = make_card("ultimate-frisbee")

        self.assertEqual(card.title, "Ultimate Frisbee")
        self.assertEqual(card.definition.cost, 3)
        self.assertEqual(card.definition.base_fun, 2)
        self.assertEqual(
            card.definition.tags,
            frozenset({"Exercise", "Outdoors"}),
        )

    def test_empty_hand_scores_seven_and_returns_to_hand(self) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 7
        card = make_card("ultimate-frisbee")
        player.hand.append(card)

        game.play_card(0, 0)
        self.assertEqual(player.energy, 4)
        self.assertEqual(game.card_fun(0, card), 7)

        game.end_day()

        self.assertEqual(player.fun, 7)
        self.assertIn(card, player.hand)
        self.assertNotIn(card, game.discard)
        self.assertEqual(player.played_today, [])
        self.assertEqual(player.acquired_cards["Ultimate Frisbee"], 0)
        self.assertEqual(game.stats.card_acquisitions["Ultimate Frisbee"], 0)

    def test_non_empty_hand_scores_two_and_discards(self) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 7
        card = make_card("ultimate-frisbee")
        player.hand.extend([card, make_card("biography")])

        game.play_card(0, 0)
        self.assertEqual(game.card_fun(0, card), 2)

        game.end_day()

        self.assertEqual(player.fun, 2)
        self.assertNotIn(card, player.hand)
        self.assertIn(card, game.discard)

    def test_returns_even_after_earlier_end_day_return_adds_to_hand(self) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 10
        chuck = make_card("chuck-a-frisbee")
        ult = make_card("ultimate-frisbee")
        player.hand.extend([chuck, ult])

        game.play_card(0, 0)
        game.play_card(0, 0)
        game.end_day()

        # Both Chuck a Frisbee and Ultimate Frisbee return to hand; hand was empty at END OF DAY.
        self.assertEqual(player.fun, 10)
        self.assertIn(chuck, player.hand)
        self.assertIn(ult, player.hand)
        self.assertNotIn(ult, game.discard)

    def test_wedding_anniversary_copying_ultimate_frisbee_reverts_on_return(
        self,
    ) -> None:
        game = empty_game()
        p0 = game.players[0]
        p0.energy = 10
        game.players[1].played_today.append(make_card("ultimate-frisbee"))
        p0.hand.append(make_card("wedding-anniversary"))

        wedding = game.play_card(0, 0)
        self.assertEqual(game.card_fun(0, wedding), 7)
        game.end_day()

        self.assertEqual(p0.fun, 7)
        self.assertIn(wedding, p0.hand)
        self.assertEqual(wedding.markers, {})
        self.assertIs(wedding.effective_behavior, wedding.definition.behavior)
        self.assertEqual(wedding.effective_cost, 0)

    def test_fast_sim_and_inline_end_day_parity(self) -> None:
        osmium = OsmiumAI()
        for extra_hand in ([], [make_card("nap")]):
            with self.subTest(hand_len=len(extra_hand)):
                g = empty_game()
                g.day = 3
                g._is_setup = True
                g.trunk = [make_card("nap") for _ in range(12)]
                g.suitcase = [make_card("nap") for _ in range(4)]
                for p in g.players[1:]:
                    p.asleep = True
                g.players[0].energy = 10
                g.players[0].hand.extend([make_card("ultimate-frisbee"), *extra_hand])
                g.play_card(0, 0)

                exact = sum(g.card_fun(0, c) for c in g.players[0].played_today)
                self.assertEqual(exact, 7 if not extra_hand else 2)
                self.assertEqual(_hydrogen_copy_game(g).score_played_today_fast(0)[0], exact)
                csim = _carbon_copy_game(g)
                csim.end_day()
                self.assertEqual(csim.players[0].fun, exact)

                self.assertEqual(
                    _projected_end_hand_size(g, 0),
                    1 if not extra_hand else len(extra_hand),
                )

                sim_inline = osmium._prepare_observable_game(g, 0)
                self.assertFalse(sim_inline._p_flags[0] & _PF_HAS_COMPLEX_END_DAY)
                v_inline = osmium._evaluate_terminal_day(sim_inline, 0)
                sim_full = osmium._prepare_observable_game(g, 0)
                sim_full._p_flags[0] |= _PF_HAS_COMPLEX_END_DAY
                v_full = osmium._evaluate_terminal_day(sim_full, 0)
                self.assertAlmostEqual(v_inline, v_full, places=6)

    def test_asleep_next_tomorrow_uses_end_day_hand_empty_snapshot(self) -> None:
        from thenos.ais.osmium import _build_asleep_next_tomorrow
        from thenos.models import PlayerState

        g = empty_game()
        p0 = g.players[0]
        p0.asleep = True
        p0.played_today = [make_card("ultimate-frisbee")]
        p0.hand = []

        # During playing phase (_end_day_hand_empty is None), picking adds a card before end_day.
        sim_p1 = PlayerState("Player 1")
        _build_asleep_next_tomorrow(g, 0, p0, sim_p1)
        self.assertEqual(sim_p1.hand, [])

        # During end_day (e.g. Cities and Knights pick #2 after pick #1 entered hand),
        # _end_day_hand_empty[0] is True so Ultimate Frisbee still returns to hand.
        p0.hand = [make_card("nap")]
        g._end_day_hand_empty = (True, False, False, False)
        sim_p2 = PlayerState("Player 1")
        _build_asleep_next_tomorrow(g, 0, p0, sim_p2)
        self.assertEqual([c.definition.slug for c in sim_p2.hand], ["ultimate-frisbee"])


if __name__ == "__main__":
    unittest.main()
