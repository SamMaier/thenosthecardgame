import unittest

from thenos.cards import make_card
from tests.helpers import empty_game


class SingSongTests(unittest.TestCase):
    def test_printed_values_and_tags(self) -> None:
        card = make_card("sing-song")

        self.assertEqual(card.title, "Sing Song")
        self.assertEqual(card.definition.cost, 4)
        self.assertEqual(card.definition.base_fun, 5)
        self.assertEqual(card.definition.tags, frozenset({"Social"}))

    def test_costs_four_and_scores_five_even_when_opponents_play_social(self) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 7
        player.hand.append(make_card("sing-song"))
        game.players[1].played_today.append(make_card("johnny-appleseed"))
        game.players[2].played_today.append(make_card("photo-shoot"))

        self.assertEqual(game.energy_cost(0, player.hand[0]), 4)
        sing_song = game.play_card(0, 0)
        self.assertEqual(player.energy, 3)
        self.assertEqual(game.card_fun(0, sing_song), 5)


if __name__ == "__main__":
    unittest.main()
