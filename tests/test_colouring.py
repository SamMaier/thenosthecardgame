import unittest

from thenos.cards import make_card
from thenos.cards.base import CardBehavior, CardDefinition, CardInstance
from tests.helpers import empty_game


class ColouringTests(unittest.TestCase):
    def test_printed_values_and_tags(self) -> None:
        card = make_card("colouring")

        self.assertEqual(card.title, "Colouring")
        self.assertEqual(card.definition.cost, 1)
        self.assertEqual(card.definition.base_fun, -1)
        self.assertEqual(card.definition.tags, frozenset({"Relax"}))

    def test_scores_minus_one_plus_unique_tags_played_today_and_grants_no_tags(
        self,
    ) -> None:
        game = empty_game()
        player = game.players[0]
        player.energy = 10
        tomorrow = make_card("ponyback")
        tomorrow.is_tomorrow = True
        player.tomorrow_cards.append(tomorrow)

        colouring = make_card("colouring")
        waterski = make_card("waterski")
        after_food = make_card("fajitas")
        player.hand.extend([colouring, waterski, after_food])

        game.play_card(0, 0)
        # Alone: only Relax -> -1 + 1 = 0 Fun
        self.assertEqual(game.card_fun(0, colouring), 0)
        self.assertEqual(player.energy, 9)

        # Waterski (Exercise, Outdoors) + Fajitas (Food) -> 4 unique tags -> -1 + 4 = 3 Fun.
        # Tomorrow card (Item) must not count; later cards must not gain Relax.
        game.play_card(0, 0)
        game.play_card(0, 0)
        self.assertEqual(waterski.tags, frozenset({"Exercise", "Outdoors"}))
        self.assertEqual(after_food.tags, frozenset({"Food"}))
        self.assertEqual(game.card_fun(0, colouring), 3)

    def test_includes_extra_tags_and_fast_sim_scoring_parity(self) -> None:
        from thenos.ais.carbon import _carbon_copy_game
        from thenos.ais.hydrogen import _hydrogen_copy_game

        class _GrantFoodBehavior(CardBehavior):
            def granted_after_tags(self, player, source):
                return frozenset({"Food"})

        granter = CardInstance(
            9901,
            CardDefinition(
                slug="grant-food",
                title="Grant Food",
                tags=frozenset({"Social"}),
                cost=0,
                base_fun=0,
                behavior=_GrantFoodBehavior(),
            ),
        )
        game = empty_game()
        player = game.players[0]
        player.energy = 10
        colouring = make_card("colouring")
        waterski = make_card("waterski")
        player.hand.extend([granter, colouring, waterski])

        game.play_card(0, 0)
        game.play_card(0, 0)
        game.play_card(0, 0)

        # Social + Relax + Food (granted) + Exercise + Outdoors = 5 unique tags -> -1 + 5 = 4.
        self.assertEqual(game.card_fun(0, colouring), 4)
        exact_total = sum(game.card_fun(0, c) for c in player.played_today)
        self.assertEqual(exact_total, 10)

        hsim = _hydrogen_copy_game(game)
        self.assertEqual(hsim.score_played_today_fast(0)[0], exact_total)

        csim = _carbon_copy_game(game)
        csim.end_day()
        self.assertEqual(csim.players[0].fun, exact_total)


if __name__ == "__main__":
    unittest.main()
