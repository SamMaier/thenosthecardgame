import random
import unittest

from thenos.cards import make_card
from thenos.characters import CHARACTERS
from tests.helpers import empty_game


class PhotoShootTests(unittest.TestCase):
    def test_printed_values_and_no_pick_on_social_relax(self) -> None:
        card = make_card("photo-shoot")

        self.assertEqual(card.title, "Photo Shoot")
        self.assertEqual(card.definition.cost, 3)
        self.assertEqual(card.definition.base_fun, 0)
        self.assertEqual(
            card.definition.tags,
            frozenset({"Social", "Outdoors"}),
        )

        game = empty_game()
        player = game.players[0]
        player.energy = 7
        photo_shoot = make_card("photo-shoot")
        photo_shoot.is_tomorrow = True
        player.tomorrow_cards.append(photo_shoot)
        player.hand.append(make_card("spa-day"))
        game.suitcase = [make_card("solo") for _ in range(4)]

        game.play_card(0, 0)
        self.assertEqual(sum(player.picked_cards.values()), 0)

    def test_tomorrow_doubles_day_fun_when_ten_or_less_and_ignores_eleven_plus(
        self,
    ) -> None:
        cases = (
            # (prior_fun, played_slugs, unpack_first, expected_final_fun)
            (50, ("wakeboard",), False, 70),  # 10 <= 10 -> 20
            (50, ("wakeboard", "tres-fute"), False, 61),  # 11 > 10 -> 11
            (50, (), False, 50),  # 0 <= 10 -> 0
            (50, ("work-call", "tres-fute"), False, 46),  # -2 <= 10 -> -4
            (50, ("wakeboard",), True, 68),  # 10 - 1 = 9 <= 10 -> 18
        )
        for prior_fun, slugs, unpack_first, expected_final in cases:
            with self.subTest(slugs=slugs, unpack_first=unpack_first):
                game = empty_game()
                player = game.players[0]
                player.fun = prior_fun
                photo_shoot = make_card("photo-shoot")
                photo_shoot.is_tomorrow = True
                player.tomorrow_cards.append(photo_shoot)
                game.start_day()
                player.energy = 15
                if unpack_first:
                    game.suitcase = [make_card("nap") for _ in range(4)]
                    game.trunk = [make_card("nap") for _ in range(4)]
                    game.unpack(0)
                for slug in slugs:
                    player.hand.append(make_card(slug))
                    game.play_card(0, 0)
                game.end_day()

                self.assertEqual(player.fun, expected_final)
                self.assertEqual(player.tomorrow_cards, [])

    def test_feeds_into_end_day_thresholds_and_old_fogey_and_wingspan(self) -> None:
        old_fogey = next(c for c in CHARACTERS if c.title == "Old Fogey")
        game = empty_game()
        game.characters = True
        p0 = game.players[0]
        p1 = game.players[1]
        p0.character = old_fogey
        p0.fun = 10
        photo_shoot = make_card("photo-shoot")
        photo_shoot.is_tomorrow = True
        p0.tomorrow_cards.append(photo_shoot)
        game.start_day()  # Old Fogey +2 day_fun -> 12
        p0.energy = 15
        p1.energy = 15

        # Old Fogey (+2) + Wingspan (1 immediate + 1 EOD = +2) + Solo (3) + Rouladen (0)
        # + DatesFirstNos (0) + NosShirt (0) = 7 <= 10 -> Photo Shoot doubles to 14!
        # Since 14 > 7, Nos Shirt returns to hand; >= 2, Date's survives;
        # >= 6, Rouladen survives; >= p1's 10, Solo rescores 3 -> 10 + 14 + 3 = 27!
        p0.hand.extend(
            [
                make_card("wingspan"),
                make_card("solo"),
                make_card("rouladen"),
                make_card("dates-first-nos"),
                make_card("nos-shirt"),
            ]
        )
        for _ in range(5):
            game.play_card(0, 0)
        p1.hand.append(make_card("wakeboard"))
        game.play_card(1, 0)  # 10 today

        game.end_day()

        self.assertEqual(p0.fun, 27)
        self.assertEqual([c.definition.slug for c in p0.hand], ["nos-shirt"])
        self.assertEqual(
            sorted(c.definition.slug for c in p0.tomorrow_cards),
            ["dates-first-nos", "rouladen"],
        )

    def test_two_active_photo_shoots_apply_sequentially(self) -> None:
        for day_slugs, expected_fun in (
            (("beaver-burgers",), 20),  # 5 -> 10 -> 20
            (("waterski",), 12),      # 6 -> 12 -> 12
        ):
            with self.subTest(day_slugs=day_slugs):
                game = empty_game()
                p0 = game.players[0]
                ps1 = make_card("photo-shoot")
                ps2 = make_card("photo-shoot")
                ps1.is_tomorrow = True
                ps2.is_tomorrow = True
                p0.tomorrow_cards.extend([ps1, ps2])
                game.start_day()
                p0.energy = 10
                for slug in day_slugs:
                    p0.hand.append(make_card(slug))
                    game.play_card(0, 0)
                game.end_day()
                self.assertEqual(p0.fun, expected_fun)

    def test_fast_sim_and_osmium_iridium_prefer_ten_over_eleven_with_photo_shoot(
        self,
    ) -> None:
        from thenos.ais import IridiumAI, OsmiumAI
        from thenos.ais.carbon import _carbon_copy_game
        from thenos.ais.hydrogen import _hydrogen_copy_game

        for ai_cls in (OsmiumAI, IridiumAI):
            with self.subTest(ai=ai_cls.__name__):
                game = empty_game()
                game.day = 6
                game._is_setup = True
                game.suitcase = [make_card("nap") for _ in range(4)]
                game.trunk = [make_card("nap") for _ in range(12)]
                p0 = game.players[0]
                ps = make_card("photo-shoot")
                ps.is_tomorrow = True
                p0.tomorrow_cards = [ps]
                p0.energy = 10
                p0.played_today = [make_card("wakeboard")]  # 10 Fun today
                p0.hand = [make_card("tres-fute")]         # +1 -> 11 (loses double!)
                for opp in game.players[1:]:
                    opp.asleep = True

                ai = ai_cls(random.Random(77))
                playable = tuple(game.playable_hand_indices(0))
                self.assertTrue(ai.choose_to_go_to_bed(game, 0, playable))

                # Fast-sim copies must evaluate end_day with Photo Shoot doubling.
                hsim = _hydrogen_copy_game(game)
                hsim.end_day()
                csim = _carbon_copy_game(game)
                csim.end_day()
                self.assertEqual(hsim.players[0].fun, 20)
                self.assertEqual(csim.players[0].fun, 20)


if __name__ == "__main__":
    unittest.main()
