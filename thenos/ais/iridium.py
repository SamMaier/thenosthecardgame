"""IridiumAI: Next-generation search, drafting, and value-function AI for The Nos."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
from typing import TYPE_CHECKING
import weakref

import thenos.ais.argonbrain as _argon_mod
from thenos.ais.argonbrain import (
    DAY_COUNT,
    _unseen_tag_counts_and_total,
)
from thenos.ais.carbon import _wanted_tags_for_player_public
import thenos.ais.hydrogen as _hydrogen_mod
from thenos.ais.hydrogen import (
    _MASK_BOARD_GAME,
    _NEUTRAL_DRAFT_DEFNS,
    _PF_HAS_BLIND_QP,
    _PF_HAS_EUCHRE_AWARDS,
    _PF_HAS_FUN_MOD,
    _PF_HAS_GENERIC_CARD_PLAY,
    _PF_HAS_GENERIC_TOM_PLAY,
    _PF_HAS_LOOP2,
    _PF_HAS_NONADD_FUN_MOD,
    _PF_HAS_PHOTO_SHOOT,
    _PF_HAS_SIG_MARKER,
    _PF_HAS_TOM_FUN_MOD,
    _TAG_BIT,
    _beryllium_build_profile,
    _card_allows_extra_plays,
    _get_card_meta,
    _hydrogen_hand_keep_value,
    _wanted_tags_for_player_fast,
)
from thenos.ais.osmium import (
    OsmiumAI,
    _BCM_PEEK_TITLES,
    _CUTLERY_BOMB_EXTRA_TITLES,
    _HAND_TO_TRUNK_TITLES,
    _HYDROGEN_COPY_FOOD_TITLES,
    _HYDROGEN_EVAL_AI_SINGLETON,
    _HYDROGEN_META_BY_SLUG,
    _OSMIUM_LARGE_RESERVE_CACHE_MAX,
    _OSMIUM_MSET_BIT_BY_SLUG,
    _OSMIUM_RANK_BY_SLUG,
    _OSMIUM_RESERVE_CACHE_MAX,
    _OSMIUM_SPEC_BY_SLUG,
    _PF_ALL_TAGS,
    _PF_HAS_AWAKE_OPP_TERM,
    _PF_HAS_COPIED,
    _PF_HAS_END_DAY,
    _PF_MAY_HAVE_TAG_MARKERS,
    _RELAX_PAYOFF_TITLES,
    _SLUG_RANK_GETTER,
    _STOCHASTIC_PLAY_TITLES,
    _TRUNK_PEEK_TITLES,
    _TRUNK_REORDER_TITLES,
    _build_w_arr_only,
    _build_wanted_and_ctx,
    _carbon_own_suitcase_markers,
    _clone_card,
    _clone_random,
    _effective_card_title,
    _ensure_osmium_caches,
    _eval_q_const_with_arr,
    _fast_reachable_energy,
    _get_shared_sim_stats,
    _get_sim_known_trunk_top,
    _hydrogen_copy_game,
    _hydrogen_copy_game_for_play,
    _hydrogen_quick_card_desirability,
    _opponent_suitcase_markers,
    _osmium_free_play_value,
    _projected_end_hand_size,
    _suitcase_denial_value,
)
from thenos.cards.base import CardDefinition, CardInstance
from thenos.cards.catalog import CARD_REGISTRY

if TYPE_CHECKING:
    from thenos.game import Game

_IRIDIUM_RESERVE_EVAL_CACHE: dict[object, float] = {}
_IRIDIUM_LARGE_RESERVE_CACHE: dict[object, float] = {}
_IRIDIUM_SUBCLASS_REFS: weakref.WeakSet[IridiumAI] = weakref.WeakSet()
_IRIDIUM_LARGE_RESERVE_CACHE_MAX = 262144
_QUACKS_DP0_CACHE: dict[tuple[int, int, float, float], tuple[float, bool]] = {}
_IRIDIUM_SIM_GAME_CLS_CACHED: type | None = None
_IRIDIUM_CACHES_READY = False
_IRIDIUM_ACQUIRER_GAIN_BY_SLUG: dict[str, float] = {}

_IRIDIUM_SLUGS: tuple[str, ...] = ()
_IRIDIUM_SLUG_TO_IDX: dict[str, int] = {}
_IRIDIUM_BASE_COUNT = 104
_IRIDIUM_WEIGHTS_LOADED = False
_IRIDIUM_WEIGHTS: tuple[float, ...] = ()
_IRIDIUM_BASE_WEIGHTS: tuple[float, ...] = ()
_IRIDIUM_SLUG_W0: dict[str, float] = {}
_IRIDIUM_SLUG_WSLOPE: dict[str, float] = {}
_IRIDIUM_SLUG_WD1: dict[str, float] = {}
_EX_TAG_IDX = 1
_REL_TAG_IDX = 6


@dataclass(frozen=True, slots=True)
class _IridiumCardSpec:
    defn: CardDefinition
    slug: str
    slug_rank: int
    cost: int
    bf_int: int
    bf_float: float
    bf_pos: bool
    bf_first_ok: bool
    ade_ex_fun: int
    net_e_pos: float
    is_scaler: bool
    is_multi_scaler: bool
    smb: float
    scaler_tag_idxs: tuple[int, ...]
    tag_idxs: tuple[int, ...]
    packed_a: int
    packed_b: int
    bool_flags: int
    non_wc_bf: float
    item_cost: int
    relax_bf: int
    has_tag_max: bool
    partner_bf: float
    w0: float
    w_slope: float
    w_d1: float
    tom_e: int
    tom_f: int
    tom_all_tags: bool
    tom_kind: int
    multiset_bit: int


_IRIDIUM_SPEC_BY_SLUG: dict[str, _IridiumCardSpec] = {}

# BEGIN_IRIDIUM_WEIGHTS
_IRIDIUM_EMBEDDED_WEIGHTS: tuple[float, ...] = (
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -0.323843, 0.158930, 1.030389,
    -0.245190, 0.639551, 0.000000, 7.082077, 1.723139, 1.329876, -1.563252, -0.296571,
    0.506168, 0.129400, 0.153528, 1.218066, -0.956953, 0.600955, -0.005650, 0.212142,
    1.991451, -0.626869, 1.389071, 0.127361, -0.199415, -0.116120, 6.855374, 0.581667,
    -0.945701, 0.169711, 0.245632, 0.124906, 0.148954, 0.803973, 0.117559, 0.324559,
    -4.724005, 1.220866, -0.131630, 0.656489, 0.150373, 0.066767, 0.090579, 0.459473,
    0.000000, 0.191001, -0.057359, 0.254027, 0.371910, 0.103046, -0.010682, 0.506359,
    0.640020, 0.041854, -0.438702, 0.175543, 0.000000, 0.110710, 0.045177, 0.000000,
    0.000000, -0.118482, 0.092481, 0.353501, 0.610166, -0.255947, -0.254512, 0.400149,
    0.267963, 0.103611, 0.160263, 0.091603, 0.548717, 0.674711, 0.374318, -0.080525,
    -0.078766, 1.278404, -3.228780, -1.941939, -0.018768, 0.069392, -0.943344, -1.111962,
    -0.305965, -0.658086, 0.607104, 0.459614, 0.928438, 0.756331, 0.242970, 0.562396,
    0.036378, 0.048564, 0.351659, 0.209492, 0.943869, 0.100957, 0.017541, -0.137387,
    1.051937, 0.058369, -0.325187, 0.222669, -0.321372, -0.162515, -1.682304, 0.826801,
    1.285996, 1.611642, -0.422103, 0.220250, 0.242648, -0.710277, -0.766617, -1.799631,
    0.847748, -0.112827, -0.335612, 0.043030, 0.096192, 0.384302, 0.634810, -1.332572,
    -0.458965, 0.052381, -0.099786, 1.332716, -0.416929, 0.200366, -1.063979, 0.363536,
    0.187252, -0.929432, 0.928527, -0.748390, 1.372339, 0.564570, -0.526524, 1.360508,
    -0.525046, 0.279231, 2.612691, -0.159903, -0.209534, -1.228254, 0.033443, 0.289653,
    0.307682, 2.409336, -0.716994, -0.422720, 0.324782, -0.071698, 1.119961, -0.376888,
    -0.173034, -0.754779, -0.541528, -0.171928, -0.269207, -0.714189, -0.348830, -1.019805,
    -0.487662, -0.069722, 1.063038, -0.594497, 0.417150, -0.595023, -1.197882, -0.190657,
    0.508703, -0.411347, -0.096428, -1.171882, -0.377341, 0.187548, 0.029546, 0.069179,
    -0.054600, 0.812705, -0.412548, -0.265234, -0.614535, -0.431353, 0.174473, -0.753576,
    -0.238913, -0.000722, -0.407622, -0.081711, 0.337867, 0.723511, -0.785001, -0.129889,
    0.609974, -0.726856, 0.548475, -1.264890, 3.829360, 0.591638, 0.464122, 0.094535,
    -0.208789, -0.191987, 1.612802, 0.756860, -0.064988, -0.645657, 0.315856, -0.832621,
    -0.207296, 0.507739, -0.664450, 0.943870, 0.177018, -0.025101, 1.303276, -0.083042,
    1.399561, -0.260417, -1.478720, 1.039037, 0.055323, 0.278584, -1.075033, 0.091134,
    -0.672114, 0.612617, -0.405214, -0.098391, -1.156202, 0.669356, 0.302801, 1.824799,
    -0.515474, -0.172898, 0.037565, -0.471919, 0.269598, -0.481913, -0.698196, 0.726515,
    -0.960735, 0.704593, -0.426340, 1.204719, -0.299854, -2.384066, -0.522121, -0.670481,
    -0.313546, -1.805279, -0.531265, 0.046075, 0.286839, 1.030277, -0.076276, -0.407423,
    -0.805655, -0.053756, -3.580824, 1.667759, 0.162885, -2.467228, 1.163259, 0.289700,
    -0.784770, 0.230325, -0.106525, 2.048882, -0.521082, 0.548169, -0.258354, -0.551461,
    0.200417, -0.301056, 0.661261, -0.483027, 1.271905, 0.734231, 0.191482, -0.898558,
    2.074950, -0.228677, -1.198900, 0.460455, 0.684597, 0.555555, -0.659921, 0.405958,
    -0.538364, 0.028879, 0.022794, -0.533654, 0.527027, -0.322962, 1.000242, -0.471910,
    -0.697783, -0.090883, -0.194123, 0.035764, -1.442181, -0.260668, 0.502302, -2.080625,
    0.057183, -0.221431, -1.326957, 0.589462, -0.107267, -2.198890, 0.126434, 0.043987,
    1.681831, 0.041976, 0.259349, 2.074003, -0.826964, 0.095259, -0.452731, 0.782070,
    -0.092759, 2.844257, -0.952168, -0.200738, -0.336039, -1.194798, 0.005651, -0.771159,
    1.437947, -0.465607, 0.743084, -0.780786, 0.405967, -1.072354, 0.722497, 0.043470,
    -0.719159, 0.251975, 0.036316, 0.795734, 0.365682, 0.292426, -1.290615, 1.252963,
    0.678307, -0.287002, -0.696736, -0.573341, 0.184137, 1.626960, -0.300809, 0.518513,
    2.162642, -1.527772, 2.810928, -0.165748, -3.222869, -0.572768, -1.109772, -0.950816,
    4.489137, -1.184041, -3.838334, 1.454783, -0.759399, -2.180648, -0.223685, -0.970195,
    -0.314372, -0.797154, -0.071617, -0.545625, 4.343570, -1.086271, 1.008539, 1.105804,
    -1.256139, -0.194009, 1.658270, -0.202568, 0.335382, -0.413504, -0.313941, 0.027714,
    1.783910, -0.152536, 0.619396, -0.297721, 1.920842, -0.439683, 2.551385, 0.841904,
    0.065045, -1.292351, -0.575075, 0.228313, -0.060316, -0.561007, -0.264919, -0.626098,
    0.020431, -0.149236, -0.560189, -0.367210, -0.210881, 0.080922, 0.580081, -0.789916,
    -2.004182, -0.286986, 1.176647, -0.825410, 0.135633, -0.123700, -0.189834, 0.354301,
    -0.290510, 1.925417, -0.287013, -0.712013, 1.773705, -0.146332, 0.224085, -0.058941,
    -0.640617, -0.251952, -0.647656, 1.107637, -0.310448, -0.489633, 0.458255, -0.081417,
    -0.459488, -0.559330, -0.233867, -2.139651, 1.394049, 0.461238, 2.628551, -1.590086,
    0.573840, 0.056985, 0.357159, -0.088257, -0.551857, -0.289033, 0.256222, -0.922382,
    0.683076, -1.267520, -1.511292, -0.697434, 1.308365, -1.684665, 1.533239, 0.102843,
    -1.898667, -0.359007, -0.825577, -0.107336, -0.144052, 0.070673, -1.153061, 0.563062,
    0.443175, -0.616611, 1.601303, 0.318115, -0.899394, 0.089877, -0.650612, 0.290468,
    -0.014198, -0.627504, -0.119068, -0.232653, -0.048732, -1.294949, 0.850927, 0.265033,
    -1.380070, -0.294187, -0.793796, 0.203148, -1.450983, -0.656463, 0.569398, -1.217178,
    -0.000866, -1.156778, -0.665088, -0.121691, -0.704752, 0.484591, -0.766071, 1.357568,
    -0.012266, -0.000552, 1.231073, 0.438630, -0.061420, 0.347305, 0.633792, -0.238868,
    -0.728214, 0.035190, 0.154743, 0.010916, -0.068925, 0.202074, -1.320972, -0.841351,
    0.112591, -1.413132, 0.915714, 0.168932, -0.326358, -0.583462, -0.417520, 0.145570,
    -0.943581, 0.268244, -0.326097, 0.360655, 0.231794, 0.421921, -0.053512, 0.108637,
    -1.341358, 1.026392, 0.131645, -0.979491, -0.317877, -0.164523, -0.788564, -0.574173,
    -0.028514, 1.401890, 1.025957, 1.203025, 0.949764, -0.969486, 0.176509, -0.909928,
    -0.225001, 0.255833, -0.167844, -0.025543, 0.267441, -0.634363, 0.684594, 0.143321,
    2.378389, 0.606862, -0.251756, -1.488036, -0.762529, -0.754357, -0.030661, -0.785141,
    -0.151166, 0.004955, -0.628305, -0.262693, 2.564435, -0.449327, -0.032181, -0.305734,
    0.959274, -2.060367, 3.077804, -0.235123, 0.693260, 2.075201, 0.097394, -0.129659,
    2.488049, -0.536285, -1.082728,
)
# END_IRIDIUM_WEIGHTS

_IRIDIUM_SUITCASE_OR_TRUNK_TITLES: frozenset[str] = frozenset(
    {
        "Assorted Cutlery",
        "Booby Prize",
        "Bougie Coffee Machine",
        "Chuck a Frisbee",
        "Dominion",
        "Euchre Awards Ceremony",
        "Euchre Tournament",
        "Fancy Floatie",
        "Fishing Boat",
        "Grocery Store Run",
        "Last Year's Shirt",
        "Long Distance Visitors",
        "Make Plans",
        "Nos Book",
        "Play With the Kids",
        "Poker",
        "Puerto Rico",
        "Quacks",
        "Scout Other Cottages",
        "Scrabble",
        "Ski Boat",
        "Throw a Baseball",
        "Treat Store Run",
    }
)
_IRIDIUM_WORLD_TOUCH_TITLES: frozenset[str] = frozenset(
    {
        "Address the Food",
        "Assorted Cutlery",
        "Booby Prize",
        "Bougie Coffee Machine",
        "Cities and Knights",
        "Dominion",
        "Euchre Awards Ceremony",
        "Euchre Tournament",
        "Fancy Floatie",
        "Fishing Boat",
        "Grocery Store Run",
        "Last Year's Shirt",
        "Leftovers",
        "Long Distance Visitors",
        "Make Plans",
        "Medical Advice",
        "Photo Shoot",
        "Poker",
        "Puerto Rico",
        "Quacks",
        "Read the Radar",
        "Scout Other Cottages",
        "Scrabble",
        "Ski Boat",
        "Tell a Story",
        "Throw a Baseball",
        "Treat Store Run",
        "Wedding Anniversary",
    }
)

_IRIDIUM_INFO_EARLY_TITLES: frozenset[str] = frozenset(
    {
        "Assorted Cutlery",
        "Booby Prize",
        "Bougie Coffee Machine",
        "Dominion",
        "Euchre Tournament",
        "Fishing Boat",
        "Grocery Store Run",
        "Last Year's Shirt",
        "Long Distance Visitors",
        "Make Plans",
        "Nos Book",
        "Play With the Kids",
        "Poker",
        "Quacks",
        "Read the Radar",
        "Scrabble",
        "Ski Boat",
        "Throw a Baseball",
    }
)

_IRIDIUM_LATE_REACTIVE_TITLES: frozenset[str] = frozenset(
    {
        "7 Wonders",
        "Epic Prank",
        "Fit to Print",
        "Puerto Rico",
        "Solo",
    }
)


def _rebuild_iridium_specs() -> None:
    """Populate `_IRIDIUM_SPEC_BY_SLUG` with current learned `(w0, w_slope, w_d1)` priors."""
    rank_by_slug = _OSMIUM_RANK_BY_SLUG
    mset_by_slug = _OSMIUM_MSET_BIT_BY_SLUG
    w0_map = _IRIDIUM_SLUG_W0
    wslope_map = _IRIDIUM_SLUG_WSLOPE
    wd1_map = _IRIDIUM_SLUG_WD1
    acquirers = _IRIDIUM_ACQUIRER_GAIN_BY_SLUG
    specs: dict[str, _IridiumCardSpec] = {}
    for slug, meta in _HYDROGEN_META_BY_SLUG.items():
        if not meta.tags_canonical or not meta.target_canonical:
            continue
        rank_i = rank_by_slug.get(slug)
        mbit = mset_by_slug.get(slug)
        if rank_i is None or mbit is None or meta.defn is None:
            continue
        defn = meta.defn
        title = meta.title
        tags = defn.tags
        cost = defn.cost if defn.cost > 0 else 0
        bf_int = defn.base_fun + meta.immediate_fun_gain
        bf_float = float(bf_int)
        if meta.immediate_energy_gain > cost and title != "Sleep In":
            net_e = float(meta.immediate_energy_gain - cost)
        elif title == "Butter Tarts":
            net_e = 1.5
        elif title in {"Potato Pancakes", "Istanbul"}:
            net_e = 2.0
        elif title == "Shady Spot":
            net_e = 2.5
        else:
            net_e = 0.0
        is_scaler = (
            meta.is_multi_scaler or meta.is_global_after_scaler
        ) and meta.signed_match_benefit > 0.0
        scaler_t_idxs = tuple(
            _TAG_BIT[tg] for tg in meta.sorted_target_tags if tg in _TAG_BIT
        )
        t_idxs = tuple(_TAG_BIT[tg] for tg in tags if tg in _TAG_BIT)
        pa = 0
        for ti in t_idxs:
            pa |= 1 << (6 * ti)
        pb = 0
        if cost == 0:
            pb |= 1 << 0
        if cost <= 1:
            pb |= 1 << 5
        elif cost <= 4:
            pb |= 1 << 10
        else:
            pb |= 1 << 15
            if cost >= 8:
                pb |= 1 << 20
        if meta.is_acquirer or slug in acquirers:
            pb |= 1 << 25
        if title in _HYDROGEN_COPY_FOOD_TITLES:
            pb |= 1 << 30
        if "Food" in tags and cost >= 2 and title != "Leftovers":
            pb |= 1 << 35
        if title in _TRUNK_REORDER_TITLES:
            pb |= 1 << 40
        if title == "Wakesurf" or title == "Drop a Ski":
            pb |= 1 << 45
        if title == "Wrestle the Kids":
            pb |= 1 << 50
        if title == "Epic Duels":
            pb |= 1 << 55
        if title in _RELAX_PAYOFF_TITLES:
            pb |= 1 << 60
        if "Relax" not in tags and title != "Colouring":
            pb |= 1 << 65
        if "Exercise" in tags and title != "Schwank":
            pb |= 1 << 70
        if (
            bf_int <= 1
            and not meta.is_multi_scaler
            and not meta.goes_to_tomorrow
            and title not in {"Bohnanza", "Work Call"}
        ):
            pb |= 1 << 75

        bf_flags = 0
        if title == "Colouring":
            bf_flags |= 1 << 0
        elif title == "Paddleboat":
            bf_flags |= 1 << 1
        elif title == "Leftovers":
            bf_flags |= 1 << 2
        elif title == "Assorted Cutlery":
            bf_flags |= 1 << 3
        elif title == "Adventure Race":
            bf_flags |= 1 << 4
        elif title == "Civilization the Boardgame":
            bf_flags |= 1 << 5
        elif title == "After Dinner Entertainment":
            bf_flags |= 1 << 6
        elif title == "Bougie Coffee Machine":
            bf_flags |= 1 << 10
        elif title == "Quacks":
            bf_flags |= 1 << 11
        elif title == "Poker":
            bf_flags |= 1 << 12
        elif title == "Work Call":
            bf_flags |= 1 << 14
        elif title == "Fancy Craft":
            bf_flags |= 1 << 15
        elif title == "Canoe":
            bf_flags |= 1 << 16
        elif title == "Water Trampoline":
            bf_flags |= 1 << 17
        elif title == "Schwank":
            bf_flags |= 1 << 18
        elif title == "Couch Tube":
            bf_flags |= 1 << 19
        elif title == "Bohnanza":
            bf_flags |= 1 << 20
        elif title == "Classic Book":
            bf_flags |= 1 << 21
        if title in _HAND_TO_TRUNK_TITLES:
            bf_flags |= 1 << 7
        if title in _TRUNK_PEEK_TITLES:
            bf_flags |= 1 << 8
        if (cost >= 7 and bf_int >= 8) or title in _CUTLERY_BOMB_EXTRA_TITLES:
            bf_flags |= 1 << 9
        if title in _BCM_PEEK_TITLES:
            bf_flags |= 1 << 13

        if title == "Photo Shoot":
            t_kind = 1
        elif title == "Date's First Nos":
            t_kind = 2
        elif title == "Wildlife Spotting":
            t_kind = 3
        elif title == "Epic Prank":
            t_kind = 4
        else:
            t_kind = 0

        ade_ex_f = (
            bf_int
            if ("Exercise" in tags and not meta.must_play_first and bf_int >= 4)
            else 0
        )
        non_wc_bf = bf_float if (title != "Work Call" and cost <= 5) else 0.0
        item_cost = (
            cost
            if ("Item" in tags and title not in {"Fancy Craft", "Canoe"} and cost <= 6)
            else 0
        )
        relax_bf = bf_int if ("Relax" in tags and title != "Water Trampoline") else 0
        partner_bf = bf_float if (title != "Couch Tube" and cost <= 5) else 0.0

        specs[slug] = _IridiumCardSpec(
            defn=defn,
            slug=slug,
            slug_rank=rank_i,
            cost=cost,
            bf_int=bf_int,
            bf_float=bf_float,
            bf_pos=bf_int > 0,
            bf_first_ok=(bf_int > 0 and not meta.must_play_late),
            ade_ex_fun=ade_ex_f,
            net_e_pos=net_e,
            is_scaler=is_scaler,
            is_multi_scaler=meta.is_multi_scaler,
            smb=meta.signed_match_benefit,
            scaler_tag_idxs=scaler_t_idxs,
            tag_idxs=t_idxs,
            packed_a=pa,
            packed_b=pb,
            bool_flags=bf_flags,
            non_wc_bf=non_wc_bf,
            item_cost=item_cost,
            relax_bf=relax_bf,
            has_tag_max=bool(ade_ex_f or item_cost or relax_bf),
            partner_bf=partner_bf,
            w0=w0_map.get(slug, 0.0),
            w_slope=wslope_map.get(slug, 0.0),
            w_d1=wd1_map.get(slug, 0.0),
            tom_e=meta.tomorrow_start_energy,
            tom_f=meta.tomorrow_start_fun,
            tom_all_tags=meta.tomorrow_all_tags,
            tom_kind=t_kind,
            multiset_bit=mbit,
        )
    _IRIDIUM_SPEC_BY_SLUG.clear()
    _IRIDIUM_SPEC_BY_SLUG.update(specs)


def set_iridium_weights(weights: Sequence[float] | None) -> None:
    """Install (or clear) V_theta weights, rebuild card specs, and flush caches."""
    global _IRIDIUM_WEIGHTS_LOADED, _IRIDIUM_WEIGHTS, _IRIDIUM_BASE_WEIGHTS
    _ensure_iridium_caches()
    _IRIDIUM_SLUG_W0.clear()
    _IRIDIUM_SLUG_WSLOPE.clear()
    _IRIDIUM_SLUG_WD1.clear()
    if not weights:
        _IRIDIUM_WEIGHTS = ()
        _IRIDIUM_BASE_WEIGHTS = ()
        _IRIDIUM_WEIGHTS_LOADED = False
    else:
        exp_dim = _IRIDIUM_BASE_COUNT + 3 * len(_IRIDIUM_SLUGS)
        if len(weights) != exp_dim:
            raise ValueError(
                f"Expected {exp_dim} Iridium weights, got {len(weights)}"
            )
        w_tup = tuple(float(x) for x in weights)
        _IRIDIUM_WEIGHTS = w_tup
        _IRIDIUM_BASE_WEIGHTS = w_tup[:_IRIDIUM_BASE_COUNT]
        base_off = _IRIDIUM_BASE_COUNT
        for si, slug in enumerate(_IRIDIUM_SLUGS):
            off = base_off + 3 * si
            _IRIDIUM_SLUG_W0[slug] = w_tup[off]
            _IRIDIUM_SLUG_WSLOPE[slug] = w_tup[off + 1]
            _IRIDIUM_SLUG_WD1[slug] = w_tup[off + 2]
        _IRIDIUM_WEIGHTS_LOADED = True
    _IRIDIUM_RESERVE_EVAL_CACHE.clear()
    _IRIDIUM_LARGE_RESERVE_CACHE.clear()
    for sub_inst in list(_IRIDIUM_SUBCLASS_REFS):
        sub_inst._reserve_eval_cache.clear()
        sub_inst._large_reserve_eval_cache.clear()
    _rebuild_iridium_specs()
    if "IridiumAI" in globals():
        IridiumAI._inline_res_expected = (
            (IridiumAI, _IRIDIUM_RESERVE_EVAL_CACHE, _IRIDIUM_LARGE_RESERVE_CACHE)
            if _IRIDIUM_WEIGHTS_LOADED
            else None
        )


_IRIDIUM_TAG_PACKED_BY_SLUG: dict[str, int] = {}
_IRIDIUM_CATALOG_TAG_PACKED = 0
_IRIDIUM_CATALOG_TOTAL = 0
_IRIDIUM_OUTDOORS_SHIFT = 0
_IRIDIUM_CATALOG_OUTDOORS = 0
_IRIDIUM_CATALOG_MAX_P = 0.0
_IRIDIUM_CATALOG_CANON_OK = False


def _ensure_iridium_caches() -> None:
    """Warm Osmium caches and populate Iridium-specific card lookup tables."""
    global _IRIDIUM_CACHES_READY
    global _IRIDIUM_SLUGS, _IRIDIUM_SLUG_TO_IDX, _IRIDIUM_SIM_GAME_CLS_CACHED
    global _IRIDIUM_WEIGHTS_LOADED, _IRIDIUM_WEIGHTS, _IRIDIUM_BASE_WEIGHTS
    global _EX_TAG_IDX, _REL_TAG_IDX
    global _IRIDIUM_CATALOG_TAG_PACKED, _IRIDIUM_CATALOG_TOTAL
    global _IRIDIUM_OUTDOORS_SHIFT, _IRIDIUM_CATALOG_OUTDOORS
    global _IRIDIUM_CATALOG_MAX_P, _IRIDIUM_CATALOG_CANON_OK
    _ensure_osmium_caches()
    if _IRIDIUM_CACHES_READY:
        return
    import thenos.ais.osmium as _osmium_mod

    _IRIDIUM_SIM_GAME_CLS_CACHED = _osmium_mod._OSMIUM_SIM_GAME_CLS_CACHED
    _EX_TAG_IDX = _TAG_BIT["Exercise"]
    _REL_TAG_IDX = _TAG_BIT["Relax"]
    _argon_mod._ensure_catalog_stats()
    cat_counts = _argon_mod._CATALOG_TAG_COUNTS
    cat_total = _argon_mod._CATALOG_TOTAL_CARDS
    _IRIDIUM_CATALOG_TOTAL = cat_total
    _IRIDIUM_OUTDOORS_SHIFT = _TAG_BIT["Outdoors"] << 3
    _IRIDIUM_CATALOG_OUTDOORS = cat_counts.get("Outdoors", 0)
    _IRIDIUM_CATALOG_MAX_P = max(cat_counts.values(), default=0) / max(1, cat_total)
    canon_ok = (
        _hydrogen_mod._ALL_CANONICAL_META_TAGS_OK
        and set(cat_counts) == set(_TAG_BIT)
        and max(cat_counts.values(), default=0) < 256
        and cat_total < 256
    )
    if canon_ok:
        cat_packed = 0
        for tag_name, b_idx in _TAG_BIT.items():
            cat_packed |= cat_counts[tag_name] << (b_idx << 3)
        _IRIDIUM_CATALOG_TAG_PACKED = cat_packed
        _IRIDIUM_TAG_PACKED_BY_SLUG.clear()
        for s_m, m_m in _HYDROGEN_META_BY_SLUG.items():
            _IRIDIUM_TAG_PACKED_BY_SLUG[s_m] = m_m.tag_packed_cnt
    _IRIDIUM_CATALOG_CANON_OK = canon_ok
    slugs = sorted({defn.slug for defn in CARD_REGISTRY.values()})
    _IRIDIUM_SLUGS = tuple(slugs)
    _IRIDIUM_SLUG_TO_IDX = {s: i for i, s in enumerate(slugs)}
    if _IRIDIUM_EMBEDDED_WEIGHTS and not _IRIDIUM_WEIGHTS_LOADED:
        exp_dim = _IRIDIUM_BASE_COUNT + 3 * len(slugs)
        if len(_IRIDIUM_EMBEDDED_WEIGHTS) == exp_dim:
            _IRIDIUM_WEIGHTS = _IRIDIUM_EMBEDDED_WEIGHTS
            _IRIDIUM_BASE_WEIGHTS = _IRIDIUM_EMBEDDED_WEIGHTS[:_IRIDIUM_BASE_COUNT]
            _IRIDIUM_SLUG_W0.clear()
            _IRIDIUM_SLUG_WSLOPE.clear()
            _IRIDIUM_SLUG_WD1.clear()
            for si, slug in enumerate(slugs):
                off = _IRIDIUM_BASE_COUNT + 3 * si
                _IRIDIUM_SLUG_W0[slug] = _IRIDIUM_EMBEDDED_WEIGHTS[off]
                _IRIDIUM_SLUG_WSLOPE[slug] = _IRIDIUM_EMBEDDED_WEIGHTS[off + 1]
                _IRIDIUM_SLUG_WD1[slug] = _IRIDIUM_EMBEDDED_WEIGHTS[off + 2]
            _IRIDIUM_WEIGHTS_LOADED = True
    acquirer_gains: dict[str, float] = {
        "dominion": 1.0,
        "throw-a-baseball": 1.0,
        "make-plans": 2.0,
        "long-distance-visitors": 2.0,
        "booby-prize": 1.0,
        "last-years-shirt": 2.0,
        "euchre-tournament": 4.0,
        "fishing-boat": 1.0,
        "ski-boat": 1.0,
        "grocery-store-run": 1.5,
        "fancy-floatie": 1.0,
        "treat-store-run": 1.0,
        "scrabble": 1.5,
        "play-with-the-kids": 1.0,
        "euchre-awards-ceremony": 1.5,
    }
    _IRIDIUM_ACQUIRER_GAIN_BY_SLUG.clear()
    _IRIDIUM_ACQUIRER_GAIN_BY_SLUG.update(acquirer_gains)
    _rebuild_iridium_specs()
    _IRIDIUM_CACHES_READY = True
    if "IridiumAI" in globals():
        IridiumAI._inline_res_expected = (
            (IridiumAI, _IRIDIUM_RESERVE_EVAL_CACHE, _IRIDIUM_LARGE_RESERVE_CACHE)
            if _IRIDIUM_WEIGHTS_LOADED
            else None
        )


def _iridium_feature_dim() -> int:
    _ensure_iridium_caches()
    return _IRIDIUM_BASE_COUNT + 3 * len(_IRIDIUM_SLUGS)


def _iridium_feature_groups() -> list[int]:
    """Return regularization group IDs (3=unpenalized day/starter, 0=base, 1=combo/hinge/w0, 2=slope/d1)."""
    _ensure_iridium_caches()
    groups = [3] * 7 + [0] * (77 - 7) + [1] * (_IRIDIUM_BASE_COUNT - 77)
    for gi in (20, 21, 22, 23, 25, 26, 33):
        groups[gi] = 1
    for _ in _IRIDIUM_SLUGS:
        groups.extend((1, 2, 2))
    return groups


def _iridium_card_day_prior(slug: str, days_left: int) -> float | None:
    """Return learned day-conditioned card reserve prior (or Osmium fallback)."""
    if _IRIDIUM_WEIGHTS_LOADED:
        w0 = _IRIDIUM_SLUG_W0.get(slug)
        if w0 is not None:
            if days_left <= 0:
                return w0
            slope = (float(days_left) - 1.0) / 4.0
            d1 = 1.0 if days_left == 1 else 0.0
            return w0 + slope * _IRIDIUM_SLUG_WSLOPE[slug] + d1 * _IRIDIUM_SLUG_WD1[slug]
    spec = _OSMIUM_SPEC_BY_SLUG.get(slug)
    if spec is not None:
        return (spec.w_slug + spec.w_slug_d1) if days_left <= 1 else spec.w_slug
    return None


def _extract_iridium_features(
    sim: Game,
    player_index: int,
    next_tomorrow_cards: Sequence[CardInstance],
    days_left: int,
    *,
    started_tomorrow: float = 0.0,
    pick1_edge: float = 0.0,
    include_training_covariates: bool = False,
) -> tuple[list[tuple[int, float]], float]:
    """Extract orthogonal sparse V_theta features and Bayesian rare-combo/zero-tag priors."""
    _ensure_iridium_caches()
    feats: list[tuple[int, float]] = []
    static_adj = 0.0
    player = sim.players[player_index]
    hand = player.hand
    char = player.character
    zero_tag = char.zero_fun_tag if char is not None else ""

    if include_training_covariates:
        if 1 <= days_left <= 5:
            feats.append((days_left - 1, 1.0))
        if started_tomorrow != 0.0:
            feats.append((5, started_tomorrow))
            if pick1_edge != 0.0:
                feats.append((6, started_tomorrow * pick1_edge))

    tom_e = 0
    tom_f = 0
    tom_all_tags = 0.0
    tom_photo = 0.0
    tom_dates = 0.0
    tom_wild = 0.0
    tom_epic_prank = 0.0
    tom_pos_smb = 0.0
    tom_neg_smb = 0.0
    tom_tag_bonuses: dict[str, float] = {}

    for tc in next_tomorrow_cards:
        t_meta = _get_card_meta(tc)
        t_title = _effective_card_title(tc)
        tom_e += t_meta.tomorrow_start_energy
        tom_f += t_meta.tomorrow_start_fun
        if t_meta.tomorrow_all_tags:
            tom_all_tags = 1.0
        if t_title == "Photo Shoot":
            tom_photo += 1.0
        elif t_title == "Date's First Nos":
            tom_dates += 1.0
        elif t_title == "Wildlife Spotting":
            tom_wild += 1.0
        elif t_title == "Epic Prank":
            tom_epic_prank += 1.0
        smb = t_meta.signed_match_benefit
        if smb > 0.0:
            tom_pos_smb += smb
            for tg in t_meta.sorted_target_tags:
                tom_tag_bonuses[tg] = tom_tag_bonuses.get(tg, 0.0) + smb
        elif smb < 0.0:
            tom_neg_smb += smb
            for tg in t_meta.sorted_target_tags:
                tom_tag_bonuses[tg] = tom_tag_bonuses.get(tg, 0.0) + smb
        chosen_t = tc.markers.get("chosen_tag") if tc.markers else None
        if isinstance(chosen_t, str):
            tom_pos_smb += 1.2
            tom_tag_bonuses[chosen_t] = tom_tag_bonuses.get(chosen_t, 0.0) + 1.2

    all_cards_zeroed = bool(tom_all_tags and zero_tag)
    tom_has_relax_bonus = (
        tom_tag_bonuses.get("Relax", 0.0) > 0.0 and not all_cards_zeroed
    )
    if tom_e:
        feats.append((7, float(tom_e)))
        if tom_e > 2:
            feats.append((8, float(tom_e - 2)))
    if tom_f:
        feats.append((9, float(tom_f)))
    if tom_all_tags:
        feats.append((10, tom_all_tags))
        if all_cards_zeroed:
            static_adj -= 18.0
    if tom_photo:
        feats.append((11, tom_photo))
    if tom_dates:
        feats.append((12, tom_dates))
    if tom_wild:
        feats.append((13, tom_wild))
    if tom_epic_prank:
        feats.append((14, tom_epic_prank))
    if tom_pos_smb and not all_cards_zeroed:
        feats.append((16, tom_pos_smb))
    if tom_neg_smb:
        feats.append((17, tom_neg_smb))

    eff_h_len = 0
    base_funs: list[float] = []
    total_cost = 0
    zero_cost_cnt = 0
    cheap_cnt = 0
    mid_cnt = 0
    heavy_cnt = 0
    unplay_heavy_cnt = 0
    net_e_pos = 0.0
    scaler_power = 0.0
    scaler_cnt = 0

    has_colouring = False
    has_ade = False
    has_paddleboat = False
    acquirer_cnt = 0
    has_leftovers = False
    copy_food_cnt = 0
    high_food_cnt = 0
    has_cutlery = False
    trunk_setter_cnt = 0
    has_hand_to_trunk = False
    has_trunk_peek = False
    has_cutlery_bomb = False
    has_bcm = False
    has_quacks = False
    has_poker = False
    has_bcm_peek = False
    has_adv_race = False
    has_civ = False
    empty_hand_cnt = 0
    wrestle_pwtk_cnt = 0
    epic_duels_cnt = 0
    relax_payoff_cnt = 0
    non_relax_cnt = 0
    has_work_call = False
    max_non_wc_bf = 0.0
    has_fancy_craft = False
    has_canoe = False
    max_item_cost = 0
    has_water_trampoline = False
    max_relax_bf = 0
    has_schwank = False
    ex_non_schwank_cnt = 0
    has_couch_tube = False
    best_partner_bf = 0.0
    has_bohnanza = False
    fodder_cnt = 0
    has_classic_book = False

    max_first_cost = 7 + (tom_e if tom_e > 0 else 0)
    best_first_fun = 0.0
    max_ade_ex_fun = 0

    tag_cnts = [0] * 8
    hand_scaler_by_tag = [0.0] * 8
    tag_hand_scaler_match = [0.0] * 8
    tag_tom_match = [0.0] * 8
    slug_seen: dict[str, float] = {}
    hand_meta_tags: list[tuple[object, frozenset[str]]] = []

    for hc in hand:
        meta = _get_card_meta(hc)
        ctags = hc.tags if hc.markers else meta.tags
        cost = max(0, hc.effective_cost)
        is_zeroed = all_cards_zeroed or bool(
            zero_tag and (zero_tag in ctags or meta.after_all_tags)
        )
        title = meta.title

        if is_zeroed:
            if meta.immediate_energy_gain > cost and title != "Sleep In":
                net_e_pos += float(meta.immediate_energy_gain - cost)
            elif title == "Butter Tarts":
                net_e_pos += 1.5
            elif title in {"Potato Pancakes", "Istanbul"}:
                net_e_pos += 2.0
            elif title == "Shady Spot":
                net_e_pos += 2.5
            continue

        eff_h_len += 1
        hand_meta_tags.append((meta, ctags))
        bf_int = hc.effective_base_fun + meta.immediate_fun_gain
        bf = float(bf_int)
        total_cost += cost
        if bf > 0.0:
            base_funs.append(bf)
        if (
            bf_int > 0
            and not meta.must_play_late
            and cost <= max_first_cost
            and bf > best_first_fun
        ):
            best_first_fun = bf
        if (
            "Exercise" in ctags
            and not meta.must_play_first
            and bf_int >= 4
            and bf_int > max_ade_ex_fun
        ):
            max_ade_ex_fun = bf_int
        if cost == 0:
            zero_cost_cnt += 1
        if cost <= 1:
            cheap_cnt += 1
        elif cost <= 4:
            mid_cnt += 1
        else:
            heavy_cnt += 1
            if cost >= 8:
                unplay_heavy_cnt += 1

        if meta.immediate_energy_gain > cost and title != "Sleep In":
            net_e_pos += float(meta.immediate_energy_gain - cost)
        elif title == "Butter Tarts":
            net_e_pos += 1.5
        elif title in {"Potato Pancakes", "Istanbul"}:
            net_e_pos += 2.0
        elif title == "Shady Spot":
            net_e_pos += 2.5

        if (
            meta.is_multi_scaler or meta.is_global_after_scaler
        ) and meta.signed_match_benefit > 0.0:
            scaler_power += meta.signed_match_benefit
            scaler_cnt += 1
            for tg in meta.sorted_target_tags:
                ti = _TAG_BIT.get(tg)
                if ti is not None:
                    hand_scaler_by_tag[ti] += meta.signed_match_benefit

        for tg in ctags:
            ti = _TAG_BIT.get(tg)
            if ti is not None:
                tag_cnts[ti] += 1
                tb = tom_tag_bonuses.get(tg, 0.0)
                if tb != 0.0:
                    tag_tom_match[ti] += tb

        if "Relax" not in ctags and title != "Colouring":
            non_relax_cnt += 1
        if title == "Colouring":
            has_colouring = True
        elif title == "After Dinner Entertainment":
            has_ade = True
        elif title == "Paddleboat":
            has_paddleboat = True
        elif title == "Leftovers":
            has_leftovers = True
        elif title == "Assorted Cutlery":
            has_cutlery = True
        elif title == "Bougie Coffee Machine":
            has_bcm = True
        elif title == "Quacks":
            has_quacks = True
        elif title == "Poker":
            has_poker = True
        elif title == "Adventure Race":
            has_adv_race = True
        elif title == "Civilization the Boardgame":
            has_civ = True
        elif title == "Epic Duels":
            epic_duels_cnt += 1
        elif title == "Work Call":
            has_work_call = True
        elif title == "Fancy Craft":
            has_fancy_craft = True
        elif title == "Canoe":
            has_canoe = True
        elif title == "Water Trampoline":
            has_water_trampoline = True
        elif title == "Schwank":
            has_schwank = True
        elif title == "Couch Tube":
            has_couch_tube = True
        elif title == "Bohnanza":
            has_bohnanza = True
        elif title == "Classic Book":
            has_classic_book = True

        if title != "Work Call" and bf > max_non_wc_bf and cost <= 5:
            max_non_wc_bf = bf
        if (
            "Item" in ctags
            and title not in {"Fancy Craft", "Canoe"}
            and cost <= 6
            and cost > max_item_cost
        ):
            max_item_cost = cost
        if "Relax" in ctags and title != "Water Trampoline" and bf_int > max_relax_bf:
            max_relax_bf = bf_int
        if "Exercise" in ctags and title != "Schwank":
            ex_non_schwank_cnt += 1
        if title != "Couch Tube" and cost <= 5 and bf > best_partner_bf:
            best_partner_bf = bf
        if (
            bf_int <= 1
            and not meta.is_multi_scaler
            and not meta.goes_to_tomorrow
            and title not in {"Bohnanza", "Work Call"}
        ):
            fodder_cnt += 1

        if title in _RELAX_PAYOFF_TITLES:
            relax_payoff_cnt += 1
        if meta.is_acquirer or hc.definition.slug in _IRIDIUM_ACQUIRER_GAIN_BY_SLUG:
            acquirer_cnt += 1
        if title in _HYDROGEN_COPY_FOOD_TITLES:
            copy_food_cnt += 1
        if "Food" in ctags and cost >= 2 and title != "Leftovers":
            high_food_cnt += 1
        if title in _TRUNK_REORDER_TITLES:
            trunk_setter_cnt += 1
        if title in _HAND_TO_TRUNK_TITLES:
            has_hand_to_trunk = True
        if title in _TRUNK_PEEK_TITLES:
            has_trunk_peek = True
        if title in _BCM_PEEK_TITLES:
            has_bcm_peek = True
        if (cost >= 7 and bf_int >= 8) or title in _CUTLERY_BOMB_EXTRA_TITLES:
            has_cutlery_bomb = True
        if title in {"Wakesurf", "Drop a Ski"}:
            empty_hand_cnt += 1
        if title == "Wrestle the Kids":
            wrestle_pwtk_cnt += 1

        # Canonical per-slug tracking (skips custom unknown definitions gracefully).
        if not meta.defn or meta.defn is hc.definition:
            slug = hc.definition.slug
            if slug in _IRIDIUM_SLUG_TO_IDX:
                prev_w = slug_seen.get(slug, 0.0)
                slug_seen[slug] = prev_w + (1.0 if prev_w == 0.0 else 0.5)

    if tom_epic_prank > 0.0 and not all_cards_zeroed:
        capped_bf = best_first_fun if best_first_fun < 18.0 else 18.0
        bf_bonus = 0.75 * (capped_bf - 3.0) if capped_bf > 3.0 else 0.0
        static_adj += tom_epic_prank * (3.6 + bf_bonus)
        if best_first_fun > 3.0:
            feats.append((15, tom_epic_prank * (capped_bf - 3.0)))
    if tom_e > 0 and heavy_cnt > 0:
        feats.append((18, float(tom_e * min(heavy_cnt, 2))))
    if tom_dates > 0 and (cheap_cnt > 0 or net_e_pos > 0.0):
        feats.append((19, float(tom_dates * min(float(cheap_cnt) + net_e_pos, 5.0))))

    day_slope = (float(days_left) - 1.0) / 4.0
    total_cost_f = float(total_cost)
    if eff_h_len >= 1:
        feats.append((20, 1.0))
        if eff_h_len > 4:
            feats.append((21, float(eff_h_len - 4)))
        if eff_h_len > 7:
            feats.append((22, float(eff_h_len - 7)))
        if eff_h_len > 10:
            feats.append((23, float(eff_h_len - 10)))
        if day_slope != 0.0:
            feats.append((24, float(min(eff_h_len, 12)) * day_slope))

    avail_e_d6 = 7.0 + max(0.0, float(tom_e)) + net_e_pos
    if days_left == 1:
        if eff_h_len > 3:
            feats.append((25, float(eff_h_len - 3)))
        if eff_h_len > 6:
            feats.append((26, float(eff_h_len - 6)))
        used_e = min(total_cost_f, avail_e_d6)
        excess_cost = max(0.0, total_cost_f - avail_e_d6)
        if used_e > 0.0:
            feats.append((27, used_e))
        if excess_cost > 0.0:
            feats.append((28, excess_cost))
        if tom_photo:
            feats.append((29, tom_photo))
        if tom_dates:
            feats.append((30, tom_dates))
        if tom_e:
            feats.append((31, float(tom_e)))
        if tom_epic_prank:
            feats.append((32, tom_epic_prank))
    elif days_left == 2 and eff_h_len > 5:
        feats.append((33, float(eff_h_len - 5)))

    if base_funs:
        base_funs.sort(reverse=True)
        feats.append((34, sum(base_funs[:4])))
        feats.append((35, base_funs[0]))
    if zero_cost_cnt:
        feats.append((36, float(zero_cost_cnt)))
    if cheap_cnt:
        feats.append((37, float(cheap_cnt)))
    if mid_cnt:
        feats.append((38, float(mid_cnt)))
    if heavy_cnt:
        feats.append((39, float(heavy_cnt)))
    if unplay_heavy_cnt:
        feats.append((40, float(unplay_heavy_cnt)))
    if net_e_pos:
        feats.append((41, net_e_pos))
    if scaler_power:
        feats.append((42, scaler_power))
    if scaler_cnt:
        feats.append((43, float(scaler_cnt)))

    for meta, ctags in hand_meta_tags:
        if meta.is_multi_scaler:
            continue
        for tg in ctags:
            ti = _TAG_BIT.get(tg)
            if ti is not None and hand_scaler_by_tag[ti] > 0.0:
                tag_hand_scaler_match[ti] += hand_scaler_by_tag[ti]

    max_tag_cnt = 0
    for ti in range(8):
        cnt = tag_cnts[ti]
        if cnt > max_tag_cnt:
            max_tag_cnt = cnt
        b_i = 45 + 4 * ti
        if cnt >= 2:
            feats.append((b_i, 1.0))
        if cnt >= 3:
            feats.append((b_i + 1, 1.0))
        hm = tag_hand_scaler_match[ti]
        tm = tag_tom_match[ti]
        if hm != 0.0:
            feats.append((b_i + 2, hm))
        if tm != 0.0:
            feats.append((b_i + 3, tm))
    if max_tag_cnt:
        feats.append((44, float(max_tag_cnt)))

    if has_colouring and (relax_payoff_cnt > 0 or tom_photo > 0.0 or tom_has_relax_bonus):
        relax_syn = (
            float(relax_payoff_cnt)
            + tom_photo
            + (1.0 if (tom_has_relax_bonus and tom_photo == 0.0) else 0.0)
        )
        relax_cap = relax_syn if relax_syn < 3.0 else 3.0
        static_adj += 1.9 * relax_cap
        feats.append((77, relax_cap))
    if has_colouring and non_relax_cnt > 0:
        feats.append((78, float(min(non_relax_cnt, 4))))
    if has_ade and tag_cnts[_EX_TAG_IDX] > 0 and max_ade_ex_fun >= 4:
        ex_g = float(max_ade_ex_fun - 2)
        ex_cap = ex_g if ex_g < 8.0 else 8.0
        static_adj += 0.35 * ex_cap
        feats.append((79, ex_cap))
    if has_paddleboat and (acquirer_cnt + tom_photo) > 0:
        feats.append((80, min(float(acquirer_cnt) + tom_photo, 3.0)))
    if has_leftovers and copy_food_cnt > 0:
        feats.append((81, float(min(copy_food_cnt, 2))))
    if has_cutlery and trunk_setter_cnt > 0:
        if has_hand_to_trunk and has_cutlery_bomb:
            static_adj += 3.0
            feats.append((82, 1.0))
        elif has_trunk_peek:
            static_adj += 1.8
            feats.append((83, 1.0))
        elif has_hand_to_trunk and heavy_cnt > 0:
            static_adj += 1.6
            feats.append((84, 1.0))
        else:
            static_adj += 0.8
            feats.append((85, 1.0))
    if has_bcm:
        if has_hand_to_trunk and high_food_cnt > 0:
            static_adj += 1.6
            feats.append((86, 1.0))
        elif has_bcm_peek:
            static_adj += 1.2
            feats.append((87, 1.0))
    if has_quacks and has_trunk_peek:
        static_adj += 1.5
        feats.append((88, 1.0))
    if has_poker and trunk_setter_cnt > 0:
        static_adj += 1.1
        feats.append((89, 1.0))
    e_sup = max(0.0, float(tom_e)) + net_e_pos
    if has_adv_race and e_sup > 0.0:
        feats.append((90, min(e_sup, 6.0)))
    if has_civ and e_sup > 0.0:
        feats.append((91, min(e_sup, 6.0)))
    if empty_hand_cnt > 0:
        feats.append((92, float(empty_hand_cnt * max(0, 3 - len(hand)))))
    if wrestle_pwtk_cnt > 0:
        feats.append((93, float(wrestle_pwtk_cnt * min(len(hand), 5))))
    if epic_duels_cnt > 0 and cheap_cnt > 0:
        feats.append((94, float(epic_duels_cnt * min(cheap_cnt, 4))))
    if acquirer_cnt > 0:
        feats.append((95, float(acquirer_cnt * min(days_left, 3))))
    if copy_food_cnt > 0 and high_food_cnt > 0:
        feats.append((96, float(copy_food_cnt * min(high_food_cnt, 3))))
    if has_work_call and max_non_wc_bf > 0.0:
        feats.append((97, min(max_non_wc_bf, 10.0)))
    if (has_fancy_craft or has_canoe) and max_item_cost > 0:
        feats.append((98, float(min(max_item_cost, 6))))
    if has_water_trampoline and max_relax_bf > 0:
        feats.append((99, min(float(max_relax_bf), 10.0)))
    if has_schwank and ex_non_schwank_cnt >= 2:
        feats.append((100, 1.0))
    if has_couch_tube and best_partner_bf >= 4.0:
        feats.append((101, 1.0))
    if has_bohnanza and fodder_cnt > 0:
        feats.append((102, float(min(fodder_cnt, 3))))
    if has_classic_book and tag_cnts[_REL_TAG_IDX] > 0:
        feats.append((103, float(min(tag_cnts[_REL_TAG_IDX], 4))))

    is_d1 = days_left == 1
    slug_to_idx = _IRIDIUM_SLUG_TO_IDX
    base_off = _IRIDIUM_BASE_COUNT
    for slug in sorted(slug_seen):
        si = slug_to_idx[slug]
        w_s = slug_seen[slug]
        col0 = base_off + 3 * si
        feats.append((col0, w_s))
        if day_slope != 0.0:
            feats.append((col0 + 1, w_s * day_slope))
        if is_d1:
            feats.append((col0 + 2, w_s))

    return feats, static_adj


def _iridium_reserve_score_plain_specs(
    sorted_specs: Sequence[_IridiumCardSpec],
    tom_specs: Sequence[_IridiumCardSpec] | None,
    days_left: int,
) -> float:
    """Bit-exact fast path for `_iridium_reserve_score` on plain canonical cards with no character."""
    w = _IRIDIUM_BASE_WEIGHTS
    val = 0.0
    tom_e = 0
    tom_photo = 0.0
    tom_dates = 0.0
    tom_epic_prank = 0.0
    tom_has_relax_bonus = False
    has_tom_bonuses = False
    tom_tag_arr: list[float] | None = None

    if tom_specs:
        tom_f = 0
        tom_all_tags = 0.0
        tom_wild = 0.0
        tom_pos_smb = 0.0
        tom_neg_smb = 0.0
        for ts in tom_specs:
            tom_e += ts.tom_e
            tom_f += ts.tom_f
            if ts.tom_all_tags:
                tom_all_tags = 1.0
            tk = ts.tom_kind
            if tk == 1:
                tom_photo += 1.0
            elif tk == 2:
                tom_dates += 1.0
            elif tk == 3:
                tom_wild += 1.0
            elif tk == 4:
                tom_epic_prank += 1.0
            smb = ts.smb
            if smb > 0.0:
                tom_pos_smb += smb
                if ts.scaler_tag_idxs:
                    if tom_tag_arr is None:
                        tom_tag_arr = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        has_tom_bonuses = True
                    for ti in ts.scaler_tag_idxs:
                        tom_tag_arr[ti] += smb
            elif smb < 0.0:
                tom_neg_smb += smb
                if ts.scaler_tag_idxs:
                    if tom_tag_arr is None:
                        tom_tag_arr = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        has_tom_bonuses = True
                    for ti in ts.scaler_tag_idxs:
                        tom_tag_arr[ti] += smb
        if tom_e:
            val += w[7] * float(tom_e)
            if tom_e > 2:
                val += w[8] * float(tom_e - 2)
        if tom_f:
            val += w[9] * float(tom_f)
        if tom_all_tags:
            val += w[10] * tom_all_tags
        if tom_photo:
            val += w[11] * tom_photo
        if tom_dates:
            val += w[12] * tom_dates
        if tom_wild:
            val += w[13] * tom_wild
        if tom_epic_prank:
            val += w[14] * tom_epic_prank
        if tom_pos_smb:
            val += w[16] * tom_pos_smb
        if tom_neg_smb:
            val += w[17] * tom_neg_smb
        tom_has_relax_bonus = tom_tag_arr is not None and tom_tag_arr[_REL_TAG_IDX] > 0.0

    eff_h_len = len(sorted_specs)
    acc_a = 0
    acc_b = 0
    b_flags = 0
    total_cost = 0
    net_e_pos = 0.0
    scaler_power = 0.0
    scaler_cnt = 0
    bf_pos_cnt = 0
    bf_pos_sum_int = 0
    max_bf_pos = 0.0
    max_first_cost = 7 + (tom_e if tom_e > 0 else 0)
    best_first_fun = 0.0
    max_ade_ex_fun = 0
    max_non_wc_bf = 0.0
    max_item_cost = 0
    max_relax_bf = 0
    best_partner_bf = 0.0
    hand_scaler_by_tag: list[float] | None = None
    tag_tom_match: list[float] | None = (
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if has_tom_bonuses else None
    )

    for sp in sorted_specs:
        acc_a += sp.packed_a
        acc_b += sp.packed_b
        b_flags |= sp.bool_flags
        total_cost += sp.cost
        net_e_pos += sp.net_e_pos
        if sp.bf_pos:
            bf_pos_cnt += 1
            bf_pos_sum_int += sp.bf_int
            if sp.bf_float > max_bf_pos:
                max_bf_pos = sp.bf_float
        if (
            sp.bf_first_ok
            and sp.cost <= max_first_cost
            and sp.bf_float > best_first_fun
        ):
            best_first_fun = sp.bf_float
        if sp.non_wc_bf > max_non_wc_bf:
            max_non_wc_bf = sp.non_wc_bf
        if sp.has_tag_max:
            if sp.ade_ex_fun > max_ade_ex_fun:
                max_ade_ex_fun = sp.ade_ex_fun
            if sp.item_cost > max_item_cost:
                max_item_cost = sp.item_cost
            if sp.relax_bf > max_relax_bf:
                max_relax_bf = sp.relax_bf
        if sp.partner_bf > best_partner_bf:
            best_partner_bf = sp.partner_bf
        if sp.is_scaler:
            scaler_power += sp.smb
            scaler_cnt += 1
            if sp.scaler_tag_idxs:
                if hand_scaler_by_tag is None:
                    hand_scaler_by_tag = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                s_smb = sp.smb
                for ti in sp.scaler_tag_idxs:
                    hand_scaler_by_tag[ti] += s_smb
        if has_tom_bonuses:
            for ti in sp.tag_idxs:
                tb = tom_tag_arr[ti]  # type: ignore[index]
                if tb != 0.0:
                    tag_tom_match[ti] += tb  # type: ignore[index]

    tag_hand_scaler_match: list[float] | None = None
    if hand_scaler_by_tag is not None:
        tag_hand_scaler_match = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for sp in sorted_specs:
            if not sp.is_multi_scaler:
                for ti in sp.tag_idxs:
                    hs_v = hand_scaler_by_tag[ti]
                    if hs_v > 0.0:
                        tag_hand_scaler_match[ti] += hs_v

    zero_cost_cnt = acc_b & 0x1F
    cheap_cnt = (acc_b >> 5) & 0x1F
    mid_cnt = (acc_b >> 10) & 0x1F
    heavy_cnt = (acc_b >> 15) & 0x1F
    unplay_heavy_cnt = (acc_b >> 20) & 0x1F

    if tom_epic_prank > 0.0:
        capped_bf = best_first_fun if best_first_fun < 18.0 else 18.0
        bf_bonus = 0.75 * (capped_bf - 3.0) if capped_bf > 3.0 else 0.0
        val += tom_epic_prank * (3.6 + bf_bonus)
        if best_first_fun > 3.0:
            val += w[15] * (tom_epic_prank * (capped_bf - 3.0))
    if tom_e > 0 and heavy_cnt > 0:
        val += w[18] * float(tom_e * (heavy_cnt if heavy_cnt < 2 else 2))
    if tom_dates > 0.0 and (cheap_cnt > 0 or net_e_pos > 0.0):
        c_plus_e = float(cheap_cnt) + net_e_pos
        val += w[19] * float(tom_dates * (c_plus_e if c_plus_e < 5.0 else 5.0))

    day_slope = (float(days_left) - 1.0) / 4.0
    if eff_h_len >= 1:
        val += w[20]
        if eff_h_len > 4:
            val += w[21] * float(eff_h_len - 4)
            if eff_h_len > 7:
                val += w[22] * float(eff_h_len - 7)
                if eff_h_len > 10:
                    val += w[23] * float(eff_h_len - 10)
        if day_slope != 0.0:
            val += w[24] * (float(eff_h_len if eff_h_len < 12 else 12) * day_slope)

    avail_e_d6 = 7.0 + (float(tom_e) if tom_e > 0 else 0.0) + net_e_pos
    total_cost_f = float(total_cost)
    if days_left == 1:
        if eff_h_len > 3:
            val += w[25] * float(eff_h_len - 3)
            if eff_h_len > 6:
                val += w[26] * float(eff_h_len - 6)
        used_e = total_cost_f if total_cost_f < avail_e_d6 else avail_e_d6
        excess_cost = total_cost_f - avail_e_d6
        if used_e > 0.0:
            val += w[27] * used_e
        if excess_cost > 0.0:
            val += w[28] * excess_cost
        if tom_photo:
            val += w[29] * tom_photo
        if tom_dates:
            val += w[30] * tom_dates
        if tom_e:
            val += w[31] * float(tom_e)
        if tom_epic_prank:
            val += w[32] * tom_epic_prank
    elif days_left == 2 and eff_h_len > 5:
        val += w[33] * float(eff_h_len - 5)

    if bf_pos_cnt:
        if bf_pos_cnt <= 4:
            val += w[34] * float(bf_pos_sum_int)
            val += w[35] * max_bf_pos
        else:
            bf_all = [sp.bf_float for sp in sorted_specs if sp.bf_pos]
            bf_all.sort(reverse=True)
            val += w[34] * (bf_all[0] + bf_all[1] + bf_all[2] + bf_all[3])
            val += w[35] * bf_all[0]

    if zero_cost_cnt:
        val += w[36] * float(zero_cost_cnt)
    if cheap_cnt:
        val += w[37] * float(cheap_cnt)
    if mid_cnt:
        val += w[38] * float(mid_cnt)
    if heavy_cnt:
        val += w[39] * float(heavy_cnt)
    if unplay_heavy_cnt:
        val += w[40] * float(unplay_heavy_cnt)
    if net_e_pos:
        val += w[41] * net_e_pos
    if scaler_power:
        val += w[42] * scaler_power
    if scaler_cnt:
        val += w[43] * float(scaler_cnt)

    max_tag_cnt = 0
    if acc_a or tag_hand_scaler_match is not None or tag_tom_match is not None:
        for ti in range(8):
            cnt = (acc_a >> (6 * ti)) & 0x3F
            if cnt > max_tag_cnt:
                max_tag_cnt = cnt
            b_i = 45 + 4 * ti
            if cnt >= 2:
                val += w[b_i]
                if cnt >= 3:
                    val += w[b_i + 1]
            if tag_hand_scaler_match is not None:
                hm = tag_hand_scaler_match[ti]
                if hm != 0.0:
                    val += w[b_i + 2] * hm
            if tag_tom_match is not None:
                tm = tag_tom_match[ti]
                if tm != 0.0:
                    val += w[b_i + 3] * tm
        if max_tag_cnt:
            val += w[44] * float(max_tag_cnt)

    combo_hi = acc_b >> 25
    if b_flags or combo_hi:
        acquirer_cnt = combo_hi & 0x1F
        copy_food_cnt = (combo_hi >> 5) & 0x1F
        high_food_cnt = (combo_hi >> 10) & 0x1F
        trunk_setter_cnt = (combo_hi >> 15) & 0x1F
        empty_hand_cnt = (combo_hi >> 20) & 0x1F
        wrestle_pwtk_cnt = (combo_hi >> 25) & 0x1F
        epic_duels_cnt = (combo_hi >> 30) & 0x1F
        relax_payoff_cnt = (combo_hi >> 35) & 0x1F
        non_relax_cnt = (combo_hi >> 40) & 0x1F
        ex_non_schwank_cnt = (combo_hi >> 45) & 0x1F
        fodder_cnt = (combo_hi >> 50) & 0x1F

        if (b_flags & 1) and (
            relax_payoff_cnt > 0 or tom_photo > 0.0 or tom_has_relax_bonus
        ):
            relax_syn = (
                float(relax_payoff_cnt)
                + tom_photo
                + (1.0 if (tom_has_relax_bonus and tom_photo == 0.0) else 0.0)
            )
            relax_cap = relax_syn if relax_syn < 3.0 else 3.0
            val += (1.9 + w[77]) * relax_cap
        if (b_flags & 1) and non_relax_cnt > 0:
            val += w[78] * float(non_relax_cnt if non_relax_cnt < 4 else 4)
        if b_flags & 64:
            ex_tag_cnt = (acc_a >> (6 * _EX_TAG_IDX)) & 0x3F
            if ex_tag_cnt > 0 and max_ade_ex_fun >= 4:
                ex_g = float(max_ade_ex_fun - 2)
                ex_cap = ex_g if ex_g < 8.0 else 8.0
                val += (0.35 + w[79]) * ex_cap
        if (b_flags & 2) and (acquirer_cnt + tom_photo) > 0:
            acq_p = float(acquirer_cnt) + tom_photo
            val += w[80] * (acq_p if acq_p < 3.0 else 3.0)
        if (b_flags & 4) and copy_food_cnt > 0:
            val += w[81] * float(copy_food_cnt if copy_food_cnt < 2 else 2)
        if (b_flags & 8) and trunk_setter_cnt > 0:
            if (b_flags & 128) and (b_flags & 512):
                val += 3.0 + w[82]
            elif b_flags & 256:
                val += 1.8 + w[83]
            elif (b_flags & 128) and heavy_cnt > 0:
                val += 1.6 + w[84]
            else:
                val += 0.8 + w[85]
        if b_flags & 1024:
            if (b_flags & 128) and high_food_cnt > 0:
                val += 1.6 + w[86]
            elif b_flags & 8192:
                val += 1.2 + w[87]
        if (b_flags & 2048) and (b_flags & 256):
            val += 1.5 + w[88]
        if (b_flags & 4096) and trunk_setter_cnt > 0:
            val += 1.1 + w[89]
        if b_flags & 48:
            e_sup = (float(tom_e) if tom_e > 0 else 0.0) + net_e_pos
            if e_sup > 0.0:
                e_cap = e_sup if e_sup < 6.0 else 6.0
                if b_flags & 16:
                    val += w[90] * e_cap
                if b_flags & 32:
                    val += w[91] * e_cap
        if empty_hand_cnt > 0 and eff_h_len < 3:
            val += w[92] * float(empty_hand_cnt * (3 - eff_h_len))
        if wrestle_pwtk_cnt > 0:
            val += w[93] * float(
                wrestle_pwtk_cnt * (eff_h_len if eff_h_len < 5 else 5)
            )
        if epic_duels_cnt > 0 and cheap_cnt > 0:
            val += w[94] * float(epic_duels_cnt * (cheap_cnt if cheap_cnt < 4 else 4))
        if acquirer_cnt > 0:
            val += w[95] * float(acquirer_cnt * (days_left if days_left < 3 else 3))
        if copy_food_cnt > 0 and high_food_cnt > 0:
            val += w[96] * float(
                copy_food_cnt * (high_food_cnt if high_food_cnt < 3 else 3)
            )
        if (b_flags & 16384) and max_non_wc_bf > 0.0:
            val += w[97] * (max_non_wc_bf if max_non_wc_bf < 10.0 else 10.0)
        if (b_flags & 98304) and max_item_cost > 0:
            val += w[98] * float(max_item_cost if max_item_cost < 6 else 6)
        if (b_flags & 131072) and max_relax_bf > 0:
            val += w[99] * float(max_relax_bf if max_relax_bf < 10 else 10)
        if (b_flags & 262144) and ex_non_schwank_cnt >= 2:
            val += w[100]
        if (b_flags & 524288) and best_partner_bf >= 4.0:
            val += w[101]
        if (b_flags & 1048576) and fodder_cnt > 0:
            val += w[102] * float(fodder_cnt if fodder_cnt < 3 else 3)
        if b_flags & 2097152:
            rel_tag_cnt = (acc_a >> (6 * _REL_TAG_IDX)) & 0x3F
            if rel_tag_cnt > 0:
                val += w[103] * float(rel_tag_cnt if rel_tag_cnt < 4 else 4)

    if eff_h_len:
        is_d1 = days_left == 1
        has_slope = day_slope != 0.0
        i_s = 0
        while i_s < eff_h_len:
            sp_i = sorted_specs[i_s]
            rk = sp_i.slug_rank
            w_s = 1.0
            i_s += 1
            while i_s < eff_h_len and sorted_specs[i_s].slug_rank == rk:
                w_s += 0.5
                i_s += 1
            val += sp_i.w0 * w_s
            if has_slope:
                val += (sp_i.w_slope * day_slope) * w_s
            if is_d1:
                val += sp_i.w_d1 * w_s

    return val


def _iridium_reserve_score(
    sim: Game,
    player_index: int,
    next_tomorrow_cards: Sequence[CardInstance],
    days_left: int,
) -> float:
    """Evaluate Iridium's V_theta(hand, tomorrow, days_left) excluding training covariates."""
    if not _IRIDIUM_WEIGHTS_LOADED:
        from thenos.ais.osmium import _osmium_reserve_score

        return _osmium_reserve_score(sim, player_index, next_tomorrow_cards, days_left)
    feats, static_adj = _extract_iridium_features(
        sim,
        player_index,
        next_tomorrow_cards,
        days_left,
        include_training_covariates=False,
    )
    weights = _IRIDIUM_WEIGHTS
    val = static_adj
    for idx, fval in feats:
        val += weights[idx] * fval
    return val


def _quacks_ev_and_should_draw(
    outdoors_rem: int,
    total_rem: int,
    draws: int,
    base_fun: float = 1.0,
    mult: float = 1.0,
) -> tuple[float, bool]:
    """Solve exact hypergeometric backward induction for Quacks reveals."""
    if total_rem <= 0:
        return base_fun + 2.0 * draws, False
    out = max(0, min(outdoors_rem, total_rem))
    non_out = total_rem - out
    if non_out <= 0:
        return base_fun + 2.0 * draws, False
    horizon = min(7, non_out)
    # Backward DP: V[k] = optimal expected Fun given k successful draws beyond `draws`.
    v_next = base_fun + 2.0 * (draws + horizon)
    for k in range(horizon - 1, -1, -1):
        rem_t = total_rem - k
        rem_non = non_out - k
        stop_v = base_fun + 2.0 * (draws + k)
        cont_v = (rem_non / rem_t) * v_next
        if k == 0:
            should_draw = cont_v * mult > stop_v + 1e-9
            best_v = cont_v if should_draw else stop_v
            return best_v, should_draw
        v_next = cont_v if cont_v > stop_v else stop_v
    return base_fun + 2.0 * draws, False


def _draw_refill_card(sim: Game) -> CardInstance | None:
    """Draw a replacement Suitcase card, shuffling discard safely if needed."""
    if not sim.trunk and not sim.discard:
        return None
    try:
        return sim._draw_from_trunk()
    except Exception:
        return None


def _sim_opp_suitcase_pick_index(
    sim: Game, opp_idx: int, days_left: int
) -> int:
    """Fast observable-state proxy for an opponent choosing a Suitcase card."""
    suitcase = sim.suitcase
    if len(suitcase) <= 1:
        return 0
    opp = sim.players[opp_idx]
    is_hsim = type(sim) is _IRIDIUM_SIM_GAME_CLS_CACHED
    is_canon = is_hsim and bool(getattr(sim, "_all_canonical_defs", False))
    spec_by_slug = _OSMIUM_SPEC_BY_SLUG
    meta_by_slug = _HYDROGEN_META_BY_SLUG
    is_d6 = days_left <= 0

    fast_arr_ok = (
        is_canon
        and opp.character is None
        and sim.daily_condition is None
        and not getattr(sim, "_has_nonplain_hand", True)
        and not (
            sim._p_flags[opp_idx]  # type: ignore[attr-defined]
            & (_PF_HAS_COPIED | _PF_ALL_TAGS | _PF_MAY_HAVE_TAG_MARKERS)
        )
        and len(opp.hand) < 250
        and len(opp.played_today) < 250
        and all(not tc.markers for tc in opp.tomorrow_cards)
    )
    w_arr = None
    w_mask = 0
    wanted: dict[str, float] | None = None
    opp_ctx = None
    if fast_arr_ok:
        w_arr, w_mask = _build_w_arr_only(opp)

    best_score = float("-inf")
    best_indices: list[int] = [0]
    for i, card in enumerate(suitcase):
        score = 0.0
        slug = card.definition.slug
        if (
            fast_arr_ok
            and not card.markers
            and (meta := meta_by_slug.get(slug)) is not None
            and meta.q_const_eligible
            and not meta.has_own_cost_mod
        ):
            q_val = _eval_q_const_with_arr(meta, w_arr, w_mask, is_d6)  # type: ignore[arg-type]
        else:
            if wanted is None:
                wanted, opp_ctx = _build_wanted_and_ctx(opp, is_canon)
            q_val = _hydrogen_quick_card_desirability(
                sim,
                opp_idx,
                card,
                wanted,
                _ctx=opp_ctx,
                _in_hand=False,
                _meta=meta_by_slug.get(slug),
            )
        w_prior = _iridium_card_day_prior(slug, days_left) if not card.markers else None
        if w_prior is not None:
            if w_prior > 1.8:
                w_prior = 1.8 + 0.3 * (w_prior - 1.8)
            elif w_prior < -1.5:
                w_prior = -1.5
            score = 0.72 * q_val + 0.28 * w_prior
        else:
            score = q_val

        if score > best_score + 1e-9:
            best_score = score
            best_indices = [i]
        elif abs(score - best_score) <= 1e-9:
            best_indices.append(i)
    if len(best_indices) == 1:
        return best_indices[0]
    return sim.rng.choice(best_indices)


def _iridium_leader_weighted_denial(
    game: Game,
    player_index: int,
    option: CardInstance,
    pr_markers: dict[str, int] | None,
    scout_markers: Sequence[str] | None,
) -> float:
    """Weight late-game Suitcase denial by whether the target or leader threatens our Fun."""
    base_denial = _suitcase_denial_value(
        game, player_index, option, pr_markers, scout_markers
    )
    if base_denial <= 0.0 or game.day < DAY_COUNT - 1:
        return base_denial
    players = game.players
    my_fun = players[player_index].fun
    markers = option.markers
    threat_fun: int | None = None
    if markers and pr_markers:
        for m, owner_idx in pr_markers.items():
            if markers.get(m):
                opp_fun = players[owner_idx].fun
                if threat_fun is None or opp_fun > threat_fun:
                    threat_fun = opp_fun
    if threat_fun is None:
        threat_fun = max(
            (p.fun for i, p in enumerate(players) if i != player_index),
            default=my_fun,
        )
    return base_denial * (1.35 if threat_fun >= my_fun - 14 else 0.75)


def _iridium_marginal_bomb_denial(
    game: Game,
    player_index: int,
    options: Sequence[CardInstance],
    days_left: int,
) -> list[float]:
    """Estimate morning marginal denial value of keeping top picks from next_opp."""
    n_opts = len(options)
    if n_opts < 2:
        return [0.0] * n_opts
    players = game.players
    live_player = players[player_index]
    next_opp = players[(player_index + 1) % len(players)]
    pub_wanted = _wanted_tags_for_player_public(next_opp)
    meta_by_slug = _HYDROGEN_META_BY_SLUG
    dl_prior = days_left if days_left >= 1 else 1
    v_opp: list[float] = []
    for opt in options:
        defn = opt.definition
        slug = defn.slug
        meta = meta_by_slug.get(slug)
        is_plain_canon = (
            not opt.markers and meta is not None and meta.defn is defn
        )
        w_pr = _iridium_card_day_prior(slug, dl_prior) if is_plain_canon else None
        tags = meta.tags if is_plain_canon else opt.tags
        raw_syn = sum(pub_wanted.get(t, 0.0) for t in tags)
        tag_syn = -3.0 if raw_syn < -3.0 else (4.0 if raw_syn > 4.0 else raw_syn)
        if days_left >= 1 and w_pr is not None:
            v_opp.append(w_pr + 0.35 * tag_syn)
        else:
            bf = float(
                meta.base_fun + meta.immediate_fun_gain
                if is_plain_canon
                else opt.effective_base_fun
            )
            cost = float(defn.cost if not opt.markers else opt.effective_cost)
            v_opp.append(
                (bf - 0.85 * cost)
                + (0.35 * w_pr if w_pr is not None else 0.0)
                + 0.45 * tag_syn
            )
    floor_ref = 2.0 if days_left >= 1 else 2.5
    w_deny = (
        (0.30 if next_opp.fun >= live_player.fun - 14 else 0.12)
        if game.day >= DAY_COUNT - 1
        else 0.18
    )
    res: list[float] = []
    for i in range(n_opts):
        second_best = max(
            (v_opp[j] for j in range(n_opts) if j != i), default=0.0
        )
        marginal = min(4.5, max(0.0, v_opp[i] - max(second_best, floor_ref)))
        res.append(w_deny * marginal)
    return res


def _fast_unseen_summary(
    game: Game,
    player_index: int,
    _unseen_cache: dict | None = None,
) -> tuple[int, int, float]:
    """Compute `(outdoors_rem, unseen_total, max_tag_p)` via packed byte sums."""
    if (
        type(game) is not _IRIDIUM_SIM_GAME_CLS_CACHED
        or not game._all_canonical_defs  # type: ignore[attr-defined]
        or not _IRIDIUM_CATALOG_CANON_OK
    ):
        unseen_counts, unseen_total = _unseen_tag_counts_and_total(
            game, player_index, ()
        )
        if unseen_total <= 0:
            return (0, 0, 0.0)
        return (
            unseen_counts.get("Outdoors", 0),
            unseen_total,
            max(unseen_counts.values(), default=0) / unseen_total,
        )

    tpc = _IRIDIUM_TAG_PACKED_BY_SLUG
    disc = game.discard
    if not game.trunk and disc:
        disc_len = len(disc)
        vis_p = 0
        for c in disc:
            vis_p += tpc[c.definition.slug]
        out_rem = (vis_p >> _IRIDIUM_OUTDOORS_SHIFT) & 0xFF
        max_c = 0
        for sh in (0, 8, 16, 24, 32, 40, 48, 56):
            cnt = (vis_p >> sh) & 0xFF
            if cnt > max_c:
                max_c = cnt
        return (out_rem, disc_len, max_c / disc_len)

    players = game.players
    player = players[player_index]
    sc = game.suitcase
    p_hand = player.hand
    vis_len = len(sc) + len(disc) + len(p_hand)
    for p in players:
        vis_len += len(p.played_today) + len(p.tomorrow_cards)
    cat_total = _IRIDIUM_CATALOG_TOTAL
    unseen_total = cat_total - vis_len
    if unseen_total <= 0 or len(game.trunk) > cat_total:
        return (
            _IRIDIUM_CATALOG_OUTDOORS,
            cat_total if cat_total > 1 else 1,
            _IRIDIUM_CATALOG_MAX_P,
        )

    vis_p = 0
    for c in sc:
        vis_p += tpc[c.definition.slug]
    if _unseen_cache is not None:
        d_last = disc[-1].instance_id if disc else -1
        d_hit = _unseen_cache.get("_ud")
        if (
            d_hit is not None
            and d_hit[0] is disc
            and d_hit[1] == len(disc)
            and d_hit[2] == d_last
        ):
            vis_p += d_hit[3]
        else:
            dp = 0
            for c in disc:
                dp += tpc[c.definition.slug]
            _unseen_cache["_ud"] = (disc, len(disc), d_last, dp)
            vis_p += dp
    else:
        for c in disc:
            vis_p += tpc[c.definition.slug]
    for c in p_hand:
        vis_p += tpc[c.definition.slug]
    for idx in range(len(players)):
        p = players[idx]
        if idx != player_index and _unseen_cache is not None:
            pt = p.played_today
            tc = p.tomorrow_cards
            ok = ("_uo", idx)
            oh = _unseen_cache.get(ok)
            if (
                oh is not None
                and oh[0] is p
                and oh[1] == len(pt)
                and oh[2] == len(tc)
                and (not pt or oh[3] == pt[-1].instance_id)
                and (not tc or oh[4] == tc[-1].instance_id)
            ):
                vis_p += oh[5]
                continue
            op = 0
            for c in pt:
                op += tpc[c.definition.slug]
            for c in tc:
                op += tpc[c.definition.slug]
            _unseen_cache[ok] = (
                p,
                len(pt),
                len(tc),
                pt[-1].instance_id if pt else -1,
                tc[-1].instance_id if tc else -1,
                op,
            )
            vis_p += op
        else:
            for c in p.played_today:
                vis_p += tpc[c.definition.slug]
            for c in p.tomorrow_cards:
                vis_p += tpc[c.definition.slug]

    cat_packed = _IRIDIUM_CATALOG_TAG_PACKED
    out_rem = ((cat_packed >> _IRIDIUM_OUTDOORS_SHIFT) & 0xFF) - (
        (vis_p >> _IRIDIUM_OUTDOORS_SHIFT) & 0xFF
    )
    if out_rem < 0:
        out_rem = 0
    max_c = 0
    for sh in (0, 8, 16, 24, 32, 40, 48, 56):
        rem = ((cat_packed >> sh) & 0xFF) - ((vis_p >> sh) & 0xFF)
        if rem > max_c:
            max_c = rem
    return (out_rem, unseen_total, max_c / unseen_total)


class IridiumAI(OsmiumAI):
    """Unbiased CRN-locked real-draft Iridium policy with isolated caches."""

    BEAM_WIDTH = 40
    DAY35_BEAM_WIDTH = 48
    DAY6_BEAM_WIDTH = 88
    BRANCH_LIMIT = 13
    DAY6_BRANCH_LIMIT = 18
    DRAFT_BEAM_WIDTH = 14
    DAY6_DRAFT_BEAM_WIDTH = 18
    DRAFT_STAGE1_SAMPLES = 3
    DRAFT_STAGE2_SAMPLES = 2
    DRAFT_MARGIN = 1.6
    _inline_res_expected: tuple[type, dict, dict] | None = None
    _has_iridium_loop2: bool = True
    _reserve_eval_cache = _IRIDIUM_RESERVE_EVAL_CACHE
    _large_reserve_eval_cache = _IRIDIUM_LARGE_RESERVE_CACHE

    def __init__(self, rng: random.Random | None = None) -> None:
        super().__init__(rng)
        _ensure_iridium_caches()
        self._iridium_pending_double_pick: tuple[int, int, int, int] | None = None
        if type(self) is IridiumAI:
            self.__dict__.pop("_reserve_eval_cache", None)
            self.__dict__.pop("_large_reserve_eval_cache", None)
        else:
            if "_reserve_eval_cache" not in type(self).__dict__:
                self._reserve_eval_cache = {}
            if "_large_reserve_eval_cache" not in type(self).__dict__:
                self._large_reserve_eval_cache = {}
            _IRIDIUM_SUBCLASS_REFS.add(self)

    def _ensure_live_game(self, game: Game) -> None:
        if game.stats is _get_shared_sim_stats():
            return
        if self._live_game_ref is None or self._live_game_ref() is not game:
            self._iridium_pending_double_pick = None
        OsmiumAI._ensure_live_game(self, game)

    def choose_extra_suitcase_pick(
        self, game: Game, player_index: int, options: Sequence[CardInstance]
    ) -> bool:
        use_extra = super().choose_extra_suitcase_pick(game, player_index, options)
        if (
            use_extra
            and self._evaluation_depth == 0
            and game.stats is not _get_shared_sim_stats()
        ):
            total_picks = sum(game.players[player_index].picked_cards.values())
            self._iridium_pending_double_pick = (
                id(game),
                game.day,
                player_index,
                total_picks,
            )
        return use_extra

    def choose_suitcase_card(
        self,
        game: Game,
        player_index: int,
        options: Sequence[CardInstance],
    ) -> int:
        """Unbiased remaining-draft Suitcase selection with Two-Stage CRN sampling."""
        if self._evaluation_depth >= 1 or len(options) <= 1:
            return _HYDROGEN_EVAL_AI_SINGLETON.choose_suitcase_card(
                game, player_index, options
            )

        _ensure_iridium_caches()
        self._ensure_live_game(game)
        live_player = game.players[player_index]
        own_markers = _carbon_own_suitcase_markers(live_player)
        pr_markers, scout_markers = _opponent_suitcase_markers(game, player_index)

        if live_player.asleep:
            if game.day >= DAY_COUNT:
                return 0
            sim = _hydrogen_copy_game(
                self._prepare_observable_game(game, player_index)
            )
            sim_p = sim.players[player_index]
            today_fun = game.fun_scored_today(live_player)
            next_tom: list[CardInstance] = []
            for c in live_player.played_today:
                eff_t = _effective_card_title(c)
                if eff_t == "Chuck a Frisbee" or (
                    eff_t == "Nos Shirt" and today_fun > 7
                ):
                    sim_p.hand.append(CardInstance(c.instance_id, c.definition))
                    continue
                if not c.effective_behavior.has_tomorrow_action:
                    continue
                if eff_t == "Date's First Nos" and today_fun < 2:
                    continue
                if eff_t == "Epic Prank":
                    t_idx = (
                        c.markers.get("target_player_index")
                        if c.markers
                        else None
                    )
                    if (
                        isinstance(t_idx, int)
                        and today_fun < game.fun_scored_today(game.players[t_idx])
                    ):
                        continue
                next_tom.append(_clone_card(c))
            days_left_eod = DAY_COUNT - game.day
            if getattr(sim, "_all_canonical_defs", False) and any(
                c.definition.slug not in _OSMIUM_SPEC_BY_SLUG
                or _OSMIUM_SPEC_BY_SLUG[c.definition.slug].defn is not c.definition
                for c in (*sim_p.hand, *options)
            ):
                sim._all_canonical_defs = False  # type: ignore[attr-defined]
            best_val_eod = float("-inf")
            best_indices_eod: list[int] = [0]
            for idx, option in enumerate(options):
                opt_copy = CardInstance(option.instance_id, option.definition)
                sim_p.hand.append(opt_copy)
                try:
                    val = self._evaluate_tomorrow_and_reserve_fast(
                        sim, player_index, next_tom, days_left=days_left_eod
                    )
                finally:
                    sim_p.hand.pop()
                val += _iridium_leader_weighted_denial(
                    game, player_index, option, pr_markers, scout_markers
                )
                if own_markers and any(m in option.markers for m in own_markers):
                    val -= 3.0
                if val > best_val_eod + 1e-9:
                    best_val_eod = val
                    best_indices_eod = [idx]
                elif abs(val - best_val_eod) <= 1e-9:
                    best_indices_eod.append(idx)
            return self.rng.choice(best_indices_eod)

        if live_player.played_today and (
            len(live_player.played_today) >= 8
            or len(live_player.hand) >= 10
            or len(options) < 2
        ):
            return _HYDROGEN_EVAL_AI_SINGLETON.choose_suitcase_card(
                game, player_index, options
            )

        is_morning_live = (
            not live_player.played_today
            and game._is_setup
            and game.stats is not _get_shared_sim_stats()
        )
        remaining_draw_picks = (
            self._remaining_draw_picks_today(game, player_index)
            if is_morning_live
            else 0
        )
        total_picks_now = sum(live_player.picked_cards.values())
        pending_double = self._iridium_pending_double_pick
        immediate_extra = bool(
            is_morning_live
            and pending_double is not None
            and pending_double == (id(game), game.day, player_index, total_picks_now)
        )
        if immediate_extra:
            self._iridium_pending_double_pick = None
        fut_rounds = (
            max(0, min(2, remaining_draw_picks - (1 if immediate_extra else 0)))
            if is_morning_live
            else 0
        )

        days_left = DAY_COUNT - game.day
        my_pos = (player_index - game.starting_player) % 4
        opps_after = (3 - my_pos) if is_morning_live else 0

        has_stochastic_opt = any(
            opt.title in _STOCHASTIC_PLAY_TITLES for opt in options
        )
        has_touch_card = has_stochastic_opt or any(
            c.title in _IRIDIUM_SUITCASE_OR_TRUNK_TITLES
            for c in (*live_player.hand, *options)
        )

        if not live_player.played_today:
            if game.day == DAY_COUNT:
                draft_beam = self.DAY6_DRAFT_BEAM_WIDTH
                draft_max_plays = 12
            else:
                draft_beam = self.DRAFT_BEAM_WIDTH
                draft_max_plays = 11
            if fut_rounds >= 1 or immediate_extra:
                stage1_n = self.DRAFT_STAGE1_SAMPLES
                stage2_n = self.DRAFT_STAGE2_SAMPLES
                margin = self.DRAFT_MARGIN
            elif opps_after > 0:
                stage1_n = 2
                stage2_n = 0
                margin = 0.0
            elif game.day < DAY_COUNT:
                stage1_n = 2
                stage2_n = 0
                margin = 0.0
            else:
                # Day 6 Pick 3 with 0 opponents after us: deterministic unless touching Suitcase/Trunk.
                stage1_n = 2 if has_touch_card else 1
                stage2_n = 0
                margin = 0.0
        else:
            draft_beam = 12 if len(live_player.played_today) < 6 else 6
            draft_max_plays = 9 if len(live_player.played_today) < 6 else 5
            stage1_n = 2 if (has_touch_card or len(live_player.played_today) < 5) else 1
            stage2_n = 0
            margin = 0.0

        has_custom_draft_syn = (
            type(self)._draft_synergy_adjustment
            is not OsmiumAI._draft_synergy_adjustment
        )
        wanted_tags = (
            _build_wanted_and_ctx(
                live_player, getattr(game, "_all_canonical_defs", False)
            )[0]
            if has_custom_draft_syn
            else {}
        )
        n_fut_crn = fut_rounds if is_morning_live else 0

        def _make_sample() -> tuple[
            Game, tuple[tuple[CardInstance, ...], ...], tuple[CardInstance, ...]
        ]:
            base_sim = self._prepare_observable_game(game, player_index)
            known_ids = {
                kc.instance_id for kc in _get_sim_known_trunk_top(base_sim)
            }
            unseen_pool = [
                tc for tc in base_sim.trunk if tc.instance_id not in known_ids
            ]
            future_pools: list[tuple[CardInstance, ...]] = []
            cursor = 0
            if n_fut_crn > 0 and len(unseen_pool) >= 4 * (n_fut_crn + 1):
                for _ in range(n_fut_crn):
                    future_pools.append(tuple(unseen_pool[cursor : cursor + 4]))
                    cursor += 4
            elif n_fut_crn > 0:
                for _ in range(n_fut_crn):
                    if cursor + 4 <= len(unseen_pool):
                        future_pools.append(tuple(unseen_pool[cursor : cursor + 4]))
                        cursor += 4
            post_refills = tuple(unseen_pool[cursor : cursor + 4])
            return (base_sim, tuple(future_pools), post_refills)

        stage1_samples = [_make_sample() for _ in range(stage1_n)]
        syn_sim = stage1_samples[0][0]
        draft_opp_cache: dict | None = (
            {}
            if type(self)._search_best_day_plan is OsmiumAI._search_best_day_plan
            else None
        )

        groups_by_key: dict[tuple, int] = {}
        groups: list[tuple[int, CardInstance, float, list[int]]] = []
        bomb_denials = (
            _iridium_marginal_bomb_denial(game, player_index, options, days_left)
            if (
                is_morning_live
                and (opps_after >= 1 or fut_rounds >= 1)
                and len(options) >= 2
            )
            else None
        )
        for idx, option in enumerate(options):
            denial_val = _iridium_leader_weighted_denial(
                game, player_index, option, pr_markers, scout_markers
            ) + (bomb_denials[idx] if bomb_denials is not None else 0.0)
            has_own_m = bool(
                own_markers and any(m in option.markers for m in own_markers)
            )
            synergy_val = (
                self._draft_synergy_adjustment(
                    syn_sim, player_index, option, wanted_tags
                )
                + denial_val
                - (3.0 if has_own_m else 0.0)
            )
            opt_key = (
                (idx,)
                if (option.markers or option.is_tomorrow or has_custom_draft_syn)
                else (id(option.definition), has_own_m, denial_val)
            )
            g_idx = groups_by_key.get(opt_key)
            if g_idx is None:
                groups_by_key[opt_key] = len(groups)
                groups.append((idx, option, synergy_val, [idx]))
            else:
                groups[g_idx][3].append(idx)

        def _remove_trunk_id(sim_g: Game, cid: int) -> None:
            t_list = sim_g.trunk
            for t_i, tc in enumerate(t_list):
                if tc.instance_id == cid:
                    t_list.pop(t_i)
                    return

        def _eval_draft_option_sample(
            opt_idx: int,
            opt_card: CardInstance,
            sample_tup: tuple[
                Game, tuple[tuple[CardInstance, ...], ...], tuple[CardInstance, ...]
            ],
        ) -> float:
            base_sim, future_pools, post_refills = sample_tup
            sim = _hydrogen_copy_game(base_sim)
            sim.rng = _clone_random(base_sim.rng)
            if (
                opt_idx < len(sim.suitcase)
                and sim.suitcase[opt_idx].instance_id == opt_card.instance_id
            ):
                picked = sim.suitcase.pop(opt_idx)
            else:
                picked = _clone_card(opt_card)
            used_ids = {picked.instance_id}
            picked.markers.clear()
            sim.give_card(player_index, picked)
            sim.players[player_index].picked_cards[picked.title] += 1
            sim.record_card_pick_or_draw(player_index, picked)

            refill = _draw_refill_card(sim)
            if refill is not None:
                sim.suitcase.insert(min(opt_idx, len(sim.suitcase)), refill)
                used_ids.add(refill.instance_id)

            if immediate_extra and sim.suitcase:
                extra_i = self._fast_v_pick_index(
                    sim, player_index, tuple(sim.suitcase), days_left
                )
                extra_card = sim.suitcase.pop(extra_i)
                used_ids.add(extra_card.instance_id)
                extra_card.markers.clear()
                sim.give_card(player_index, extra_card)
                sim.players[player_index].picked_cards[extra_card.title] += 1
                sim.record_card_pick_or_draw(player_index, extra_card)
                refill_e = _draw_refill_card(sim)
                if refill_e is not None:
                    sim.suitcase.insert(min(extra_i, len(sim.suitcase)), refill_e)
                    used_ids.add(refill_e.instance_id)

            for pool in future_pools:
                cloned_pool = tuple(
                    _clone_card(c) for c in pool if c.instance_id not in used_ids
                )
                if not cloned_pool:
                    continue
                pick_i = self._fast_v_pick_index(
                    sim, player_index, cloned_pool, days_left
                )
                fut_card = cloned_pool[pick_i]
                used_ids.add(fut_card.instance_id)
                _remove_trunk_id(sim, fut_card.instance_id)
                fut_card.markers.clear()
                sim.give_card(player_index, fut_card)
                sim.players[player_index].picked_cards[fut_card.title] += 1

            # Replace post-draft Suitcase with CRN-locked unbiased unseen Trunk cards.
            if (
                is_morning_live
                and (fut_rounds >= 1 or opps_after > 0)
                and sim.suitcase
                and post_refills
            ):
                rep_iter = (
                    pr_c for pr_c in post_refills if pr_c.instance_id not in used_ids
                )
                for s_i in range(len(sim.suitcase)):
                    pr_c = next(rep_iter, None)
                    if pr_c is None:
                        break
                    pr_cid = pr_c.instance_id
                    for t_i, tc in enumerate(sim.trunk):
                        if tc.instance_id == pr_cid:
                            old_sc = sim.suitcase[s_i]
                            sim.suitcase[s_i] = _clone_card(tc)
                            sim.trunk[t_i] = old_sc
                            used_ids.add(pr_cid)
                            break

            prev_pending = self._draft_opp_pending_draws
            if is_morning_live and game.day < DAY_COUNT:
                self._draft_opp_pending_draws = tuple(
                    0
                    if o_idx == player_index
                    else fut_rounds
                    + (1 if ((o_idx - game.starting_player) % 4) > my_pos else 0)
                    for o_idx in range(4)
                )
            else:
                self._draft_opp_pending_draws = None
            try:
                if draft_opp_cache is not None:
                    _, sample_val = self._search_best_day_plan(
                        sim,
                        player_index,
                        beam_width=draft_beam,
                        max_plays=draft_max_plays,
                        _shared_opp_cache=draft_opp_cache,
                    )
                else:
                    _, sample_val = self._search_best_day_plan(
                        sim,
                        player_index,
                        beam_width=draft_beam,
                        max_plays=draft_max_plays,
                    )
            finally:
                self._draft_opp_pending_draws = prev_pending
            return sample_val

        plan_sums = [0.0] * len(groups)
        plan_counts = [0] * len(groups)
        active = list(range(len(groups)))
        for s_idx, base_sim in enumerate(stage1_samples):
            for g_i in active:
                rep_idx, rep_option, _, _ = groups[g_i]
                plan_sums[g_i] += _eval_draft_option_sample(
                    rep_idx, rep_option, base_sim
                )
                plan_counts[g_i] += 1
            if len(active) > 1 and stage1_n >= 3 and s_idx + 1 < stage1_n:
                cur_vals = {
                    g_i: (plan_sums[g_i] / plan_counts[g_i]) + groups[g_i][2]
                    for g_i in active
                }
                best_cur = max(cur_vals.values())
                elim_gap = 3.2 if s_idx == 0 else 2.0
                active = [
                    g_i
                    for g_i in active
                    if cur_vals[g_i] >= best_cur - elim_gap - 1e-9
                ]
                if len(active) == 1:
                    break

        stage1_vals = {
            g_i: (plan_sums[g_i] / plan_counts[g_i]) + groups[g_i][2]
            for g_i in active
        }
        best_s1 = max(stage1_vals.values())

        if stage2_n > 0 and len(active) > 1:
            finalists = [
                g_i
                for g_i in active
                if stage1_vals[g_i] >= best_s1 - margin - 1e-9
            ]
            if len(finalists) >= 2:
                stage2_samples = [_make_sample() for _ in range(stage2_n)]
                best_indices: list[int] = []
                best_value = float("-inf")
                for g_i in finalists:
                    rep_idx, rep_option, syn_val, group_indices = groups[g_i]
                    s_total = plan_sums[g_i]
                    for base_sim in stage2_samples:
                        s_total += _eval_draft_option_sample(
                            rep_idx, rep_option, base_sim
                        )
                    total_val = (s_total / (plan_counts[g_i] + stage2_n)) + syn_val
                    if total_val > best_value + 1e-9:
                        best_value = total_val
                        best_indices = list(group_indices)
                    elif abs(total_val - best_value) <= 1e-9:
                        best_indices.extend(group_indices)
                best_indices.sort()
                return self.rng.choice(best_indices)

        best_indices = []
        best_value = float("-inf")
        for g_i in active:
            total_val = stage1_vals[g_i]
            group_indices = groups[g_i][3]
            if total_val > best_value + 1e-9:
                best_value = total_val
                best_indices = list(group_indices)
            elif abs(total_val - best_value) <= 1e-9:
                best_indices.extend(group_indices)
        best_indices.sort()
        return self.rng.choice(best_indices)

    def _quacks_multiplier(self, game: Game, player_index: int) -> float:
        if game.day < DAY_COUNT - 1:
            return 1.0
        my_fun = game.players[player_index].fun
        best_opp = max(
            (p.fun for idx, p in enumerate(game.players) if idx != player_index),
            default=my_fun,
        )
        lead = my_fun - best_opp
        if game.day == DAY_COUNT:
            if lead >= 8:
                return 0.86
            if lead <= -7:
                return 1.14
        elif lead >= 10:
            return 0.90
        return 1.0

    def choose_optional_action(
        self,
        game: Game,
        player_index: int,
        action: str,
    ) -> bool:
        if "Quacks" in action and game.stats is not _get_shared_sim_stats():
            self._ensure_live_game(game)
            player = game.players[player_index]
            last_card = player.played_today[-1] if player.played_today else None
            if last_card is None:
                return False
            key = (id(game), game.day, len(player.played_today), id(last_card))
            if self._quacks_card_key != key:
                self._quacks_card_key = key
                self._quacks_draws = 0
            draws = self._quacks_draws
            self._quacks_draws += 1
            known_top = self._get_live_known_trunk_top(game, player_index)
            if known_top:
                top_c = known_top[0]
                if "Outdoors" in top_c.tags:
                    return False
                reach_e = _fast_reachable_energy(game, player_index)
                has_ac = any(
                    hc.definition.title == "Assorted Cutlery"
                    and game.energy_cost(player_index, hc) <= reach_e
                    for hc in player.hand
                )
                if (
                    has_ac
                    and _osmium_free_play_value(game, player_index, top_c) >= 5.5
                ):
                    return False
                return True
            unseen_counts, unseen_total = _unseen_tag_counts_and_total(
                game, player_index, known_top
            )
            mult = self._quacks_multiplier(game, player_index)
            _, should_draw = _quacks_ev_and_should_draw(
                unseen_counts.get("Outdoors", 0),
                unseen_total,
                draws,
                base_fun=float(last_card.effective_base_fun),
                mult=mult,
            )
            return should_draw
        return super().choose_optional_action(game, player_index, action)

    def _iridium_loop2_adj(
        self,
        terminal_sim: Game,
        player_index: int,
        *,
        _unseen_cache: dict | None = None,
        _world_id: int = -1,
    ) -> float:
        is_hsim = type(terminal_sim) is _IRIDIUM_SIM_GAME_CLS_CACHED
        player = terminal_sim.players[player_index]
        played = player.played_today
        adj = 0.0
        if terminal_sim.day == DAY_COUNT:
            gd_cnt = 0
            for c in played:
                m = c.markers
                eff_t = (
                    c.definition.title
                    if (not m or "_copied_definition" not in m)
                    else _effective_card_title(c)
                )
                if eff_t == "Group Dinner":
                    gd_cnt += 1
            if gd_cnt > 0:
                start_funs = (
                    terminal_sim._fun_at_start_of_day  # type: ignore[attr-defined]
                    if is_hsim
                    else None
                )
                if start_funs is not None:
                    my_s = start_funs[player_index]
                    best_opp = max(
                        s for i, s in enumerate(start_funs) if i != player_index
                    )
                else:
                    players = terminal_sim.players
                    my_s = players[player_index].fun
                    best_opp = max(
                        p.fun
                        for i, p in enumerate(players)
                        if i != player_index
                    )
                lead = my_s - best_opp
                if -14 <= lead <= 14:
                    adj -= 0.65 * gd_cnt
                elif lead < -18 or lead > 18:
                    adj += 0.55 * gd_cnt
        pf = terminal_sim._p_flags[player_index] if is_hsim else 0  # type: ignore[attr-defined]
        if is_hsim and not (pf & _PF_HAS_BLIND_QP):
            return adj
        blind_cards: list[CardInstance] = []
        for c in played:
            m = c.markers
            if m and (
                (c.definition.title == "Quacks" and m.get("_blind_quacks"))
                or (c.definition.title == "Poker" and m.get("_blind_poker"))
            ):
                blind_cards.append(c)
        if not blind_cards:
            return adj

        if _unseen_cache is not None and _world_id >= 0:
            u_key = (
                _world_id,
                len(terminal_sim.trunk),
                len(terminal_sim.discard),
                len(terminal_sim.suitcase),
                len(player.hand) + len(played) + len(player.tomorrow_cards),
            )
            u_res = _unseen_cache.get(u_key)
            if u_res is None:
                u_res = _fast_unseen_summary(
                    terminal_sim, player_index, _unseen_cache
                )
                _unseen_cache[u_key] = u_res
            outdoors_rem, unseen_total, max_tag_p = u_res
            if unseen_total <= 0:
                return adj
        else:
            outdoors_rem, unseen_total, max_tag_p = _fast_unseen_summary(
                terminal_sim, player_index, None
            )
            if unseen_total <= 0:
                return adj

        plain_cf_ok = (
            is_hsim
            and terminal_sim._all_canonical_defs  # type: ignore[attr-defined]
            and terminal_sim.daily_condition is None
            and player.character is None
            and not (
                pf
                & (
                    _PF_HAS_NONADD_FUN_MOD
                    | _PF_HAS_TOM_FUN_MOD
                    | _PF_HAS_COPIED
                    | _PF_ALL_TAGS
                    | _PF_MAY_HAVE_TAG_MARKERS
                )
            )
        )
        if plain_cf_ok and (pf & _PF_HAS_FUN_MOD):
            meta_by_slug_cf = _HYDROGEN_META_BY_SLUG
            for pc_cf in played:
                m_cf = meta_by_slug_cf[pc_cf.definition.slug]
                if m_cf.mod_fun_kind and (
                    m_cf.mod_fun_mask == 0
                    or (m_cf.mod_fun_mask & _MASK_BOARD_GAME)
                ):
                    plain_cf_ok = False
                    break
        mult_q: float | None = None
        for c in blind_cards:
            t = c.definition.title
            m = c.markers
            if t == "Quacks":
                if mult_q is None:
                    mult_q = self._quacks_multiplier(terminal_sim, player_index)
                ebs = float(c.effective_base_fun)
                if (
                    plain_cf_ok
                    and not c.is_tomorrow
                    and not m.get("_quacks_outdoors")
                    and m.get("energy_cubes", 0) == 1
                    and ebs == 0.0
                ):
                    orig_scored = 2
                    busted_scored = 0
                    mult_ratio = 1.0
                else:
                    orig_scored = terminal_sim.card_fun(player_index, c)
                    prev_out = m.get("_quacks_outdoors", False)
                    m["_quacks_outdoors"] = True
                    try:
                        busted_scored = terminal_sim.card_fun(player_index, c)
                    finally:
                        m["_quacks_outdoors"] = prev_out
                    mult_ratio = (orig_scored - busted_scored) / max(1.0, ebs + 2.0)
                dp_key = (outdoors_rem, unseen_total, ebs, mult_q)
                dp_res = _QUACKS_DP0_CACHE.get(dp_key)
                if dp_res is None:
                    dp_res = _quacks_ev_and_should_draw(
                        outdoors_rem,
                        unseen_total,
                        0,
                        base_fun=ebs,
                        mult=mult_q,
                    )
                    if len(_QUACKS_DP0_CACHE) >= 4096:
                        _QUACKS_DP0_CACHE.clear()
                    _QUACKS_DP0_CACHE[dp_key] = dp_res
                adj += (busted_scored + mult_ratio * dp_res[0]) - (orig_scored + 0.15)
            elif t == "Poker" and not m.get("poker_success"):
                if plain_cf_ok and not c.is_tomorrow:
                    poker_diff = 4
                else:
                    prev_ok = m.get("poker_success", False)
                    s_miss = terminal_sim.card_fun(player_index, c)
                    m["poker_success"] = True
                    try:
                        s_hit = terminal_sim.card_fun(player_index, c)
                    finally:
                        m["poker_success"] = prev_ok
                    poker_diff = s_hit - s_miss
                poker_bonus = max_tag_p * float(poker_diff)
                adj += poker_bonus - 1.25
        return adj

    def _select_root_play_action(
        self,
        game: Game,
        player_index: int,
        playable_hand_indices: Sequence[int],
        *,
        allow_bed_now: bool,
        in_extra_play: bool = False,
    ) -> int | None:
        played_count = len(game.players[player_index].played_today)
        use_multi = (
            self.PLAY_SAMPLES > 1
            and played_count < 8
            and self._has_active_stochastic_play(
                game, player_index, playable_hand_indices
            )
        )
        base_sim = self._prepare_observable_game(game, player_index)
        first_action_0, max_val_0, table_0 = self._search_best_day_plan_with_table(
            base_sim,
            player_index,
            beam_width=self.BEAM_WIDTH,
            allow_bed_now=allow_bed_now,
            allowed_first_indices=playable_hand_indices,
            in_extra_play=in_extra_play,
        )
        player_live = game.players[player_index]

        def _order_rank(act_idx: int) -> int:
            t = player_live.hand[act_idx].title
            if t in _IRIDIUM_INFO_EARLY_TITLES:
                return 0
            if t in _IRIDIUM_LATE_REACTIVE_TITLES:
                return 2
            return 1

        def _tiebreak_scores(
            scores: list[tuple[int | None, float]],
            chosen: int | None,
            ref_val: float,
            window: float,
        ) -> int | None:
            if not scores:
                return chosen
            best_v = max(v for _, v in scores)
            if any(a is None and v >= best_v - 1e-9 for a, v in scores):
                return None
            if chosen is None and allow_bed_now:
                bed_entry = next((v for a, v in scores if a is None), None)
                if bed_entry is not None and bed_entry >= best_v - 1e-9:
                    return None
            pool = [
                (a, v)
                for a, v in scores
                if a is not None and 0 <= a < len(player_live.hand) and v >= ref_val - window - 1e-9
            ]
            if len(pool) <= 1:
                return chosen
            best_rank = min(_order_rank(a) for a, _ in pool)  # type: ignore[arg-type]
            in_rank = [(a, v) for a, v in pool if _order_rank(a) == best_rank]  # type: ignore[arg-type]
            max_in_rank = max(v for _, v in in_rank)
            final_cands = sorted(a for a, v in in_rank if v >= max_in_rank - 0.02 - 1e-9)  # type: ignore[type-var]
            return self.rng.choice(final_cands)

        if not use_multi or len(table_0) <= 1:
            if first_action_0 is None or len(table_0) <= 1:
                return first_action_0
            scores_list = [(a, v) for a, (v, _) in table_0.items()]
            if game.day >= DAY_COUNT:
                return _tiebreak_scores(scores_list, first_action_0, max_val_0, 0.10)
            chosen_entry = table_0.get(first_action_0)
            if chosen_entry is not None:
                c_val, c_st = chosen_entry
                cp = c_st.players[player_index]
                c_sig = (
                    cp.energy,
                    len(cp.tomorrow_cards),
                    sorted(c.title for c in cp.hand),
                )
                same_cfg_scores: list[tuple[int | None, float]] = []
                for a, (v, st) in table_0.items():
                    if a is None:
                        continue
                    sp = st.players[player_index]
                    if (
                        sp.energy == c_sig[0]
                        and len(sp.tomorrow_cards) == c_sig[1]
                        and sorted(c.title for c in sp.hand) == c_sig[2]
                    ):
                        same_cfg_scores.append((a, v))
                return _tiebreak_scores(
                    same_cfg_scores, first_action_0, c_val, 0.08
                )
            return first_action_0

        ranked_act = sorted(
            table_0.items(), key=lambda kv: kv[1][0], reverse=True
        )
        contenders: list[int | None] = []
        for act, (val0, _) in ranked_act:
            if len(contenders) < 4 and val0 >= max_val_0 - 3.2:
                contenders.append(act)
            elif (
                act is not None
                and act < len(player_live.hand)
                and player_live.hand[act].title in _STOCHASTIC_PLAY_TITLES
                and val0 >= max_val_0 - 4.5
                and len(contenders) < 5
            ):
                contenders.append(act)
        if len(contenders) <= 1:
            return first_action_0

        extra_samples = [
            self._prepare_observable_game(game, player_index)
            for _ in range(self.PLAY_SAMPLES - 1)
        ]
        top_is_stochastic = (
            first_action_0 is not None
            and first_action_0 < len(player_live.hand)
            and player_live.hand[first_action_0].title in _STOCHASTIC_PLAY_TITLES
        )
        if top_is_stochastic:
            extra_samples.append(
                self._prepare_observable_game(game, player_index)
            )

        best_actions: list[int | None] = []
        best_mean = float("-inf")
        mean_scores: list[tuple[int | None, float]] = []
        n_total = 2.0 + len(extra_samples)
        can_reuse_bed = (
            not game.daily_conditions
            and not any(p.character is not None for p in game.players)
            and type(base_sim) is _IRIDIUM_SIM_GAME_CLS_CACHED
            and not (
                base_sim._p_flags[player_index]  # type: ignore[attr-defined]
                & (_PF_HAS_END_DAY | _PF_HAS_AWAKE_OPP_TERM)
            )
        )

        for cand in contenders:
            total = 2.0 * table_0[cand][0]
            valid = True
            for s_idx, sim in enumerate(extra_samples):
                root_skipped = sim.players[player_index].skipped_turns
                if cand is None:
                    bed_sim = _hydrogen_copy_game_for_play(sim, player_index)
                    if not in_extra_play:
                        bed_sim.go_to_bed(player_index)
                    bed_val = self._evaluate_terminal_day(
                        bed_sim,
                        player_index,
                        turns_from_root=1 if in_extra_play else 0,
                        root_skipped_turns=root_skipped,
                    )
                    if can_reuse_bed:
                        total += len(extra_samples) * bed_val
                        break
                    total += bed_val
                else:
                    try:
                        cand_card = sim.players[player_index].hand[cand]
                        child_extra = in_extra_play or _card_allows_extra_plays(
                            sim, sim.players[player_index], cand_card
                        )
                        child = self._simulate_play_step(
                            sim, player_index, cand
                        )
                        c_player = child.players[player_index]
                        if c_player.asleep:
                            val = self._evaluate_terminal_day(
                                child,
                                player_index,
                                turns_from_root=1,
                                root_skipped_turns=root_skipped,
                            )
                        else:
                            _, val = self._search_best_day_plan(
                                child,
                                player_index,
                                beam_width=13,
                                max_plays=10,
                                allow_bed_now=True,
                                base_turns_offset=1,
                                root_skipped_override=root_skipped,
                                start_extra_active=child_extra,
                            )
                        if (
                            s_idx == 0
                            and len(extra_samples) > 1
                            and can_reuse_bed
                            and not cand_card.markers
                            and not cand_card.is_tomorrow
                            and cand_card.title not in _IRIDIUM_WORLD_TOUCH_TITLES
                            and type(child) is _IRIDIUM_SIM_GAME_CLS_CACHED
                            and child._all_canonical_defs  # type: ignore[attr-defined]
                            and not child._has_nonplain_hand  # type: ignore[attr-defined]
                            and child._known_trunk_state is None  # type: ignore[attr-defined]
                            and child.trunk is sim.trunk
                            and child.suitcase is sim.suitcase
                            and not (
                                child._p_flags[player_index]  # type: ignore[attr-defined]
                                & (
                                    _PF_HAS_END_DAY
                                    | _PF_HAS_AWAKE_OPP_TERM
                                    | _PF_HAS_EUCHRE_AWARDS
                                    | _PF_HAS_PHOTO_SHOOT
                                    | _PF_HAS_GENERIC_CARD_PLAY
                                    | _PF_HAS_GENERIC_TOM_PLAY
                                    | _PF_HAS_BLIND_QP
                                    | _PF_HAS_COPIED
                                )
                            )
                            and (
                                c_player.asleep
                                or not child.hand_playable_with_costs(  # type: ignore[attr-defined]
                                    player_index
                                )
                                or all(
                                    not hc.markers
                                    and not hc.is_tomorrow
                                    and hc.definition.title
                                    not in _IRIDIUM_WORLD_TOUCH_TITLES
                                    for hc in c_player.hand
                                )
                            )
                        ):
                            total += len(extra_samples) * val
                            break
                        total += val
                    except Exception:
                        valid = False
                        break
            if not valid:
                continue
            mean_val = total / n_total
            mean_scores.append((cand, mean_val))
            if mean_val > best_mean + 1e-9:
                best_mean = mean_val
                best_actions = [cand]
            elif abs(mean_val - best_mean) <= 1e-9:
                best_actions.append(cand)

        if not best_actions:
            return first_action_0
        if None in best_actions:
            return None
        chosen = self.rng.choice(best_actions)
        return _tiebreak_scores(mean_scores, chosen, best_mean, 0.10)

    def _quick_hand_keep_score(
        self,
        game: Game,
        player_index: int,
        card: CardInstance,
        wanted_tags: dict[str, float],
        *,
        days_left: int,
        has_eod_hand: bool,
        has_paddleboard: bool = False,
    ) -> float:
        """Estimate marginal keep value of a hand card for discards/trades."""
        player = game.players[player_index]
        cost = game.energy_cost(player_index, card)
        keep_v = _hydrogen_hand_keep_value(
            game,
            player_index,
            card,
            wanted_tags,
            cost=cost,
            _has_eod_hand=has_eod_hand,
        )
        can_play_now = cost <= player.energy and card.effective_behavior.can_play(
            game, player, card
        )
        if days_left <= 0:
            if not can_play_now and not has_eod_hand:
                return 0.0
            if has_paddleboard and not can_play_now:
                return -1.0
        w_day = (
            _iridium_card_day_prior(card.definition.slug, days_left)
            if (days_left > 0 and not card.markers)
            else None
        )
        if w_day is not None:
            keep_v = 0.60 * keep_v + 0.40 * max(0.0, w_day + 0.5)
        return keep_v

    def choose_cards_to_discard(
        self,
        game: Game,
        player_index: int,
        options: Sequence[CardInstance],
    ) -> Sequence[int]:
        if not options:
            return ()
        player = game.players[player_index]
        last_played = (
            _effective_card_title(player.played_today[-1])
            if player.played_today
            else ""
        )
        if last_played == "Istanbul":
            return super().choose_cards_to_discard(game, player_index, options)

        days_left = DAY_COUNT - game.day
        wanted_tags, ctx = _build_wanted_and_ctx(
            player, getattr(game, "_all_canonical_defs", False)
        )
        has_eod_hand = any(
            _effective_card_title(c) == "Wrestle the Kids"
            for z in (player.played_today, player.hand)
            for c in z
        )
        has_paddleboard = any(
            _effective_card_title(c) == "Paddleboard"
            for c in player.played_today
        )

        if last_played == "Navy SEALing":
            ns_card = player.played_today[-1]
            # Exact per-discard multiplier measured on a safe sim clone (never mutates live game).
            mult = 2.0
            if (
                game.stats is not _get_shared_sim_stats()
                and self._evaluation_depth == 0
            ):
                base_sim = self._prepare_observable_game(game, player_index)
                sim_m = _hydrogen_copy_game_for_play(base_sim, player_index)
                sim_ns = sim_m.players[player_index].played_today[-1]
                prev_cubes = sim_ns.markers.get("energy_cubes", 0)
                sim_ns.markers["energy_cubes"] = 0
                f0 = sim_m.card_fun(player_index, sim_ns)
                sim_ns.markers["energy_cubes"] = 1
                f1 = sim_m.card_fun(player_index, sim_ns)
                sim_ns.markers["energy_cubes"] = prev_cubes
                mult = float(f1 - f0)
            else:
                if any(
                    _effective_card_title(c) == "Bring a Friend"
                    for c in player.played_today[:-1]
                ) or (
                    len(player.played_today) >= 2
                    and _effective_card_title(player.played_today[-2]) == "Work Call"
                ):
                    mult = 4.0
                base_sim = None

            if mult <= 0.0:
                return ()
            vals = [
                self._quick_hand_keep_score(
                    game,
                    player_index,
                    opt,
                    wanted_tags,
                    days_left=days_left,
                    has_eod_hand=has_eod_hand,
                    has_paddleboard=has_paddleboard,
                )
                for opt in options
            ]
            ranked = sorted(range(len(options)), key=lambda i: vals[i])
            thresh = mult + (0.2 if days_left > 0 else 0.0)
            greedy = tuple(i for i in ranked if vals[i] < thresh)
            if (
                base_sim is None
                or self._evaluation_depth >= 1
                or len(player.played_today) >= 9
                or game.stats is _get_shared_sim_stats()
                or len(player.hand) != len(options)
                or any(
                    hc.instance_id != opt.instance_id
                    for hc, opt in zip(player.hand, options)
                )
            ):
                return greedy

            g_len = len(greedy)
            cand_lens = {
                0,
                max(0, g_len - 1),
                g_len,
                min(len(ranked), g_len + 1),
                min(len(ranked), g_len + 2),
                len(ranked),
            }
            candidates = sorted(
                {tuple(sorted(ranked[:k])) for k in cand_lens},
                key=len,
            )
            best_val = float("-inf")
            best_choice: tuple[int, ...] = tuple(sorted(greedy))
            prev_depth = self._evaluation_depth
            self._evaluation_depth = 1
            try:
                for disc_tuple in candidates:
                    sim = _hydrogen_copy_game(base_sim)
                    sim.rng = _clone_random(base_sim.rng)
                    sim_p = sim.players[player_index]
                    sim_src = sim_p.played_today[-1]
                    try:
                        discarded = sim.discard_cards_from_hand(
                            player_index, disc_tuple
                        )
                        sim_src.markers["energy_cubes"] = len(discarded)
                        if sim_src.markers["energy_cubes"]:
                            sim._p_flags[player_index] |= _PF_HAS_SIG_MARKER  # type: ignore[attr-defined]
                        for t_src in tuple(sim_p.tomorrow_cards):
                            t_src.effective_behavior.on_tomorrow_card_play(
                                sim, sim_p, t_src, sim_src
                            )
                        for p_src in tuple(sim_p.played_today):
                            p_src.effective_behavior.on_card_play(
                                sim, sim_p, p_src, sim_src
                            )
                        _, val = self._search_best_day_plan(
                            sim,
                            player_index,
                            beam_width=10,
                            max_plays=8,
                            allow_bed_now=True,
                            base_turns_offset=1,
                            root_skipped_override=base_sim.players[player_index].skipped_turns,
                            start_extra_active=_card_allows_extra_plays(
                                sim, sim_p, sim_src
                            ),
                        )
                    except Exception:
                        continue
                    if val > best_val + 1e-9:
                        best_val = val
                        best_choice = disc_tuple
            finally:
                self._evaluation_depth = prev_depth
            return best_choice

        if last_played == "Bohnanza":
            hand = player.hand
            hand_tags = {t for c in hand for t in c.tags}
            affordable = [
                (hc, _effective_card_title(hc))
                for hc in hand
                if game.energy_cost(player_index, hc) <= player.energy
            ]
            played_len = len(player.played_today)
            has_acquirer = any(
                c.definition.slug in _IRIDIUM_ACQUIRER_GAIN_BY_SLUG
                and game.energy_cost(player_index, c) <= player.energy
                for c in hand
            )
            auras: list[float] = []
            for card in options:
                prof = _beryllium_build_profile(card)
                ct = _effective_card_title(card)
                aura = 0.0
                if prof.goes_to_tomorrow and days_left >= 1:
                    t_v = prof.tomorrow_start_fun + prof.tomorrow_start_energy * 1.2
                    if ct == "Photo Shoot":
                        t_v += 5.5
                    elif ct == "Date's First Nos":
                        t_v += 6.0
                    elif ct == "Colouring":
                        t_v += 4.5
                    elif prof.signed_match_benefit != 0.0:
                        t_v += prof.signed_match_benefit * 1.4
                    if t_v > 0.0:
                        aura += t_v
                if ct == "Chuck a Frisbee" and days_left >= 1:
                    aura += 2.2
                elif ct == "Scout Other Cottages" and days_left >= 1:
                    aura += 3.2
                if hand and player.energy > 0:
                    if prof.is_multi_scaler and not prof.is_before_scaler:
                        if prof.target_tags & hand_tags:
                            aura += max(0.0, prof.signed_match_benefit * 1.5)
                    elif prof.is_global_after_scaler:
                        aura += max(0.0, prof.signed_match_benefit * 1.8)
                    elif ct in {"Christmas Name Draw", "Colouring"}:
                        aura += 2.5
                    elif ct == "Paddleboat" and has_acquirer:
                        aura += 3.0
                c_tags = card.tags
                for hc, ht in affordable:
                    # Only credit Couch Tube if trashing leaves us able to hit len==2.
                    if ht == "Couch Tube" and played_len <= 3:
                        aura += 1.0
                    elif ht in {"Evening on the Dock", "Nos Book"}:
                        aura += 0.9
                    elif ht == "New Nos Book Entry" and played_len <= 5:
                        aura += 0.8
                    elif ht == "Cliff Climbing" and "Outdoors" in c_tags:
                        aura += 1.8
                    elif ht == "Ice Wine" and "Food" in c_tags:
                        aura += 1.8
                    elif ht == "Outdoor Movie" and "Relax" in c_tags:
                        aura += 1.8
                    elif ht == "Bubly" and card.markers.get("_gave_energy"):
                        aura += 1.8
                auras.append(aura)

            # Fast greedy scoring on a safe sim copy + search verification of top subsets.
            if (
                self._evaluation_depth >= 1
                or game.stats is _get_shared_sim_stats()
                or len(player.played_today) < len(options) + 1
                or len(player.played_today) >= 11
            ):
                scored_simple = sorted(
                    range(len(options)),
                    key=lambda i: game.card_fun(player_index, options[i]) + auras[i],
                )
                return tuple(
                    i
                    for i in scored_simple
                    if game.card_fun(player_index, options[i]) + auras[i] < 2.75
                )

            base_sim = self._prepare_observable_game(game, player_index)
            sim_p0 = base_sim.players[player_index]
            if len(sim_p0.played_today) < len(options) + 1:
                return ()
            margins: list[tuple[float, int]] = []
            for idx in range(len(options)):
                sim_g = _hydrogen_copy_game(base_sim)
                sp = sim_g.players[player_index]
                sb = sp.played_today[-1]
                f_before = sum(sim_g.card_fun(player_index, pc) for pc in sp.played_today)
                tgt = sp.played_today[idx]
                sp.played_today.remove(tgt)
                sim_g._sync_played_today_tags(sp)
                sb.markers["energy_cubes"] = int(sb.markers.get("energy_cubes", 0)) + 1
                if type(sim_g) is _IRIDIUM_SIM_GAME_CLS_CACHED:
                    sim_g._recompute_all_flags()  # type: ignore[attr-defined]
                f_after = sum(sim_g.card_fun(player_index, pc) for pc in sp.played_today)
                net = (f_after - f_before) - auras[idx]
                margins.append((net, idx))
            margins.sort(reverse=True)
            pos_list = [idx for net, idx in margins if net > 0.15]
            cand_subsets: list[tuple[int, ...]] = [()]
            if pos_list:
                for k in range(max(1, len(pos_list) - 1), min(len(margins), len(pos_list) + 2) + 1):
                    sub = tuple(sorted(idx for _, idx in margins[:k]))
                    if sub not in cand_subsets:
                        cand_subsets.append(sub)
            # If Couch Tube is affordable in hand, explicitly test trashing all earlier cards (len==2!).
            if any(ht == "Couch Tube" for _, ht in affordable):
                all_prev = tuple(range(len(options)))
                if all_prev not in cand_subsets:
                    cand_subsets.append(all_prev)

            best_val = float("-inf")
            best_sub: tuple[int, ...] = tuple(sorted(pos_list))
            prev_depth = self._evaluation_depth
            self._evaluation_depth = 1
            try:
                for disc_tuple in cand_subsets:
                    sim = _hydrogen_copy_game(base_sim)
                    sim.rng = _clone_random(base_sim.rng)
                    sim_p = sim.players[player_index]
                    sim_src = sim_p.played_today[-1]
                    prev_cs = tuple(sim.cards_played_before(sim_p, sim_src))
                    if len(prev_cs) < len(options):
                        continue
                    try:
                        for idx in disc_tuple:
                            tgt = prev_cs[idx]
                            sim_p.played_today.remove(tgt)
                            sim.discard_card(tgt)
                        sim._sync_played_today_tags(sim_p)
                        sim_src.markers["energy_cubes"] = len(disc_tuple)
                        sim._recompute_all_flags()  # type: ignore[attr-defined]
                        for t_src in tuple(sim_p.tomorrow_cards):
                            t_src.effective_behavior.on_tomorrow_card_play(
                                sim, sim_p, t_src, sim_src
                            )
                        for p_src in tuple(sim_p.played_today):
                            p_src.effective_behavior.on_card_play(
                                sim, sim_p, p_src, sim_src
                            )
                        _, val = self._search_best_day_plan(
                            sim,
                            player_index,
                            beam_width=10,
                            max_plays=8,
                            allow_bed_now=True,
                            base_turns_offset=1,
                            root_skipped_override=sim_p0.skipped_turns,
                            start_extra_active=_card_allows_extra_plays(
                                sim, sim_p, sim_src
                            ),
                        )
                    except Exception:
                        continue
                    if val > best_val + 1e-9:
                        best_val = val
                        best_sub = disc_tuple
            finally:
                self._evaluation_depth = prev_depth
            return best_sub

        if last_played == "Scrabble":
            if (
                not game.suitcase
                or self._evaluation_depth >= 1
                or len(player.played_today) >= 9
                or game.stats is _get_shared_sim_stats()
                or len(player.hand) != len(options)
                or any(
                    hc.instance_id != opt.instance_id
                    for hc, opt in zip(player.hand, options)
                )
            ):
                return _HYDROGEN_EVAL_AI_SINGLETON.choose_cards_to_discard(
                    game, player_index, options
                )
            vals = [
                self._quick_hand_keep_score(
                    game,
                    player_index,
                    opt,
                    wanted_tags,
                    days_left=days_left,
                    has_eod_hand=has_eod_hand,
                    has_paddleboard=has_paddleboard,
                )
                for opt in options
            ]
            ranked = sorted(range(len(options)), key=lambda i: vals[i])
            max_trade = min(3, len(ranked), len(game.suitcase))
            base_sim = self._prepare_observable_game(game, player_index)
            sim_p0 = base_sim.players[player_index]
            best_val = float("-inf")
            best_sub: tuple[int, ...] = ()
            prev_depth = self._evaluation_depth
            self._evaluation_depth = 1
            try:
                for k in range(max_trade + 1):
                    disc_tuple = tuple(sorted(ranked[:k]))
                    sim = _hydrogen_copy_game(base_sim)
                    sim.rng = _clone_random(base_sim.rng)
                    sim_p = sim.players[player_index]
                    sim_src = sim_p.played_today[-1]
                    try:
                        if disc_tuple:
                            sim.discard_cards_from_hand(player_index, disc_tuple)
                            for _ in disc_tuple:
                                if not sim.suitcase:
                                    break
                                p_i = self._fast_v_pick_index(
                                    sim, player_index, tuple(sim.suitcase), days_left
                                )
                                picked = sim.suitcase.pop(p_i)
                                picked.markers.clear()
                                sim.give_card(player_index, picked)
                                sim.record_card_pick_or_draw(player_index, picked)
                                rf = _draw_refill_card(sim)
                                if rf is not None:
                                    sim.suitcase.insert(min(p_i, len(sim.suitcase)), rf)
                        for t_src in tuple(sim_p.tomorrow_cards):
                            t_src.effective_behavior.on_tomorrow_card_play(
                                sim, sim_p, t_src, sim_src
                            )
                        for p_src in tuple(sim_p.played_today):
                            p_src.effective_behavior.on_card_play(
                                sim, sim_p, p_src, sim_src
                            )
                        _, val = self._search_best_day_plan(
                            sim,
                            player_index,
                            beam_width=10,
                            max_plays=8,
                            allow_bed_now=True,
                            base_turns_offset=1,
                            root_skipped_override=sim_p0.skipped_turns,
                            start_extra_active=_card_allows_extra_plays(
                                sim, sim_p, sim_src
                            ),
                        )
                    except Exception:
                        continue
                    if val > best_val + 1e-9:
                        best_val = val
                        best_sub = disc_tuple
            finally:
                self._evaluation_depth = prev_depth
            return best_sub

        return super().choose_cards_to_discard(game, player_index, options)

    def choose_card_target(
        self,
        game: Game,
        player_index: int,
        options: Sequence[CardInstance],
    ) -> int:
        if (
            self._evaluation_depth >= 1
            or len(options) <= 1
            or game.stats is _get_shared_sim_stats()
            or len(game.players[player_index].played_today) >= 10
        ):
            return super().choose_card_target(game, player_index, options)

        player = game.players[player_index]
        last_played = (
            _effective_card_title(player.played_today[-1])
            if player.played_today
            else ""
        )
        if last_played != "Christmas Name Draw":
            return super().choose_card_target(game, player_index, options)

        # Group opponent cards by identical tag sets (asleep opponent preferred on ties).
        asleep_ids = {
            c.instance_id
            for idx, opp in enumerate(game.players)
            if idx != player_index and opp.asleep
            for c in opp.played_today
        }
        groups: dict[tuple[str, ...], list[int]] = {}
        for i, opt in enumerate(options):
            key = tuple(sorted(opt.tags))
            groups.setdefault(key, []).append(i)
        if len(groups) <= 1:
            grp = next(iter(groups.values()))
            asleep_cands = [i for i in grp if options[i].instance_id in asleep_ids]
            return self.rng.choice(asleep_cands or grp)

        base_sim = self._prepare_observable_game(game, player_index)
        sim_p0 = base_sim.players[player_index]
        best_val = float("-inf")
        best_indices: list[int] = []
        prev_depth = self._evaluation_depth
        self._evaluation_depth = 1
        try:
            for grp in groups.values():
                rep_idx = grp[0]
                rep_id = options[rep_idx].instance_id
                sim = _hydrogen_copy_game(base_sim)
                sim.rng = _clone_random(base_sim.rng)
                sim_p = sim.players[player_index]
                if not sim_p.played_today:
                    continue
                sim_src = sim_p.played_today[-1]
                sim_tgt = next(
                    (
                        oc
                        for oi, opp in enumerate(sim.players)
                        if oi != player_index
                        for oc in opp.played_today
                        if oc.instance_id == rep_id
                    ),
                    None,
                )
                if sim_tgt is None:
                    continue
                try:
                    sim_tgt.markers["energy_cube"] = True
                    sim_src.markers["target_card"] = sim_tgt
                    sim._has_card_ref = True  # type: ignore[attr-defined]
                    for t_src in tuple(sim_p.tomorrow_cards):
                        t_src.effective_behavior.on_tomorrow_card_play(
                            sim, sim_p, t_src, sim_src
                        )
                    for p_src in tuple(sim_p.played_today):
                        p_src.effective_behavior.on_card_play(
                            sim, sim_p, p_src, sim_src
                        )
                    _, val = self._search_best_day_plan(
                        sim,
                        player_index,
                        beam_width=10,
                        max_plays=8,
                        allow_bed_now=True,
                        base_turns_offset=1,
                        root_skipped_override=sim_p0.skipped_turns,
                        start_extra_active=_card_allows_extra_plays(
                            sim, sim_p, sim_src
                        ),
                    )
                except Exception:
                    continue
                if val > best_val + 1e-9:
                    best_val = val
                    best_indices = list(grp)
                elif abs(val - best_val) <= 1e-9:
                    best_indices.extend(grp)
        finally:
            self._evaluation_depth = prev_depth

        if not best_indices:
            return super().choose_card_target(game, player_index, options)
        asleep_cands = [
            i for i in best_indices if options[i].instance_id in asleep_ids
        ]
        return self.rng.choice(asleep_cands or best_indices)

    def choose_suitcase_target(
        self,
        game: Game,
        player_index: int,
        options: Sequence[CardInstance],
    ) -> int:
        if len(options) <= 1:
            return 0
        days_left = DAY_COUNT - game.day
        player = game.players[player_index]
        opp_wanted: dict[str, float] = {}
        awake_opps = 0
        for idx, opp in enumerate(game.players):
            if idx == player_index or opp.asleep:
                continue
            awake_opps += 1
            ow = _wanted_tags_for_player_public(opp)
            weight = 0.55 if opp.energy >= 2 else 0.28
            for t, w in ow.items():
                if w > 0.0:
                    opp_wanted[t] = opp_wanted.get(t, 0.0) + w * weight

        own_picker = any(
            (
                hc.definition.slug in _IRIDIUM_ACQUIRER_GAIN_BY_SLUG
                and game.energy_cost(player_index, hc) <= player.energy
            )
            for hc in player.hand
        )
        own_wanted = _wanted_tags_for_player_fast(player) if own_picker else {}

        def _take_risk(sc: CardInstance) -> tuple[float, int]:
            slug = sc.definition.slug
            w_day = _iridium_card_day_prior(slug, days_left) if not sc.markers else None
            eff_cost = sc.effective_cost
            eff_bf = float(sc.effective_base_fun)
            prof = _beryllium_build_profile(sc)
            base_des = (
                eff_bf
                + prof.immediate_fun_gain * 1.15
                - eff_cost * 0.85
                + prof.immediate_energy_gain * 1.30
                + min(prof.immediate_cards_gained, 3)
                * (1.0 if eff_cost <= 2 else 0.25)
            )
            if w_day is not None:
                base_des = 0.55 * base_des + 0.45 * w_day
            if eff_cost >= 7:
                base_des -= (eff_cost - 6) * 1.35
            sc_tags = sc.tags
            tag_pull = sum(opp_wanted.get(t, 0.0) for t in sc_tags)
            sweep_risk = (1.3 if "Food" in sc_tags else 0.0) + (
                0.9 if "Relax" in sc_tags else 0.0
            )
            if eff_cost <= 1 and eff_bf >= 1:
                sweep_risk += 0.9
            own_pen = 0.0
            if own_picker:
                own_pen = 1.1 + 0.5 * sum(own_wanted.get(t, 0.0) for t in sc_tags)
            total_risk = base_des + (tag_pull if awake_opps else 0.0) + sweep_risk + own_pen
            return (total_risk, -eff_cost)

        best_risk: tuple[float, int] | None = None
        best_indices: list[int] = [0]
        for i, sc in enumerate(options):
            rk = _take_risk(sc)
            if best_risk is None or (
                rk[0] < best_risk[0] - 1e-9
                or (abs(rk[0] - best_risk[0]) <= 1e-9 and rk[1] < best_risk[1])
            ):
                best_risk = rk
                best_indices = [i]
            elif abs(rk[0] - best_risk[0]) <= 1e-9 and rk[1] == best_risk[1]:
                best_indices.append(i)
        return self.rng.choice(best_indices)

    def _next_day_starter_prob(
        self,
        sim: Game,
        player_index: int,
        my_end_hand: int,
    ) -> float:
        """Calibrated starter probability from 19k empirical game snapshots."""
        players = sim.players
        starter = sim.starting_player
        my_pos = (player_index - starter) % 4
        pending_draws = self._draft_opp_pending_draws
        p_win = 1.0
        for idx in range(4):
            if idx == player_index:
                continue
            opp = players[idx]
            opp_pos = (idx - starter) % 4
            need_ge = my_end_hand if my_pos < opp_pos else my_end_hand + 1
            if need_ge <= 0:
                continue

            extra = pending_draws[idx] if pending_draws is not None else 0
            opp_eod_h = _projected_end_hand_size(sim, idx) + extra

            if opp.asleep:
                if opp_eod_h < need_ge:
                    return 0.0
                continue

            opp_h = len(opp.hand) + extra
            if opp_h <= 0:
                if opp_eod_h < need_ge:
                    return 0.0
                continue

            opp_e = opp.energy
            if opp_eod_h < need_ge:
                if opp_e <= 0 or need_ge - opp_eod_h > 2:
                    return 0.0
                p_beat = 0.08 if need_ge - opp_eod_h == 1 else 0.02
            else:
                if opp_e <= 0:
                    est_plays = min(float(opp_h), 0.05)
                elif opp_e <= 7:
                    est_plays = min(float(opp_h), 0.15 + opp_e * 0.48)
                else:
                    est_plays = min(float(opp_h), 0.25 + opp_e * 0.60)
                mu = opp_eod_h - est_plays
                diff = mu - (need_ge - 0.5)
                scale = 0.55 + 0.35 * min(float(opp_h), max(0.0, opp_e * 0.5))
                z = diff / scale
                if z >= 12.0:
                    p_beat = 1.0
                elif z <= -12.0:
                    p_beat = 0.0
                else:
                    p_beat = 1.0 / (1.0 + math.exp(-z))
            p_win *= p_beat
            if p_win < 0.02:
                return 0.0
        return p_win

    def _refine_with_next_day_rollout(
        self,
        base_sim: Game,
        player_index: int,
        best_by_action: dict[int | None, tuple[float, Game]],
        max_fast_val: float,
        *,
        turns_by_action: dict[int | None, int] | None = None,
        root_skipped_turns: int | None = None,
    ) -> tuple[list[int | None], float]:
        """Run CRN-locked Day d+1 play search with QMC Pick-1 and fixed Pick 2/3 pools."""
        is_d5 = base_sim.day == DAY_COUNT - 1
        thresh = 3.2 if is_d5 else 2.6
        contenders = [
            (act, f_val, term_sim)
            for act, (f_val, term_sim) in best_by_action.items()
            if f_val >= max_fast_val - thresh
        ]
        if len(contenders) <= 1:
            return [act for act, _, _ in contenders], max_fast_val

        configs = {
            (
                t_sim.players[player_index].energy,
                tuple(
                    opp.fun - t_sim.players[player_index].fun
                    for idx, opp in enumerate(t_sim.players)
                    if idx != player_index
                ),
                tuple(
                    sorted(
                        (c.title, _effective_card_title(c))
                        for c in t_sim.players[player_index].hand
                    )
                ),
                tuple(
                    (
                        c.title,
                        _effective_card_title(c),
                        c.markers.get("chosen_tag"),
                    )
                    for c in t_sim.players[player_index].played_today
                    if c.effective_behavior.has_tomorrow_action
                    or _effective_card_title(c)
                    in {
                        "Chuck a Frisbee",
                        "Scout Other Cottages",
                        "Cities and Knights",
                        "Nos Shirt",
                    }
                ),
                tuple(
                    (
                        c.title,
                        tuple(
                            sorted(
                                k
                                for k in c.markers
                                if k.startswith(("_puerto_rico", "_scout"))
                            )
                        ),
                    )
                    for c in t_sim.suitcase
                ),
                tuple(c.instance_id for c in _get_sim_known_trunk_top(t_sim)),
            )
            for _, _, t_sim in contenders
        }
        if len(configs) <= 1:
            best_acts = [
                act
                for act, f_val, _ in contenders
                if abs(f_val - max_fast_val) <= 1e-9
            ]
            return best_acts, max_fast_val

        r_skipped = (
            base_sim.players[player_index].skipped_turns
            if root_skipped_turns is None
            else root_skipped_turns
        )
        awake_opps = sum(
            1
            for idx, p in enumerate(base_sim.players)
            if idx != player_index and not p.asleep
        )

        # Build CRN permutations of base trunk and discard so picks never starve near reshuffles.
        draft_n = 3 if is_d5 else 2
        crn_rng = _clone_random(base_sim.rng)
        base_trunk_ids = [c.instance_id for c in base_sim.trunk]
        base_discard_ids = [c.instance_id for c in base_sim.discard]
        crn_trunk_orders: list[list[int]] = []
        crn_discard_orders: list[list[int]] = []
        for _ in range(draft_n):
            t_perm = base_trunk_ids.copy()
            crn_rng.shuffle(t_perm)
            crn_trunk_orders.append(t_perm)
            d_perm = base_discard_ids.copy()
            crn_rng.shuffle(d_perm)
            crn_discard_orders.append(d_perm)

        rollout_cache: dict[tuple, float] = {}
        best_blended = float("-inf")
        best_acts = []
        evaluated_acts: set[int | None] = set()

        contenders.sort(key=lambda item: item[1], reverse=True)
        next_days_left = max(0, DAY_COUNT - (base_sim.day + 1))
        roll_beam = 11 if is_d5 else 8
        roll_max_plays = 12 if is_d5 else 9
        blend_fast, blend_roll = (0.30, 0.70) if is_d5 else (0.50, 0.50)

        for act, f_val, term_sim in contenders[: (4 if is_d5 else 3)]:
            evaluated_acts.add(act)
            contender_turns = (
                turns_by_action.get(act, 0 if act is None else 1)
                if turns_by_action is not None
                else (0 if act is None else 1)
            )
            contender_first_bed = self._first_to_bed_value(
                term_sim,
                player_index,
                turns_from_root=contender_turns,
                root_skipped_turns=r_skipped,
            )
            my_end_h = _projected_end_hand_size(term_sim, player_index)
            p_win = self._next_day_starter_prob(term_sim, player_index, my_end_h)

            next_base = _hydrogen_copy_game(term_sim)
            gd_cnt = sum(
                1
                for c in next_base.players[player_index].played_today
                if _effective_card_title(c) == "Group Dinner"
            )
            scout_cnt = sum(
                1
                for c in next_base.players[player_index].played_today
                if _effective_card_title(c) == "Scout Other Cottages"
            )
            for p_i, p in enumerate(next_base.players):
                if not p.asleep:
                    next_base.go_to_bed(p_i)
            try:
                next_base.end_day()
            except Exception:
                blended = f_val
                if blended > best_blended + 1e-9:
                    best_blended = blended
                    best_acts = [act]
                elif abs(blended - best_blended) <= 1e-9:
                    best_acts.append(act)
                continue

            p_next_base = next_base.players[player_index]
            post_end_day_fun = float(p_next_base.fun)
            end_day_fun = (
                post_end_day_fun
                - 1.35 * gd_cnt
                - (0.45 * min(awake_opps, 3) if scout_cnt and awake_opps else 0.0)
                + (
                    self._rollout_awake_opp_adjustment(
                        term_sim, next_base, player_index, awake_opps
                    )
                    if awake_opps
                    else 0.0
                )
            )
            p_win_q = int(round(p_win * 10.0))
            base_cache_key = (
                p_next_base.energy,
                p_win_q,
                next_base._condition_deck[-1].title
                if (next_base.daily_conditions and next_base._condition_deck)
                else None,
                tuple(
                    (len(opp.hand), opp.skipped_turns, opp.fun - p_next_base.fun)
                    for idx, opp in enumerate(next_base.players)
                    if idx != player_index
                ),
                tuple(
                    sorted(
                        (c.title, _effective_card_title(c))
                        for c in p_next_base.hand
                    )
                ),
                tuple(
                    (
                        c.title,
                        _effective_card_title(c),
                        c.markers.get("chosen_tag"),
                    )
                    for c in p_next_base.tomorrow_cards
                ),
                tuple(c.title for c in next_base.suitcase),
                tuple(
                    c.instance_id for c in _get_sim_known_trunk_top(next_base)
                ),
            )
            delta_tomorrow = rollout_cache.get(base_cache_key)
            if delta_tomorrow is None:
                try:
                    next_base.day += 1
                    next_base.start_day()
                    delta_sum = 0.0
                    prev_depth = self._evaluation_depth
                    self._evaluation_depth = 1
                    try:
                        for s_idx in range(draft_n):
                            sim_s = _hydrogen_copy_game(next_base)
                            sim_s.rng = _clone_random(base_sim.rng)
                            pool_by_id = {
                                c.instance_id: c
                                for c in (*sim_s.trunk, *sim_s.discard)
                            }
                            t_ord = [
                                cid for cid in crn_trunk_orders[s_idx] if cid in pool_by_id
                            ]
                            t_set = set(t_ord)
                            d_ord = [
                                cid
                                for cid in crn_discard_orders[s_idx]
                                if cid in pool_by_id and cid not in t_set
                            ]
                            seen_ord = t_set | set(d_ord)
                            extra_ids = sorted(
                                cid for cid in pool_by_id if cid not in seen_ord
                            )
                            if extra_ids:
                                sim_s.rng.shuffle(extra_ids)
                            order_ids = t_ord + d_ord + extra_ids
                            # Reserve order_ids[:6] for Pick 1 refills and lock Pick 2/3 at fixed offsets [6:10], [10:14].
                            p1_refills = [pool_by_id[cid] for cid in order_ids[:6]]
                            cursor = 0
                            popped_ids: set[int] = set()

                            def _pop_trunk() -> CardInstance | None:
                                nonlocal cursor
                                if cursor >= len(p1_refills):
                                    return None
                                c = p1_refills[cursor]
                                cursor += 1
                                popped_ids.add(c.instance_id)
                                c_cl = _clone_card(c)
                                c_cl.markers.clear()
                                return c_cl

                            # Pick 1 from real surviving Suitcase weighted by stratified p_win QMC.
                            u_s = (s_idx + 0.5) / draft_n
                            if u_s < p_win:
                                opps_before = 0
                            elif p_win >= 0.999:
                                opps_before = 0
                            else:
                                frac = (u_s - p_win) / max(1e-6, 1.0 - p_win)
                                opps_before = 1 + int(min(2.999, frac * 3.0))

                            if sim_s.suitcase:
                                # Apply opponent picks before us in Round 1.
                                order_p = sim_s.player_order()
                                other_opps = [oi for oi in order_p if oi != player_index]
                                opp_picked_cnt = {oi: 0 for oi in other_opps}
                                for k_o in range(min(opps_before, len(other_opps))):
                                    if not sim_s.suitcase:
                                        break
                                    oi = other_opps[k_o]
                                    pick_o = _sim_opp_suitcase_pick_index(
                                        sim_s, oi, next_days_left
                                    )
                                    oc = sim_s.suitcase.pop(pick_o)
                                    oc.markers.clear()
                                    sim_s.give_card(oi, oc)
                                    opp_picked_cnt[oi] += 1
                                    rf = _pop_trunk()
                                    if rf is not None:
                                        sim_s.suitcase.insert(
                                            min(pick_o, len(sim_s.suitcase)), rf
                                        )
                                if sim_s.suitcase:
                                    pick1 = self._fast_v_pick_index(
                                        sim_s,
                                        player_index,
                                        tuple(sim_s.suitcase),
                                        next_days_left,
                                    )
                                    c1 = sim_s.suitcase.pop(pick1)
                                    c1.markers.clear()
                                    sim_s.give_card(player_index, c1)
                                    rf1 = _pop_trunk()
                                    if rf1 is not None:
                                        sim_s.suitcase.insert(
                                            min(pick1, len(sim_s.suitcase)), rf1
                                        )
                            else:
                                opp_picked_cnt = {
                                    oi: 0 for oi in range(4) if oi != player_index
                                }
                                pool1 = []
                                for _ in range(4):
                                    pc = _pop_trunk()
                                    if pc is not None:
                                        pool1.append(pc)
                                if pool1:
                                    p1_i = self._fast_v_pick_index(
                                        sim_s, player_index, tuple(pool1), next_days_left
                                    )
                                    sim_s.give_card(player_index, pool1[p1_i])

                            # Account for opponents' 3 morning picks so d+2 starter odds stay accurate.
                            for opp_i, opp_p in enumerate(sim_s.players):
                                if opp_i != player_index:
                                    already_got = opp_picked_cnt.get(opp_i, 0)
                                    for n_i, n_defn in enumerate(_NEUTRAL_DRAFT_DEFNS):
                                        if n_i >= already_got:
                                            opp_p.hand.append(
                                                CardInstance(
                                                    -910 - opp_i * 3 - n_i, n_defn
                                                )
                                            )

                            # Picks 2 and 3 from CRN-locked fixed offsets [6:10] and [10:14].
                            if len(order_ids) >= 14:
                                pool_slices = (order_ids[6:10], order_ids[10:14])
                            else:
                                rem_ids = [
                                    cid for cid in order_ids if cid not in popped_ids
                                ]
                                pool_slices = (rem_ids[:4], rem_ids[4:8])
                            for sl_ids in pool_slices:
                                pool_k = []
                                for cid in sl_ids:
                                    if cid in pool_by_id and cid not in popped_ids:
                                        c_cl = _clone_card(pool_by_id[cid])
                                        c_cl.markers.clear()
                                        pool_k.append(c_cl)
                                if not pool_k:
                                    break
                                pk_i = self._fast_v_pick_index(
                                    sim_s, player_index, tuple(pool_k), next_days_left
                                )
                                pk_card = pool_k[pk_i]
                                popped_ids.add(pk_card.instance_id)
                                sim_s.give_card(player_index, pk_card)

                            if popped_ids:
                                sim_s.trunk = [
                                    tc
                                    for tc in sim_s.trunk
                                    if tc.instance_id not in popped_ids
                                ]
                                sim_s.discard = [
                                    dc
                                    for dc in sim_s.discard
                                    if dc.instance_id not in popped_ids
                                ]

                            _, day2_total = self._search_best_day_plan(
                                sim_s,
                                player_index,
                                beam_width=roll_beam,
                                max_plays=roll_max_plays,
                                allow_bed_now=True,
                            )
                            delta_sum += (day2_total - post_end_day_fun) - 9.5
                    finally:
                        self._evaluation_depth = prev_depth
                    delta_tomorrow = delta_sum / draft_n
                    rollout_cache[base_cache_key] = delta_tomorrow
                except Exception:
                    delta_tomorrow = f_val - end_day_fun - contender_first_bed

            rollout_total = end_day_fun + contender_first_bed + delta_tomorrow
            blended = blend_fast * f_val + blend_roll * rollout_total
            best_by_action[act] = (blended, term_sim)
            if blended > best_blended + 1e-9:
                best_blended = blended
                best_acts = [act]
            elif abs(blended - best_blended) <= 1e-9:
                best_acts.append(act)

        shift = best_blended - max_fast_val
        for act, (old_val, t_sim) in list(best_by_action.items()):
            if act not in evaluated_acts:
                best_by_action[act] = (
                    min(old_val + shift, best_blended - 1e-6),
                    t_sim,
                )

        return best_acts, best_blended

    def _evaluate_tomorrow_and_reserve_fast(
        self,
        sim: Game,
        player_index: int,
        next_tomorrow_cards: Sequence[CardInstance],
        *,
        days_left: int,
        _pre_key: int | tuple | None = None,
        _pre_h_mset: int = -1,
    ) -> float:
        if not _IRIDIUM_WEIGHTS_LOADED:
            return OsmiumAI._evaluate_tomorrow_and_reserve_fast(
                self,
                sim,
                player_index,
                next_tomorrow_cards,
                days_left=days_left,
                _pre_key=_pre_key,
                _pre_h_mset=_pre_h_mset,
            )
        player = sim.players[player_index]
        hand = player.hand
        if not hand and not next_tomorrow_cards:
            return 0.0

        spec_by_slug = _IRIDIUM_SPEC_BY_SLUG
        if not spec_by_slug:
            _ensure_iridium_caches()
            spec_by_slug = _IRIDIUM_SPEC_BY_SLUG

        nh = len(hand)
        nt = len(next_tomorrow_cards)
        if _pre_key is not None:
            if nt == 0:
                tom_specs_pre: Sequence[_IridiumCardSpec] | None = None
            elif nt == 1:
                tom_specs_pre = (
                    spec_by_slug[next_tomorrow_cards[0].definition.slug],
                )
            else:
                tom_specs_pre = (
                    spec_by_slug[next_tomorrow_cards[0].definition.slug],
                    spec_by_slug[next_tomorrow_cards[1].definition.slug],
                )
            if nh >= 4 or nt >= 2:
                target_cache = self._large_reserve_eval_cache
                max_sz = (
                    _IRIDIUM_LARGE_RESERVE_CACHE_MAX
                    if target_cache is _IRIDIUM_LARGE_RESERVE_CACHE
                    else _OSMIUM_RESERVE_CACHE_MAX
                )
            else:
                target_cache = self._reserve_eval_cache
                max_sz = _OSMIUM_RESERVE_CACHE_MAX
            if nh == 0:
                sorted_specs_pre: Sequence[_IridiumCardSpec] = ()
            elif nh == 1:
                sorted_specs_pre = (spec_by_slug[hand[0].definition.slug],)
            elif nh == 2:
                s0 = spec_by_slug[hand[0].definition.slug]
                s1 = spec_by_slug[hand[1].definition.slug]
                sorted_specs_pre = (
                    (s0, s1) if s0.slug_rank <= s1.slug_rank else (s1, s0)
                )
            elif nh == 3:
                s0 = spec_by_slug[hand[0].definition.slug]
                s1 = spec_by_slug[hand[1].definition.slug]
                s2 = spec_by_slug[hand[2].definition.slug]
                if s0.slug_rank > s1.slug_rank:
                    s0, s1 = s1, s0
                if s1.slug_rank > s2.slug_rank:
                    s1, s2 = s2, s1
                    if s0.slug_rank > s1.slug_rank:
                        s0, r1_chk = s1, s0
                        s1 = r1_chk
                sorted_specs_pre = (s0, s1, s2)
            else:
                sorted_specs_pre = sorted(
                    (spec_by_slug[c_h.definition.slug] for c_h in hand),
                    key=_SLUG_RANK_GETTER,
                )
            val_pre = _iridium_reserve_score_plain_specs(
                sorted_specs_pre, tom_specs_pre, days_left
            )
            if len(target_cache) >= max_sz:
                target_cache.clear()
            target_cache[_pre_key] = val_pre
            return val_pre
        if player.character is None and nh <= 30 and 0 <= days_left <= 15:
            is_canon_sim = (
                type(sim) is _IRIDIUM_SIM_GAME_CLS_CACHED
                and sim._all_canonical_defs  # type: ignore[attr-defined]
            )
            plain_ok = True
            h_specs_built: Sequence[_IridiumCardSpec] | None = None
            hand_mset = 0
            small_packed = 0
            if nh == 0:
                h_specs_built = ()
            elif is_canon_sim and not sim._has_marked_hand:  # type: ignore[attr-defined]
                if nh <= 3:
                    rank_by_slug = _OSMIUM_RANK_BY_SLUG
                    if nh == 1:
                        small_packed = rank_by_slug[hand[0].definition.slug] << 13
                    elif nh == 2:
                        r0 = rank_by_slug[hand[0].definition.slug]
                        r1 = rank_by_slug[hand[1].definition.slug]
                        if r0 > r1:
                            r0, r1 = r1, r0
                        small_packed = (r0 << 13) | (r1 << 22)
                    else:
                        r0 = rank_by_slug[hand[0].definition.slug]
                        r1 = rank_by_slug[hand[1].definition.slug]
                        r2 = rank_by_slug[hand[2].definition.slug]
                        if r0 > r1:
                            r0, r1 = r1, r0
                        if r1 > r2:
                            r1, r2 = r2, r1
                            if r0 > r1:
                                r0, r1 = r1, r0
                        small_packed = (r0 << 13) | (r1 << 22) | (r2 << 31)
                else:
                    mset_by_slug = _OSMIUM_MSET_BIT_BY_SLUG
                    if nh == 4:
                        hand_mset = (
                            mset_by_slug[hand[0].definition.slug]
                            + mset_by_slug[hand[1].definition.slug]
                            + mset_by_slug[hand[2].definition.slug]
                            + mset_by_slug[hand[3].definition.slug]
                        )
                    else:
                        for c_h in hand:
                            hand_mset += mset_by_slug[c_h.definition.slug]
            else:
                tmp_specs: list[_IridiumCardSpec] = []
                for c_h in hand:
                    if c_h.markers:
                        plain_ok = False
                        break
                    d_h = c_h.definition
                    sp_h = spec_by_slug.get(d_h.slug)
                    if sp_h is None or sp_h.defn is not d_h:
                        plain_ok = False
                        break
                    hand_mset += sp_h.multiset_bit
                    tmp_specs.append(sp_h)
                if plain_ok and nh <= 3:
                    if nh == 1:
                        small_packed = tmp_specs[0].slug_rank << 13
                    elif nh == 2:
                        r0, r1 = tmp_specs[0].slug_rank, tmp_specs[1].slug_rank
                        if r0 > r1:
                            r0, r1 = r1, r0
                        small_packed = (r0 << 13) | (r1 << 22)
                    elif nh == 3:
                        r0, r1, r2 = (
                            tmp_specs[0].slug_rank,
                            tmp_specs[1].slug_rank,
                            tmp_specs[2].slug_rank,
                        )
                        if r0 > r1:
                            r0, r1 = r1, r0
                        if r1 > r2:
                            r1, r2 = r2, r1
                            if r0 > r1:
                                r0, r1 = r1, r0
                        small_packed = (r0 << 13) | (r1 << 22) | (r2 << 31)
                h_specs_built = tmp_specs

            tom_specs: Sequence[_IridiumCardSpec] | None = None
            if plain_ok and nt > 0:
                if nt == 1:
                    tc0 = next_tomorrow_cards[0]
                    tm0 = tc0.markers
                    if tm0 and ("_copied_definition" in tm0 or "chosen_tag" in tm0):
                        plain_ok = False
                    else:
                        d_t0 = tc0.definition
                        sp_t0 = (
                            spec_by_slug.get(d_t0.slug)
                            if is_canon_sim
                            else spec_by_slug.get(d_t0.slug)
                        )
                        if sp_t0 is None or (
                            not is_canon_sim and sp_t0.defn is not d_t0
                        ):
                            plain_ok = False
                        else:
                            tom_specs = (sp_t0,)
                else:
                    tmp_t: list[_IridiumCardSpec] = []
                    for tc_i in next_tomorrow_cards:
                        tmi = tc_i.markers
                        if tmi and ("_copied_definition" in tmi or "chosen_tag" in tmi):
                            plain_ok = False
                            break
                        d_ti = tc_i.definition
                        sp_ti = spec_by_slug.get(d_ti.slug)
                        if sp_ti is None or (
                            not is_canon_sim and sp_ti.defn is not d_ti
                        ):
                            plain_ok = False
                            break
                        tmp_t.append(sp_ti)
                    if plain_ok:
                        tom_specs = tmp_t

            if plain_ok:
                fast_key: int | tuple
                if nh <= 3 and nt <= 1:
                    tom_r = tom_specs[0].slug_rank if nt == 1 else 0  # type: ignore[index]
                    fast_key = days_left | (tom_r << 4) | small_packed
                elif nt == 0:
                    fast_key = days_left | hand_mset
                elif nt == 1:
                    fast_key = (
                        days_left
                        | 16
                        | (tom_specs[0].slug_rank << 5)  # type: ignore[index]
                        | hand_mset
                    )
                else:
                    if hand_mset == 0 and nh > 0:
                        mset_by_slug = _OSMIUM_MSET_BIT_BY_SLUG
                        for c_h in hand:
                            hand_mset += mset_by_slug[c_h.definition.slug]
                    fast_key = (
                        days_left,
                        hand_mset,
                        tuple(sp_t.slug_rank for sp_t in tom_specs),  # type: ignore[union-attr]
                    )

                if nh >= 4 or nt >= 2:
                    target_cache = self._large_reserve_eval_cache
                    max_sz = (
                        _IRIDIUM_LARGE_RESERVE_CACHE_MAX
                        if target_cache is _IRIDIUM_LARGE_RESERVE_CACHE
                        else _OSMIUM_RESERVE_CACHE_MAX
                    )
                    if target_cache is self._reserve_eval_cache and type(fast_key) is int:
                        fast_key = ("L", fast_key)
                else:
                    target_cache = self._reserve_eval_cache
                    max_sz = _OSMIUM_RESERVE_CACHE_MAX

                cached_fast = target_cache.get(fast_key)
                if cached_fast is not None:
                    return cached_fast

                if h_specs_built is None:
                    h_specs: Sequence[_IridiumCardSpec] = [
                        spec_by_slug[c_h.definition.slug] for c_h in hand
                    ]
                else:
                    h_specs = h_specs_built

                if nh <= 1:
                    sorted_specs: Sequence[_IridiumCardSpec] = h_specs
                elif nh == 2:
                    s0, s1 = h_specs[0], h_specs[1]
                    sorted_specs = (
                        (s0, s1) if s0.slug_rank <= s1.slug_rank else (s1, s0)
                    )
                elif nh == 3:
                    s0, s1, s2 = h_specs[0], h_specs[1], h_specs[2]
                    if s0.slug_rank > s1.slug_rank:
                        s0, s1 = s1, s0
                    if s1.slug_rank > s2.slug_rank:
                        s1, s2 = s2, s1
                        if s0.slug_rank > s1.slug_rank:
                            s0, r1_chk = s1, s0
                            s1 = r1_chk
                    sorted_specs = (s0, s1, s2)
                else:
                    sorted_specs = sorted(h_specs, key=_SLUG_RANK_GETTER)

                val_fast = _iridium_reserve_score_plain_specs(
                    sorted_specs, tom_specs, days_left
                )
                if len(target_cache) >= max_sz:
                    target_cache.clear()
                target_cache[fast_key] = val_fast
                return val_fast

        cache_key = self._canonical_reserve_cache_key(
            sim, player_index, next_tomorrow_cards, days_left
        )
        fallback_cache = self._reserve_eval_cache
        if cache_key is not None:
            cached = fallback_cache.get(cache_key)
            if cached is not None:
                return cached

        val = _iridium_reserve_score(
            sim, player_index, next_tomorrow_cards, days_left
        )
        zero_tag = (
            player.character.zero_fun_tag
            if player.character is not None
            else ""
        )
        if not (
            zero_tag
            and next_tomorrow_cards
            and any(
                tc.effective_behavior.tomorrow_all_tags
                for tc in next_tomorrow_cards
            )
        ):
            val += self._character_reserve_adjustment(player, days_left)
        if cache_key is not None:
            if len(fallback_cache) >= _OSMIUM_RESERVE_CACHE_MAX:
                fallback_cache.clear()
            fallback_cache[cache_key] = val
        return val


Iridium = IridiumAI
IridiumBrain = IridiumAI
IridiumbrainAI = IridiumAI

__all__ = [
    "Iridium",
    "IridiumAI",
    "IridiumBrain",
    "IridiumbrainAI",
]
