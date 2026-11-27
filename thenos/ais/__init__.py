"""Built-in player policies and their shared interface."""

from thenos.ais.argonbrain import ArgonBrain, ArgonbrainAI
from thenos.ais.beryllium import (
    Beryllium,
    BerylliumAI,
    BerylliumBrain,
    BerylliumbrainAI,
)
from thenos.ais.carbon import (
    Carbon,
    CarbonAI,
    CarbonBrain,
    CarbonbrainAI,
)
from thenos.ais.greedy import GreedyAI
from thenos.ais.galaxybrain import GalaxybrainAI
from thenos.ais.hydrogen import (
    Hydrogen,
    HydrogenAI,
    HydrogenBrain,
    HydrogenbrainAI,
)
from thenos.ais.interface import PlayerAI
from thenos.ais.iridium import (
    Iridium,
    IridiumAI,
    IridiumBrain,
    IridiumbrainAI,
)
from thenos.ais.osmium import (
    Osmium,
    OsmiumAI,
    OsmiumBrain,
    OsmiumbrainAI,
)
from thenos.ais.planner import PlannerAI
from thenos.ais.random_ai import RandomAI

__all__ = [
    "ArgonBrain",
    "ArgonbrainAI",
    "Beryllium",
    "BerylliumAI",
    "BerylliumBrain",
    "BerylliumbrainAI",
    "Carbon",
    "CarbonAI",
    "CarbonBrain",
    "CarbonbrainAI",
    "GreedyAI",
    "GalaxybrainAI",
    "Hydrogen",
    "HydrogenAI",
    "HydrogenBrain",
    "HydrogenbrainAI",
    "Iridium",
    "IridiumAI",
    "IridiumBrain",
    "IridiumbrainAI",
    "Osmium",
    "OsmiumAI",
    "OsmiumBrain",
    "OsmiumbrainAI",
    "PlannerAI",
    "PlayerAI",
    "RandomAI",
]
