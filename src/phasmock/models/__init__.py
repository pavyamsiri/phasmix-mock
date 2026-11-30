"""Public API for mock particle models and their sampling interfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from phasmock.backgrounds import ExponentialAction, GaussianComponent, GaussianMixture
from phasmock.catalogue import ParticleCatalogue
from phasmock.coordinates import ActionAngle, ActionCartesian, FrequencyAngle, ZVz
from phasmock.selection import BoxSelection, ConvertedSelection, MidplaneExtinction, Selection

from .alinder import Alinder, AlinderSpiral
from .frankel import ActionAngleTransforms, Frankel, FrequencyRelation, PowerLawRelation
from .grid import ModelGrid

if TYPE_CHECKING:
    from typing import Final

__all__: Final[list[str]] = [
    "ActionAngle",
    "ActionAngleTransforms",
    "ActionCartesian",
    "Alinder",
    "AlinderSpiral",
    "BoxSelection",
    "ConvertedSelection",
    "ExponentialAction",
    "Frankel",
    "FrequencyAngle",
    "FrequencyRelation",
    "GaussianComponent",
    "GaussianMixture",
    "MidplaneExtinction",
    "ModelGrid",
    "ParticleCatalogue",
    "PowerLawRelation",
    "Selection",
    "ZVz",
]
