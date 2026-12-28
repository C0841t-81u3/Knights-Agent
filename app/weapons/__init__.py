"""
Weapons package — exports the active weapon adapters.

The 8th weapon (NanoChat) was removed per project specification.
NanoChat's "cheap fast inference" role is handled directly by the
Qwen3-8B low-tier model in the OpenRouter client.
"""
from app.weapons.base import WeaponAdapter, WeaponResult
from app.weapons.agency import AgencyAdapter
from app.weapons.clawcode import ClawCodeAdapter
from app.weapons.impeccable import ImpeccableAdapter
from app.weapons.mirofish import MiroFishAdapter
from app.weapons.openviking import OpenVikingAdapter
from app.weapons.promptfoo import PromptFooAdapter

WEAPON_NAMES = [
    "agency",
    "clawcode",
    "impeccable",
    "mirofish",
    "openviking",
    "promptfoo",
]

__all__ = [
    "WeaponAdapter",
    "WeaponResult",
    "AgencyAdapter",
    "ClawCodeAdapter",
    "ImpeccableAdapter",
    "MiroFishAdapter",
    "OpenVikingAdapter",
    "PromptFooAdapter",
    "WEAPON_NAMES",
]
