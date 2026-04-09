"""
adapters.py — re-exports all weapon adapters for backward compatibility.

All weapons now live in their own dedicated files.
This module exists only as a convenience import shim.
"""
from app.weapons.clawcode import ClawCodeAdapter
from app.weapons.heretic import HereticAdapter
from app.weapons.impeccable import ImpeccableAdapter
from app.weapons.openviking import OpenVikingAdapter

__all__ = [
    "ClawCodeAdapter",
    "HereticAdapter",
    "ImpeccableAdapter",
    "OpenVikingAdapter",
]
