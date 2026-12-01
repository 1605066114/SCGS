"""SCGS: geometry-driven X-ray scatter-field modeling with Gaussian splatting."""

from .model import SCGS
from .render import render

__all__ = ["SCGS", "render"]
