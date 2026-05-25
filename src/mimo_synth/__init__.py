"""MiMo-Synth: synthetic training-data pipeline powered by Xiaomi MiMo."""

from mimo_synth.client import MiMoClient
from mimo_synth.generator import Generator
from mimo_synth.verifier import Verifier
from mimo_synth.recipes import RECIPES

__all__ = ["MiMoClient", "Generator", "Verifier", "RECIPES"]
__version__ = "0.1.0"
