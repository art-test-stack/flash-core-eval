"""flash_core_eval: fast, numerically faithful CORE evaluation for in-memory causal LMs."""

from .data import load_prepared
from .evaluator import FlashCoreEval
from .model import ModelAdapter

__all__ = ["FlashCoreEval", "ModelAdapter", "load_prepared"]
__version__ = "0.1.0b1"
