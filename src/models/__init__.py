"""Model implementations for zero-shot deepfake detection."""

from .base import BaseModel
from .df_arena import DFArenaModel
from .nes2net import Nes2NetModel
from .wavesp import WaveSPNetModel

__all__ = ["BaseModel", "DFArenaModel", "Nes2NetModel", "WaveSPNetModel"]
