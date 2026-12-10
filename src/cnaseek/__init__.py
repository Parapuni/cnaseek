"""Haplotype- and clone-specific CNA inference and 11-class event classification."""

from .config import CNASeekConfig, PRESET_NAMES, get_preset_config
from .pipeline import CNASeekInput, CNASeekPipeline, CNASeekResult

__version__ = "2.0.0a1"

__all__ = [
    "CNASeekConfig",
    "PRESET_NAMES",
    "get_preset_config",
    "CNASeekInput",
    "CNASeekPipeline",
    "CNASeekResult",
    "__version__",
]
