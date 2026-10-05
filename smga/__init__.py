"""SMGA corporate-risk modeling package."""

from .adapter import SMGAAdapter, SMGAConfig
from .data import GraphBatch

__all__ = ["GraphBatch", "SMGAAdapter", "SMGAConfig"]
