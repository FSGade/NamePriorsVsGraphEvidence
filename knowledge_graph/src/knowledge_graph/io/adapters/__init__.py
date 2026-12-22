"""Graph foundation model and KGE dataset adapters."""

from .pykeen import PyKEENAdapter, PyKEENDataset
from .ultra import ULTRAAdapter

__all__ = ["PyKEENAdapter", "PyKEENDataset", "ULTRAAdapter"]
