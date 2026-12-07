"""Python clients for Tensorust APIs.

- :class:`tensorust.Router`: per-request model routing (20% of measured savings) and the grounding
  (hallucination) check, https://router.tensorust.com.
- :class:`tensorust.KYB`: business screen against US restricted lists, OFAC, owned affiliates and the
  public-records control record, https://shop.tensorust.com/providers.

Standard library only.
"""
from __future__ import annotations

from ._http import VERSION as __version__
from ._http import TensorustError
from .kyb import KYB, screen
from .router import Router, check_grounding

__all__ = ["KYB", "Router", "TensorustError", "__version__", "check_grounding", "screen"]
