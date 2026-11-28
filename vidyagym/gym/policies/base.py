"""Shared policy types."""

from collections.abc import Callable
from typing import Any

Policy = Callable[[Any], Any]

