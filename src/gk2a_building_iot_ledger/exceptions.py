"""Typed domain exceptions for numeric boundary failures."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NumericBoundaryError(Exception):
    """Raised when a numeric input violates a documented algorithm boundary."""

    parameter: str
    constraint: str
    observed: float

    def __str__(self) -> str:
        """Return a structured, human-readable boundary message."""
        return f"{self.parameter} must satisfy {self.constraint}; observed {self.observed}"
