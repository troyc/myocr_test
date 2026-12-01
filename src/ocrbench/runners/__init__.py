"""Runner registry for ocrbench."""

from __future__ import annotations

from ocrbench.models import RunnerName
from ocrbench.runners.agy import AgyRunner
from ocrbench.runners.base import BaseRunner
from ocrbench.runners.claude import ClaudeRunner
from ocrbench.runners.omp import OmpRunner
from ocrbench.runners.pi import PiRunner

RUNNERS: dict[RunnerName, type[BaseRunner]] = {
    "pi": PiRunner,
    "omp": OmpRunner,
    "claude": ClaudeRunner,
    "agy": AgyRunner,
}


def get_runner(name: RunnerName) -> BaseRunner:
    """Instantiate a runner adapter by CLI name."""
    cls = RUNNERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown runner '{name}'. Valid runners: {', '.join(RUNNERS)}")
    return cls()
