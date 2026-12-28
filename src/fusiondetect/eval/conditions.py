"""Picklable scene -> Scenario factories (evaluation runs scenes in worker processes)."""

from __future__ import annotations

from dataclasses import dataclass

from fusiondetect.faults import FaultEvent, Scenario


@dataclass(frozen=True)
class Steady:
    """The listed faults active for the whole sequence. ``()`` is the healthy baseline."""

    kinds: tuple[str, ...] = ()
    severity: float = 0.7
    seed: int = 0

    @property
    def name(self) -> str:
        return "+".join(self.kinds) if self.kinds else "healthy"

    def __call__(self, scene) -> Scenario:
        return Scenario(self.name, [FaultEvent(k, 0, len(scene), self.severity) for k in self.kinds],
                        self.seed * 1_000_003 + scene.seed)


@dataclass(frozen=True)
class Outage:
    """One fault from ``onset`` for ``duration`` frames, then the sensor returns."""

    kind: str
    onset: int
    duration: int
    severity: float = 0.9
    seed: int = 0

    @property
    def name(self) -> str:
        return f"{self.kind}@{self.onset}+{self.duration}"

    def __call__(self, scene) -> Scenario:
        return Scenario(self.name, [FaultEvent(self.kind, self.onset, self.duration, self.severity)],
                        self.seed * 1_000_003 + scene.seed)


@dataclass(frozen=True)
class Flicker:
    """An intermittent fault (loose connector): failed on every other frame from ``onset``."""

    kind: str
    onset: int
    duration: int
    severity: float = 0.9
    seed: int = 0

    @property
    def name(self) -> str:
        return f"{self.kind}~flicker@{self.onset}+{self.duration}"

    def __call__(self, scene) -> Scenario:
        events = [FaultEvent(self.kind, t, 1, self.severity)
                  for t in range(self.onset, self.onset + self.duration, 2)]
        return Scenario(self.name, events, self.seed * 1_000_003 + scene.seed)
