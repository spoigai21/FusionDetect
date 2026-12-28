"""Seeded, reproducible failure scenarios over a frame sequence."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol

from fusiondetect.data.frames import MultiSensorFrame
from fusiondetect.faults.injectors import FaultEvent, apply_fault


class FrameSource(Protocol):
    def frame(self, frame_index: int) -> MultiSensorFrame: ...
    def __len__(self) -> int: ...


@dataclass
class Scenario:
    """A named list of fault events. ``seed`` fixes every random draw the faults make."""

    name: str
    events: list[FaultEvent] = field(default_factory=list)
    seed: int = 0

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "seed": self.seed, "events": [asdict(e) for e in self.events]})

    @classmethod
    def from_json(cls, s: str) -> Scenario:
        d = json.loads(s)
        return cls(d["name"], [FaultEvent(**e) for e in d["events"]], d["seed"])

    def apply(self, source: FrameSource, frame_index: int) -> MultiSensorFrame:
        clean = source.frame(frame_index)
        frame = clean

        def history(k: int) -> MultiSensorFrame:
            return source.frame(max(0, frame_index - k))

        for ev in self.events:
            if ev.active(frame_index):
                frame = apply_fault(ev.kind, frame, ev.severity, self.seed, history)
        return frame

    def run(self, source: FrameSource, frames: Sequence[int] | None = None) -> Iterator[MultiSensorFrame]:
        for i in frames if frames is not None else range(len(source)):
            yield self.apply(source, i)


def steady(kind: str | None, num_frames: int, severity: float = 0.7, seed: int = 0) -> Scenario:
    """A fault present for the whole sequence (or none, for the healthy baseline)."""
    if kind is None:
        return Scenario("healthy", [], seed)
    return Scenario(kind, [FaultEvent(kind, 0, num_frames, severity)], seed)


def outage(kind: str, onset: int, duration: int, severity: float = 0.9, seed: int = 0) -> Scenario:
    """Sensor fails at ``onset`` and comes back after ``duration`` frames: for recovery timing."""
    return Scenario(f"{kind}@{onset}+{duration}", [FaultEvent(kind, onset, duration, severity)], seed)
