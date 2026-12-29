"""Watches a fit while it runs: how long, how far, and whether to stop (Monitor.m).

The fitting engine calls ``poll`` on every evaluation of the model. A few
times a second (PERIOD) that turns into a call to FCN with what is known so
far; FCN returns True to stop, and the fit then ends with FitCancelled
("raman:fit:cancelled"), nothing it found is kept.

INFO has Elapsed (s), Evaluations, Cost (the best sum of squares so far) and
Stage, a few words on what is being done ("start 2 of 5", ...). One monitor
can be handed to several fits in a row, so Elapsed runs across all of them.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Optional

from ..model import ModelError


class FitCancelled(ModelError):
    def __init__(self):
        super().__init__("raman:fit:cancelled", "Stopped by the user.")


class Monitor:
    def __init__(self, fcn: Optional[Callable[[dict], bool]] = None, *, period: float = 0.25):
        self.fcn = fcn
        self.period = period
        self.stage = ""
        self.evaluations = 0
        self.cost = math.inf
        self.stopped = False
        self._t0 = time.perf_counter()
        self._last = self._t0

    def elapsed(self) -> float:
        return time.perf_counter() - self._t0

    def reset(self, stage: Optional[str] = None) -> None:
        """A new piece of work: the best cost starts again."""
        if stage is not None:
            self.stage = str(stage)
        self.cost = math.inf

    def stop(self) -> None:
        """Ask the running fit to stop at its next evaluation."""
        self.stopped = True

    def poll(self, cost: float) -> None:
        """One evaluation done. Every PERIOD seconds, report; stop if asked to."""
        self.evaluations += 1
        if cost < self.cost:
            self.cost = cost
        if self.stopped:
            raise FitCancelled()
        now = time.perf_counter()
        if self.fcn is None or now - self._last < self.period:
            return
        self._last = now
        info = dict(Elapsed=now - self._t0, Evaluations=self.evaluations, Cost=self.cost,
                    Stage=self.stage)
        if self.fcn(info):
            self.stopped = True
            raise FitCancelled()
