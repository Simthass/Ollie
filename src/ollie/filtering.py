"""Bounded per-label evidence for the live AI listener."""

from dataclasses import dataclass

import numpy as np

from .rules import Rule


@dataclass
class _Evidence:
    previous: float | None = None
    active: bool = False
    quiet: int = 0
    next_allowed: float = 0.0

    def observe(self, score: float, rule: Rule, now: float) -> float | None:
        """Return the qualifying peak or None, tracking every window even during cooldown."""
        # YAMNet outputs float32. Compare against the same precision at exact cutoffs.
        threshold = float(np.float32(rule.threshold)) or rule.threshold
        if rule.mode == "instant":
            return score if score >= threshold and now >= self.next_allowed else None

        previous, self.previous = self.previous, score
        if self.active:
            self.quiet = self.quiet + 1 if score < threshold / 2 else 0
            if self.quiet >= 2:
                self.active = False
                self.previous = None
                self.quiet = 0
            return None

        if now < self.next_allowed:
            # Do not carry a stale candidate across the end of a cooldown.
            self.previous = None
            return None
        if rule.mode == "strict":
            if previous is not None and min(previous, score) >= threshold:
                return max(previous, score)
            return None

        # A weaker adjacent window can confirm a transient, but never an isolated spike.
        if previous is None:
            return None
        peak = max(previous, score)
        mean = (previous + score) / 2
        if (
            peak >= threshold
            and min(previous, score) >= threshold / 2
            and mean >= 0.8 * threshold
        ):
            return peak
        return None


class AlertFilter:
    """Select one eligible sound per window. Only the winner starts a cooldown."""

    def __init__(self, settings: dict[int, Rule]):
        self.settings = settings
        self.state = {index: _Evidence() for index in settings}

    def reset_evidence(self) -> None:
        """Discard window history across capture gaps, preserving cooldown deadlines."""
        for index, state in self.state.items():
            self.state[index] = _Evidence(next_allowed=state.next_allowed)

    def process(self, scores: np.ndarray, now: float) -> tuple[int, float] | None:
        best = None
        for index, rule in self.settings.items():
            peak = self.state[index].observe(float(scores[index]), rule, now)
            if peak is not None and (best is None or peak > best[1]):
                best = index, peak
        if best is not None:
            winner, _ = best
            rule = self.settings[winner]
            state = self.state[winner]
            state.next_allowed = now + rule.cooldown
            state.active = rule.mode != "instant"
        return best
