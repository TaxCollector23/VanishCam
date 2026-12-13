"""Closed-fist reappearance gesture shared by VanishCam's effect modes."""

from __future__ import annotations

import math


def start_reappearance(state, effect: str, now: float) -> bool:
    """Select the matching return animation from the vanished state."""
    if state.phase != "vanished":
        return False
    if effect == "goku":
        state.phase = "goku_reappearing"
    elif effect == "naruto":
        state.phase = "naruto_reappearing"
    else:
        state.phase = "reappearing"
    state.vanish_started = now
    return True


def matching_reappearance_effect(last_effect: str, observed_effect: str | None) -> str | None:
    """Accept only the gesture that started the current disappearance."""
    if last_effect in ("normal", "naruto", "goku") and observed_effect == last_effect:
        return last_effect
    return None


class GestureHold:
    """Require a gesture to persist across fresh recognizer results."""

    def __init__(self, hold_seconds: float = 0.3, max_gap: float = 0.45) -> None:
        if hold_seconds <= 0 or max_gap <= 0:
            raise ValueError("hold_seconds and max_gap must be positive")
        self.hold_seconds = hold_seconds
        self.max_gap = max_gap
        self.reset()

    def reset(self) -> None:
        self.started_at: float | None = None
        self.last_seen_at: float | None = None

    def update(self, active: bool, now: float) -> bool:
        """Return True once after a stable gesture, allowing short inference gaps."""
        if not math.isfinite(now):
            self.reset()
            return False
        if not active:
            if self.last_seen_at is None or now - self.last_seen_at > self.max_gap:
                self.reset()
            return False
        if (
            self.started_at is None
            or self.last_seen_at is None
            or now < self.last_seen_at
            or now - self.last_seen_at > self.max_gap
        ):
            self.started_at = now
        self.last_seen_at = now
        if now - self.started_at >= self.hold_seconds:
            self.reset()
            return True
        return False


def _xy(point) -> tuple[float, float]:
    if hasattr(point, "x") and hasattr(point, "y"):
        return float(point.x), float(point.y)
    return float(point[0]), float(point[1])


def closed_fist_score(hand) -> float:
    """Return a landmark-based closed-fist score in [0, 1].

    The test uses all four curled fingers and a thumb tucked against the palm.
    Distances are relative to hand size, so the thresholds do not depend on
    image resolution or camera distance.
    """
    try:
        if len(hand) != 21:
            return 0.0
        points = [_xy(point) for point in hand]
    except (TypeError, ValueError, IndexError, OverflowError):
        return 0.0
    if not all(math.isfinite(value) for point in points for value in point):
        return 0.0

    distance = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])
    wrist = points[0]
    scale = distance(wrist, points[9])
    if scale < 1e-4:
        return 0.0

    palm = tuple(
        sum(points[index][axis] for index in (0, 5, 9, 13, 17)) / 5.0
        for axis in (0, 1)
    )
    folded = 0
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        tip_is_curled = distance(points[tip], wrist) <= distance(points[pip], wrist) * 1.08
        tip_is_near_palm = distance(points[tip], palm) <= scale * 1.35
        if tip_is_curled and tip_is_near_palm and distance(points[mcp], wrist) > scale * 0.2:
            folded += 1

    thumb_tip = points[4]
    thumb_tucked = (
        distance(thumb_tip, palm) <= scale * 1.25
        and min(distance(thumb_tip, points[index]) for index in (5, 6, 9)) <= scale * 1.05
    )
    return (folded + int(thumb_tucked)) / 5.0


class ClosedFistHold:
    """Require one stable closed fist to be held before firing once."""

    def __init__(
        self,
        hold_seconds: float = 0.5,
        max_drift: float = 0.055,
        max_gap: float = 0.25,
        min_score: float = 0.95,
    ) -> None:
        if hold_seconds <= 0 or max_drift <= 0 or max_gap <= 0:
            raise ValueError("hold_seconds, max_drift, and max_gap must be positive")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        self.hold_seconds = hold_seconds
        self.max_drift = max_drift
        self.max_gap = max_gap
        self.min_score = min_score
        self.reset()

    def reset(self) -> None:
        self.started_at: float | None = None
        self.last_seen_at: float | None = None
        self.anchor: tuple[float, float] | None = None

    def update(self, hands, now: float) -> bool:
        """Return True once after a stable fist; invalid/missing hands reset it."""
        try:
            if len(hands) != 1 or closed_fist_score(hands[0]) < self.min_score:
                self.reset()
                return False
            anchor = _xy(hands[0][0])
        except (TypeError, ValueError, IndexError, OverflowError):
            self.reset()
            return False
        if not math.isfinite(now) or not all(math.isfinite(value) for value in anchor):
            self.reset()
            return False

        if (
            self.started_at is None
            or self.last_seen_at is None
            or now - self.last_seen_at > self.max_gap
            or self.anchor is None
            or math.hypot(anchor[0] - self.anchor[0], anchor[1] - self.anchor[1]) > self.max_drift
        ):
            self.started_at = now

        self.anchor = anchor
        self.last_seen_at = now
        if now - self.started_at >= self.hold_seconds:
            self.reset()
            return True
        return False


class GestureRelease:
    """Block repeat actions until the triggering pose has been released."""

    def __init__(self) -> None:
        self.effect: str | None = None
        self.released_at: float | None = None

    def lock(self, effect: str) -> None:
        self.effect = effect
        self.released_at = None

    def update(self, active_effect: str | None, now: float) -> bool:
        if self.effect is None:
            return True
        if active_effect == self.effect:
            self.released_at = None
            return False
        if self.released_at is None or now - self.released_at > 0.35:
            self.released_at = now
        if now - self.released_at < 0.075:
            return False
        self.effect = None
        return True
