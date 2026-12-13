"""Two-hand trigger and smoke/log compositing for body substitution."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


EFFECT_SECONDS = 0.85
LOG_PATH = Path(__file__).resolve().parent / "assets" / "substitution_log.png"


def joined_hands_from_landmarks(
    hands, width: int, height: int, is_peace_sign: bool = False
) -> bool:
    """Recognize two hands with palms joined together."""
    if not hands or len(hands) < 2 or is_peace_sign:
        return False

    points = [np.array([(p.x * width, p.y * height) for p in hand])
              for hand in hands[:2] if len(hand) == 21]
    if len(points) != 2 or not all(np.isfinite(hand).all() for hand in points):
        return False

    palms = [hand[[0, 5, 9, 13, 17]].mean(axis=0) for hand in points]
    scale = [max(float(np.linalg.norm(hand[5] - hand[17])),
                 float(np.linalg.norm(hand[0] - hand[9]))) for hand in points]
    if min(scale) < 6.0 or max(scale) > min(scale) * 3.0:
        return False

    size = sum(scale) * 0.5
    directions = [hand[9] - hand[0] for hand in points]
    norms = [float(np.linalg.norm(direction)) for direction in directions]
    if min(norms) < 1e-6:
        return False
    axes = [direction / length for direction, length in zip(directions, norms)]
    alignment = float(np.dot(*axes))
    tips = [hand[[8, 12, 16, 20]] for hand in points]
    # Require extended fingers pointing away from the wrists on both hands.
    for hand, axis, palm_size in zip(points, axes, scale):
        if not fingers_extended(hand, axis, palm_size):
            return False
    fingertips = [tip.mean(axis=0) for tip in tips]
    palm_dist = float(np.linalg.norm(palms[0] - palms[1]))
    tip_dist = float(np.linalg.norm(fingertips[0] - fingertips[1]))

    # Both palms must be joined together:
    # 1. Palms touching or very close: palm_dist < size * 1.15
    # 2. Fingertips touching or very close: tip_dist < size * 1.25
    # 3. Both hands oriented in the same general direction: alignment > 0.65
    if (
        alignment > 0.65
        and palm_dist < size * 1.15
        and tip_dist < size * 1.25
    ):
        return True

    return False


def fingers_extended(points: np.ndarray, axis: np.ndarray, palm_size: float) -> bool:
    fingers = points[[8, 12, 16, 20]] - points[[5, 9, 13, 17]]
    return np.count_nonzero(fingers @ axis > 0.30 * palm_size) >= 3


class JoinTracker:
    """Recognize palms that merge into one detected hand when they touch.

    MediaPipe often reports a single hand once two palms are pressed together.
    This remembers two upright hands coming close, then accepts the one hand left
    in the space between them.
    """

    MEMORY_SECONDS = 0.7   # how long the two approaching hands are remembered
    HOLD_SECONDS = 0.12    # how long the merged hand must stay there

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.pair: tuple[float, np.ndarray, float] | None = None
        self.merged_since: float | None = None

    @staticmethod
    def _measure(hand, width: int, height: int):
        points = np.array([(p.x * width, p.y * height) for p in hand], dtype=np.float64)
        if points.shape != (21, 2) or not np.isfinite(points).all():
            return None
        size = max(float(np.linalg.norm(points[5] - points[17])),
                   float(np.linalg.norm(points[0] - points[9])))
        if size < 6.0:
            return None
        direction = points[9] - points[0]
        length = np.linalg.norm(direction)
        if length < 1e-6 or not fingers_extended(points, direction / length, size):
            return None
        return points[[0, 5, 9, 13, 17]].mean(axis=0), size, direction / size

    def update(self, hands, width: int, height: int, now: float) -> bool:
        measured = [m for m in (self._measure(hand, width, height) for hand in hands or []) if m]
        if len(measured) >= 2:
            (center_a, size_a, up_a), (center_b, size_b, up_b) = measured[:2]
            size = (size_a + size_b) * 0.5
            close = float(np.linalg.norm(center_a - center_b)) < size * 2.4
            similar = max(size_a, size_b) < min(size_a, size_b) * 2.0
            # Image y grows downwards, so fingers pointing up have a negative y.
            upright = up_a[1] < -0.35 and up_b[1] < -0.35
            self.pair = (now, (center_a + center_b) * 0.5, size) if close and similar and upright else None
            self.merged_since = None
            return False

        if self.pair is None or now - self.pair[0] > self.MEMORY_SECONDS:
            self.reset()
            return False
        if len(measured) != 1:
            self.merged_since = None
            return False

        _, middle, size = self.pair
        center, _, up = measured[0]
        if float(np.linalg.norm(center - middle)) > size * 0.75 or up[1] > -0.35:
            self.merged_since = None
            return False
        if self.merged_since is None:
            self.merged_since = now
        return now - self.merged_since >= self.HOLD_SECONDS


def substitution_anchor(mask: np.ndarray) -> tuple[int, int, int]:
    """Place the log at the person's torso instead of at a fixed screen spot."""
    height, width = mask.shape
    binary = (mask > 0.45).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return width // 2, height // 2, int(height * 0.57)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[largest]
    size = int(np.clip(h * 0.58, height * 0.24, height * 0.70))
    center_x = int(np.clip(x + w * 0.5, size // 3, width - size // 3))
    center_y = int(np.clip(y + h * 0.52, size // 3, height - size // 3))
    return center_x, center_y, size


def load_log() -> np.ndarray:
    sprite = cv2.imread(str(LOG_PATH), cv2.IMREAD_UNCHANGED)
    if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4:
        raise RuntimeError(f"Substitution log sprite not available: {LOG_PATH}")
    return sprite


def overlay_log(
    frame: np.ndarray,
    sprite: np.ndarray,
    anchor: tuple[int, int, int],
    cache: dict[int, np.ndarray] | None = None,
) -> None:
    center_x, center_y, target_size = anchor
    target_size = max(16, target_size)
    if cache is not None and target_size in cache:
        resized = cache[target_size]
    else:
        resized = cv2.resize(sprite, (target_size, target_size), interpolation=cv2.INTER_AREA)
        if cache is not None:
            cache[target_size] = resized

    top = center_y - target_size // 2
    left = center_x - target_size // 2
    f_h, f_w = frame.shape[:2]

    src_top = max(0, -top)
    src_left = max(0, -left)
    dst_top = max(0, top)
    dst_left = max(0, left)
    copy_h = min(target_size - src_top, f_h - dst_top)
    copy_w = min(target_size - src_left, f_w - dst_left)
    if copy_h <= 0 or copy_w <= 0:
        return

    src_slice = np.s_[src_top : src_top + copy_h, src_left : src_left + copy_w]
    dst_slice = np.s_[dst_top : dst_top + copy_h, dst_left : dst_left + copy_w]
    patch = resized[src_slice]
    alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0)
    bgr = patch[:, :, :3].astype(np.float32)
    current = frame[dst_slice].astype(np.float32)
    frame[dst_slice] = np.clip(bgr * alpha + current * (1.0 - alpha), 0, 255).astype(np.uint8)


def landed_log_anchor(anchor: tuple[int, int, int], frame_height: int) -> tuple[int, int, int]:
    center_x, center_y, size = anchor
    floor_y = max(center_y, int(frame_height - size * 0.55))
    return center_x, floor_y, size


def falling_log_anchor(
    anchor: tuple[int, int, int],
    frame_height: int,
    age: float,
) -> tuple[int, int, int]:
    center_x, start_y, size = anchor
    landed_x, target_y, _ = landed_log_anchor(anchor, frame_height)
    fall_duration = 0.8
    if age <= 0.1:
        progress = 0.0
    else:
        t = min(1.0, (age - 0.1) / (fall_duration - 0.1))
        progress = t * t * 0.95
    y = int(start_y + (target_y - start_y) * progress)
    return center_x, y, size


def render_smoke(
    frame: np.ndarray,
    anchor: tuple[int, int, int],
    progress: float,
) -> None:
    center_x, center_y, size = anchor
    height, width = frame.shape[:2]
    expansion = math.sin(min(1.0, progress * 1.6) * math.pi * 0.5)
    fade = max(0.0, 1.0 - progress) ** 1.3
    if fade <= 0.01:
        return

    base_radius = int(size * 0.38 * (0.55 + 0.95 * expansion))

    puffs = (
        (0.0,  0.05, 1.05),
        (-0.35, -0.15, 0.78),
        ( 0.35, -0.15, 0.78),
        (-0.55,  0.15, 0.65),
        ( 0.55,  0.15, 0.65),
        (-0.25,  0.35, 0.85),
        ( 0.25,  0.35, 0.85),
        ( 0.0,  -0.35, 0.60),
    )
    sigma = size * 0.08
    circles = [
        (int(center_x + ox * size * (0.8 + 0.4 * expansion)),
         int(center_y + oy * size * (0.8 + 0.4 * expansion)),
         int(base_radius * scale))
        for ox, oy, scale in puffs
    ]
    padding = math.ceil(4 * sigma)
    left = max(0, min(x - radius for x, _, radius in circles) - padding)
    right = min(width, max(x + radius for x, _, radius in circles) + padding + 1)
    top = max(0, min(y - radius for _, y, radius in circles) - padding)
    bottom = min(height, max(y + radius for _, y, radius in circles) + padding + 1)
    if right <= left or bottom <= top:
        return
    smoke_canvas = np.zeros((bottom - top, right - left), dtype=np.float32)
    for x, y, radius in circles:
        if radius > 2:
            cv2.circle(smoke_canvas, (x - left, y - top), radius, 1.0, -1)

    smoke_canvas = cv2.GaussianBlur(smoke_canvas, (0, 0), sigmaX=sigma, sigmaY=sigma)
    smoke_mask = np.clip(smoke_canvas * fade * 1.15, 0.0, 0.95)[:, :, None]
    region = frame[top:bottom, left:right]

    smoke_color = np.array([238, 242, 246], dtype=np.float32)
    region[:] = np.clip(
        region.astype(np.float32) * (1.0 - smoke_mask) + smoke_color * smoke_mask,
        0, 255,
    ).astype(np.uint8)


def render_substitution(
    frame: np.ndarray,
    background: np.ndarray,
    mask: np.ndarray,
    sprite: np.ndarray,
    anchor: tuple[int, int, int] | None,
    elapsed_seconds: float,
    cache: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    progress = min(1.0, elapsed_seconds / EFFECT_SECONDS)

    # 1. Ninja dissolves/vanishes
    ninja_visibility = max(0.0, 1.0 - (progress / 0.18))
    if ninja_visibility > 0:
        alpha = (mask * ninja_visibility)[:, :, None]
        output = (frame.astype(np.float32) * alpha +
                  background.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    else:
        output = background.copy()

    # 2. Substitution Log and smoke
    if anchor is not None:
        height = frame.shape[0]
        if elapsed_seconds >= EFFECT_SECONDS:
            current_anchor = landed_log_anchor(anchor, height)
        else:
            current_anchor = falling_log_anchor(anchor, height, elapsed_seconds)
        overlay_log(output, sprite, current_anchor, cache=cache)

        if elapsed_seconds < EFFECT_SECONDS:
            render_smoke(output, anchor, progress)

    return output
