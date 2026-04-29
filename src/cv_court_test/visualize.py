"""Visualisation helpers for debugging the pipeline."""

from __future__ import annotations

import cv2
import numpy as np

from .classification import Ellipse, StraightLine


def overlay_classification(
    base_bgr: np.ndarray,
    lines: list[StraightLine],
    ellipses: list[Ellipse],
) -> np.ndarray:
    """Draw fitted straight lines (white) and ellipses (yellow) on the input.

    Lines are drawn over the extent of their supporting points (no
    extrapolation) so it is obvious which segments were actually detected.
    Underlying region pixels are tinted lightly for context.
    """
    out = base_bgr.copy()

    for line in lines:
        # tint the supporting points
        for x, y in line.pts.astype(int):
            out[y, x] = (180, 180, 180)
        # draw the fit only across the point span
        proj = (line.pts - line.point) @ line.direction
        a = (line.point + proj.min() * line.direction).astype(int)
        b = (line.point + proj.max() * line.direction).astype(int)
        cv2.line(out, tuple(a), tuple(b), (0, 255, 0), 2)

    for e in ellipses:
        for x, y in e.pts.astype(int):
            out[y, x] = (0, 200, 200)
        cv2.ellipse(
            out,
            (int(e.center[0]), int(e.center[1])),
            (int(e.axes[0] / 2), int(e.axes[1] / 2)),
            e.angle, 0, 360, (0, 255, 255), 2,
        )

    return out


def colorize_mask(mask: np.ndarray, base_bgr: np.ndarray, color=(0, 255, 0), alpha=0.5):
    """Overlay a binary mask on a BGR image."""
    overlay = base_bgr.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(base_bgr, 1 - alpha, overlay, alpha, 0)
