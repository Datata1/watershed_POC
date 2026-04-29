"""Playing-field segmentation for handball courts.

Unlike soccer (single grass color), handball courts have a main play area
and a differently-colored goal area. We segment via dominant-hue clustering
in HSV and let the user override the hue range if needed.
"""

from __future__ import annotations

import cv2
import numpy as np


def court_mask_hsv(
    image_bgr: np.ndarray,
    hue_ranges: list[tuple[int, int]] | None = None,
    sat_min: int = 30,
    val_min: int = 30,
    close_radius: int = 15,
    crop_top_frac: float = 0.0,
    return_raw: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Segment the court area by combining one or more HSV hue ranges.

    Args:
        image_bgr: input frame BGR.
        hue_ranges: list of (h_lo, h_hi) in OpenCV hue space [0, 179].
            If None, attempts a coarse auto-pick from the dominant hue.
        sat_min, val_min: lower bounds on saturation and value.
        close_radius: morphological closing radius to fill line gaps and
            small player holes.
        crop_top_frac: force the top fraction of the image to be excluded
            from the mask (useful to suppress crowd / advertising boards).

    Returns:
        binary uint8 mask (0/255), same H x W as the input.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    if hue_ranges is None:
        hue_ranges = _auto_hue_ranges(hsv[..., 0])

    masks = []
    for h_lo, h_hi in hue_ranges:
        lower = np.array([h_lo, sat_min, val_min], dtype=np.uint8)
        upper = np.array([h_hi, 255, 255], dtype=np.uint8)
        masks.append(cv2.inRange(hsv, lower, upper))
    mask = masks[0]
    for m in masks[1:]:
        mask = cv2.bitwise_or(mask, m)

    if crop_top_frac > 0:
        cutoff = int(mask.shape[0] * crop_top_frac)
        mask[:cutoff] = 0

    raw = mask.copy()

    if close_radius > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * close_radius + 1, 2 * close_radius + 1)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    # keep only the largest connected component
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    if return_raw:
        return mask, raw
    return mask


def _auto_hue_ranges(hue_channel: np.ndarray) -> list[tuple[int, int]]:
    """Pick the two strongest hue peaks from the histogram."""
    hist = cv2.calcHist([hue_channel], [0], None, [180], [0, 180]).flatten()
    peaks_sorted = np.argsort(hist)[::-1]
    picked: list[int] = []
    for h in peaks_sorted:
        if all(abs(int(h) - p) > 10 for p in picked):
            picked.append(int(h))
        if len(picked) == 2:
            break
    return [(max(0, p - 12), min(179, p + 12)) for p in picked]
