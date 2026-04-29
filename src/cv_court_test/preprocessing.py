"""Top-Hat based preprocessing to enhance white line markings."""

from __future__ import annotations

import cv2
import numpy as np


def top_hat_min_rgb(image_bgr: np.ndarray, kernel_diameter: int = 11) -> np.ndarray:
    """Per-channel white top-hat, then take per-pixel minimum across R, G, B.

    Following Berjón et al. (2023): line markings must stand out in *every*
    color channel, so taking the min suppresses non-white bright structures.

    Args:
        image_bgr: input frame in BGR (OpenCV default).
        kernel_diameter: structuring-element diameter; should be slightly
            greater than the maximum line width in pixels.

    Returns:
        single-channel uint8 image where bright pixels are likely line points.
    """
    if kernel_diameter % 2 == 0:
        kernel_diameter += 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_diameter, kernel_diameter))

    channels = cv2.split(image_bgr)  # B, G, R
    th = [cv2.morphologyEx(c, cv2.MORPH_TOPHAT, se) for c in channels]
    return np.minimum.reduce(th)
