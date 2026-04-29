"""Project player positions onto a top-down court template."""

from __future__ import annotations

import cv2
import numpy as np

from .field_model import COURT_LENGTH, COURT_WIDTH, template_image
from .homography import warp_points


def project_to_birds_eye(
    image_player_feet: np.ndarray,
    H: np.ndarray,
    scale: float = 20.0,
    margin: float = 2.0,
    radius_px: int = 8,
) -> np.ndarray:
    """Render a top-down court with the given player foot positions overlaid.

    Args:
        image_player_feet: (N, 2) array of (x, y) pixel coords (foot locations).
        H: image -> world homography (metres).
        scale: pixels per metre on the rendered template.
        margin: empty border around the court in metres.
        radius_px: marker radius for each player.
    """
    canvas = template_image(scale=scale, margin=margin)
    if image_player_feet.size == 0:
        return canvas

    world = warp_points(H, image_player_feet.astype(np.float32))
    for x_m, y_m in world:
        if not (0 <= x_m <= COURT_LENGTH and 0 <= y_m <= COURT_WIDTH):
            continue
        px = (int((x_m + margin) * scale), int((y_m + margin) * scale))
        cv2.circle(canvas, px, radius_px, (0, 0, 255), -1)
        cv2.circle(canvas, px, radius_px, (0, 0, 0), 1)
    return canvas
