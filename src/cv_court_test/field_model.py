"""Reference handball court geometry (IHF rules: 40 m x 20 m).

Coordinate system: (x, y) in metres, origin at the bottom-left corner of
the court when looking from above. x runs along the long axis (40 m), y
along the short axis (20 m).
"""

from __future__ import annotations

import numpy as np

COURT_LENGTH = 40.0  # metres
COURT_WIDTH = 20.0
GOAL_AREA_RADIUS = 6.0     # 6-metre line (semicircle)
FREE_THROW_RADIUS = 9.0    # 9-metre dashed line
SEVEN_METRE_OFFSET = 7.0
GOAL_WIDTH = 3.0
CENTER_X = COURT_LENGTH / 2.0
CENTER_Y = COURT_WIDTH / 2.0


def keypoints_world() -> dict[str, np.ndarray]:
    """Named 2-D keypoints of the standard handball court (in metres)."""
    return {
        "corner_bl":  np.array([0.0, 0.0]),
        "corner_br":  np.array([COURT_LENGTH, 0.0]),
        "corner_tl":  np.array([0.0, COURT_WIDTH]),
        "corner_tr":  np.array([COURT_LENGTH, COURT_WIDTH]),
        "center_b":   np.array([CENTER_X, 0.0]),
        "center_t":   np.array([CENTER_X, COURT_WIDTH]),
        "goal_l_b":   np.array([0.0, CENTER_Y - GOAL_WIDTH / 2.0]),
        "goal_l_t":   np.array([0.0, CENTER_Y + GOAL_WIDTH / 2.0]),
        "goal_r_b":   np.array([COURT_LENGTH, CENTER_Y - GOAL_WIDTH / 2.0]),
        "goal_r_t":   np.array([COURT_LENGTH, CENTER_Y + GOAL_WIDTH / 2.0]),
        "seven_m_l":  np.array([SEVEN_METRE_OFFSET, CENTER_Y]),
        "seven_m_r":  np.array([COURT_LENGTH - SEVEN_METRE_OFFSET, CENTER_Y]),
        "goal_area_l_center": np.array([0.0, CENTER_Y]),
        "goal_area_r_center": np.array([COURT_LENGTH, CENTER_Y]),
    }


def template_image(scale: float = 20.0, margin: float = 2.0) -> np.ndarray:
    """Render a clean top-down court template (BGR, uint8)."""
    import cv2

    w = int((COURT_LENGTH + 2 * margin) * scale)
    h = int((COURT_WIDTH + 2 * margin) * scale)
    img = np.full((h, w, 3), (60, 110, 60), dtype=np.uint8)

    def to_px(p: np.ndarray) -> tuple[int, int]:
        return (int((p[0] + margin) * scale), int((p[1] + margin) * scale))

    color = (255, 255, 255)
    thickness = max(1, int(scale / 10))

    # outer rectangle
    cv2.rectangle(img, to_px(np.array([0, 0])), to_px(np.array([COURT_LENGTH, COURT_WIDTH])),
                  color, thickness)
    # halfway line
    cv2.line(img, to_px(np.array([CENTER_X, 0])), to_px(np.array([CENTER_X, COURT_WIDTH])),
             color, thickness)
    # goal-area semicircles (6 m)
    cv2.ellipse(img, to_px(np.array([0, CENTER_Y])),
                (int(GOAL_AREA_RADIUS * scale), int(GOAL_AREA_RADIUS * scale)),
                0, -90, 90, color, thickness)
    cv2.ellipse(img, to_px(np.array([COURT_LENGTH, CENTER_Y])),
                (int(GOAL_AREA_RADIUS * scale), int(GOAL_AREA_RADIUS * scale)),
                0, 90, 270, color, thickness)
    # 9 m dashed lines (drawn solid here for simplicity)
    cv2.ellipse(img, to_px(np.array([0, CENTER_Y])),
                (int(FREE_THROW_RADIUS * scale), int(FREE_THROW_RADIUS * scale)),
                0, -90, 90, color, max(1, thickness // 2))
    cv2.ellipse(img, to_px(np.array([COURT_LENGTH, CENTER_Y])),
                (int(FREE_THROW_RADIUS * scale), int(FREE_THROW_RADIUS * scale)),
                0, 90, 270, color, max(1, thickness // 2))
    # 7 m marks
    for p in (np.array([SEVEN_METRE_OFFSET, CENTER_Y]),
              np.array([COURT_LENGTH - SEVEN_METRE_OFFSET, CENTER_Y])):
        x0, y0 = to_px(p)
        cv2.line(img, (x0 - int(0.5 * scale), y0), (x0 + int(0.5 * scale), y0),
                 color, thickness)

    return img
