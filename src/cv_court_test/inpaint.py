"""Suppress in-field advertising rectangles by inpainting them.

Handball broadcasts have several rectangular advertising boards painted onto
the playing surface (DAIKIN, Volksbank, DATAGROUP, WGV, CITIZEN, ...). Their
white borders and corners look like line markings to Top-Hat / Watershed.

Strategy: the boards appear as large *rectangular* holes in the colour-based
court mask (their interior is not blue). We isolate those holes, filter by
size and rectangularity (solidity), then call cv2.inpaint to replace them
with the surrounding court colour. Players are also holes in the mask but
are smaller and have lower solidity, so they survive.
"""

from __future__ import annotations

import cv2
import numpy as np


def inpaint_advertising(
    image_bgr: np.ndarray,
    court_mask: np.ndarray,
    raw_court_mask: np.ndarray | None = None,
    min_area: int = 4000,
    min_solidity: float = 0.7,
    min_aspect: float = 1.5,
    dilate_radius: int = 8,
    inpaint_radius: int = 9,
    debug_holes_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect advertising rectangles inside the court and inpaint them.

    Args:
        image_bgr: input frame.
        court_mask: binary uint8 (0/255) — the cleaned playing-field surface.
            Used only to determine the court's bounding box.
        raw_court_mask: optional raw HSV inrange mask (no closing/CC). If
            provided, we look for advertising rectangles in *its* holes —
            this is necessary because the closing step in court_mask_hsv
            tends to fill the boards back in. If omitted, falls back to
            using `court_mask` (which usually finds nothing useful).
        min_area: minimum hole area in pixels to consider an ad rectangle.
        min_solidity: contour area / minAreaRect area — rectangles have ~0.95,
            players have ~0.6-0.75.
        min_aspect: longest / shortest side of the bounding rect — boards
            are typically wider than they are tall.
        dilate_radius: how far to grow the inpaint mask so the white border
            of the board is included in the painted region.
        inpaint_radius: Telea-method radius (pixels).

    Returns:
        (inpainted_bgr, ad_mask): the cleaned image and the binary mask of
        what was filled in.
    """
    ys, xs = np.where(court_mask > 0)
    if len(ys) == 0:
        return image_bgr.copy(), np.zeros_like(court_mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    source = raw_court_mask if raw_court_mask is not None else court_mask
    # holes inside the court bounding box
    holes = np.zeros_like(court_mask)
    holes[y0:y1, x0:x1] = 255 - source[y0:y1, x0:x1]
    # close small gaps so text/logos inside a board don't split it into many
    # disconnected pieces (e.g. "Volksbank" text breaks the white background).
    # Keep this small: too aggressive merges multiple adjacent boards into a
    # single non-rectangular blob that fails the solidity check.
    holes = cv2.morphologyEx(
        holes,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )
    # remove single-pixel speckles
    holes = cv2.morphologyEx(
        holes,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    if debug_holes_path is not None:
        cv2.imwrite(debug_holes_path, holes)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)

    ad_mask = np.zeros_like(court_mask)
    for label in range(1, n):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        component = (labels == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)

        (_, _), (w, h), _ = cv2.minAreaRect(cnt)
        if w < 1 or h < 1:
            continue
        aspect = max(w, h) / min(w, h)
        if aspect < min_aspect:
            continue
        solidity = float(cv2.contourArea(cnt)) / float(w * h)
        if solidity < min_solidity:
            continue

        ad_mask = cv2.bitwise_or(ad_mask, component)

    if ad_mask.max() == 0:
        return image_bgr.copy(), ad_mask

    # grow the mask so the white outer border of each board is overpainted too
    if dilate_radius > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_radius + 1, 2 * dilate_radius + 1)
        )
        ad_mask = cv2.dilate(ad_mask, kernel)

    inpainted = cv2.inpaint(image_bgr, ad_mask, inpaint_radius, cv2.INPAINT_TELEA)
    return inpainted, ad_mask
