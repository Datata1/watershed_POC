"""Classify line-point regions into straight lines and ellipses.

Implements the 5-step classifier from Berjón et al. (2023):
  1. break the line mask into connected components (no junctions)
  2. fit a straight line and an ellipse to each region; assign to whichever
     fits best. Keep small regions aside as merge candidates.
  3. straight-line merging: collinear line regions are joined.
  4. ellipse merging: any combination of regions (lines, ellipses, small)
     that fits an ellipse better than a straight line is merged into one.
  5. refinement: drop pixels far from the fitted model; drop fragments that
     never merged with anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize


@dataclass
class StraightLine:
    pts: np.ndarray            # (N, 2) array of (x, y) points
    direction: np.ndarray      # unit vector (vx, vy)
    point: np.ndarray          # a point on the line (x0, y0)
    rmse: float


@dataclass
class Ellipse:
    pts: np.ndarray
    center: tuple[float, float]
    axes: tuple[float, float]   # (major, minor), full lengths
    angle: float                # degrees
    rmse: float


@dataclass
class ClassificationResult:
    lines: list[StraightLine]
    ellipses: list[Ellipse]


def classify_line_points(
    line_mask: np.ndarray,
    min_region_size: int = 40,
    small_region_size: int = 15,
    line_rmse_max: float = 2.0,
    merge_rmse_max: float = 4.0,
    min_aspect_ratio: float = 2.0,
) -> ClassificationResult:
    """Run the full 5-step classifier on a binary line-point mask.

    Args:
        line_mask: binary uint8 image (0/255) of watershed ridges.
        min_region_size: components below this size are treated as small
            merge candidates rather than primary regions.
        small_region_size: components below this size are dropped entirely.
        line_rmse_max: residual below which a region is decided to be a
            line without bothering to fit an ellipse.
        merge_rmse_max: relaxed residual used during the merging stages
            (the paper allows up to 4 px to handle radial distortion).
        min_aspect_ratio: PCA stddev ratio (major / minor) required to keep
            a region — drops blobby clusters from advertising text.
    """
    pts_per_region = _extract_regions(line_mask, small_region_size, min_aspect_ratio)

    primary: list[np.ndarray] = []
    small: list[np.ndarray] = []
    for pts in pts_per_region:
        if len(pts) >= min_region_size:
            primary.append(pts)
        else:
            small.append(pts)

    lines: list[StraightLine] = []
    ellipses: list[Ellipse] = []
    for pts in primary:
        line_fit = _fit_line(pts)
        ellipse_fit = _fit_ellipse(pts) if len(pts) >= 5 else None
        if ellipse_fit is None or line_fit.rmse <= line_rmse_max:
            lines.append(line_fit)
        elif ellipse_fit.rmse < line_fit.rmse:
            ellipses.append(ellipse_fit)
        else:
            lines.append(line_fit)

    lines = _merge_lines(lines, small, merge_rmse_max)
    lines, ellipses = _merge_into_ellipses(lines, ellipses, small, merge_rmse_max)
    lines, ellipses = _refine(lines, ellipses, merge_rmse_max, min_region_size)

    return ClassificationResult(lines=lines, ellipses=ellipses)


def _extract_regions(
    line_mask: np.ndarray, min_size: int, min_aspect_ratio: float
) -> list[np.ndarray]:
    """Skeletonise, drop junctions, return one (N, 2) point array per region."""
    skel = skeletonize(line_mask > 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbour_count = cv2.filter2D(skel, -1, kernel) - skel
    junctions = (neighbour_count > 2) & (skel > 0)
    cleaned = skel.copy()
    cleaned[junctions] = 0

    n, labels = cv2.connectedComponents(cleaned, connectivity=8)

    regions: list[np.ndarray] = []
    for label in range(1, n):
        ys, xs = np.where(labels == label)
        if len(xs) < min_size:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        if not _is_elongated(pts, min_aspect_ratio):
            continue
        regions.append(pts)
    return regions


def _merge_lines(
    lines: list[StraightLine],
    small_regions: list[np.ndarray],
    rmse_max: float,
    angle_tol_deg: float = 5.0,
    max_gap_factor: float = 1.5,
) -> list[StraightLine]:
    """Greedy merge of collinear line regions (paper step 3).

    Two fragments only merge if (a) their direction vectors agree, (b) the
    combined RMSE stays below tolerance, and (c) the gap between them along
    the line direction is at most `max_gap_factor` × the longer fragment's
    own length — preventing two distant collinear bits from being treated
    as one line.
    """
    cos_tol = np.cos(np.deg2rad(angle_tol_deg))
    items: list[StraightLine] = list(lines)
    smalls: list[np.ndarray] = list(small_regions)

    def line_length(line: StraightLine) -> float:
        proj = (line.pts - line.point) @ line.direction
        return float(proj.max() - proj.min())

    def along_gap(a: StraightLine, b_pts: np.ndarray) -> float:
        """Gap (in pixels) between a and b_pts projected along a's direction."""
        proj_a = (a.pts - a.point) @ a.direction
        proj_b = (b_pts - a.point) @ a.direction
        a_lo, a_hi = proj_a.min(), proj_a.max()
        b_lo, b_hi = proj_b.min(), proj_b.max()
        if b_hi < a_lo:
            return float(a_lo - b_hi)
        if a_hi < b_lo:
            return float(b_lo - a_hi)
        return 0.0  # overlap

    while True:
        best: tuple[float, int, int, StraightLine] | None = None

        # line + line
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if abs(float(items[i].direction @ items[j].direction)) < cos_tol:
                    continue
                len_i = line_length(items[i])
                len_j = line_length(items[j])
                gap = along_gap(items[i], items[j].pts)
                if gap > max_gap_factor * max(len_i, len_j, 30.0):
                    continue
                combined = np.vstack([items[i].pts, items[j].pts])
                fit = _fit_line(combined)
                if fit.rmse <= rmse_max and (best is None or fit.rmse < best[0]):
                    best = (fit.rmse, i, j, fit)
        if best is not None:
            _, i, j, fit = best
            items[i] = fit
            items.pop(j)
            continue

        # line + small region
        best_small: tuple[float, int, int, StraightLine] | None = None
        for i in range(len(items)):
            len_i = line_length(items[i])
            for k in range(len(smalls)):
                gap = along_gap(items[i], smalls[k])
                if gap > max_gap_factor * max(len_i, 30.0):
                    continue
                combined = np.vstack([items[i].pts, smalls[k]])
                fit = _fit_line(combined)
                if fit.rmse <= rmse_max and (
                    best_small is None or fit.rmse < best_small[0]
                ):
                    best_small = (fit.rmse, i, k, fit)
        if best_small is None:
            break
        _, i, k, fit = best_small
        items[i] = fit
        smalls.pop(k)

    return items


def _merge_into_ellipses(
    lines: list[StraightLine],
    ellipses: list[Ellipse],
    small_regions: list[np.ndarray],
    rmse_max: float,
) -> tuple[list[StraightLine], list[Ellipse]]:
    """Greedy merge that may convert lines into ellipses (paper step 4).

    Two regions are merged into a single ellipse iff
      (a) their centroids are close enough that they could plausibly belong
          to the same arc,
      (b) the combined ellipse fit has RMSE below `rmse_max`,
      (c) it explains the points better than a straight-line fit would,
      (d) the supporting points cover a meaningful arc of the fitted
          ellipse (so two tiny patches don't collude into a giant fit).
    """
    @dataclass
    class _Cand:
        pts: np.ndarray
        kind: str         # 'line', 'ellipse', or 'small'
        line_fit: StraightLine | None
        ellipse_fit: Ellipse | None

    cands: list[_Cand] = []
    for line in lines:
        cands.append(_Cand(line.pts, "line", line, None))
    for e in ellipses:
        cands.append(_Cand(e.pts, "ellipse", None, e))
    # Note: we deliberately exclude `small_regions` here. Small fragments
    # tend to fit spurious tiny ellipses with whatever they're paired with;
    # they helped during line merging but hurt ellipse merging.
    _ = small_regions

    centroids = [c.pts.mean(axis=0) for c in cands]
    spans = [_span(c.pts) for c in cands]

    while True:
        best: tuple[float, int, int, Ellipse] | None = None
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                # plausibility: fragments must be reachable from each other
                max_span = max(spans[i], spans[j], 30.0)
                if np.linalg.norm(centroids[i] - centroids[j]) > 2.0 * max_span:
                    continue
                combined = np.vstack([cands[i].pts, cands[j].pts])
                if len(combined) < 5:
                    continue
                e = _fit_ellipse(combined)
                if e is None or e.rmse > rmse_max:
                    continue
                line_fit = _fit_line(combined)
                if line_fit.rmse <= e.rmse:
                    continue  # better explained as a straight line
                if not _ellipse_is_reasonable(e, combined):
                    continue
                if _arc_coverage_deg(e, combined) < 30.0:
                    continue
                if best is None or e.rmse < best[0]:
                    best = (e.rmse, i, j, e)
        if best is None:
            break
        _, i, j, e = best
        cands[i] = _Cand(e.pts, "ellipse", None, e)
        cands.pop(j)
        centroids[i] = e.pts.mean(axis=0)
        centroids.pop(j)
        spans[i] = _span(e.pts)
        spans.pop(j)

    out_lines = [c.line_fit for c in cands if c.kind == "line" and c.line_fit]
    out_ellipses = [c.ellipse_fit for c in cands if c.kind == "ellipse" and c.ellipse_fit]
    return out_lines, out_ellipses


def _span(pts: np.ndarray) -> float:
    return float(max(pts[:, 0].max() - pts[:, 0].min(),
                     pts[:, 1].max() - pts[:, 1].min()))


def _ellipse_is_reasonable(e: Ellipse, pts: np.ndarray) -> bool:
    """Reject degenerate / over-large fits."""
    a, b = e.axes
    span = _span(pts)
    major = max(a, b)
    minor = min(a, b)
    if minor < 30.0:
        return False
    # Major axis can be substantially larger than the local point span when
    # fragments only cover a small portion of a large arc. Cap relative to
    # span only to reject extreme degenerate fits.
    if major > 6.0 * max(span, 1.0):
        return False
    return True


def _arc_coverage_deg(e: Ellipse, pts: np.ndarray) -> float:
    """Angular range of `pts` along the fitted ellipse, in degrees.

    Rejecting fits where points only sit on a small arc prevents two tiny
    patches from being glued into a huge ellipse passing through both.
    """
    cos_a = np.cos(np.deg2rad(-e.angle))
    sin_a = np.sin(np.deg2rad(-e.angle))
    dx = pts[:, 0] - e.center[0]
    dy = pts[:, 1] - e.center[1]
    xr = cos_a * dx - sin_a * dy
    yr = sin_a * dx + cos_a * dy
    a, b = e.axes[0] / 2.0, e.axes[1] / 2.0
    if a <= 0 or b <= 0:
        return 0.0
    angles = np.degrees(np.arctan2(yr / b, xr / a))
    angles_sorted = np.sort(angles)
    gaps = np.diff(np.concatenate([angles_sorted, [angles_sorted[0] + 360.0]]))
    largest_gap = gaps.max()
    return 360.0 - float(largest_gap)


def _refine(
    lines: list[StraightLine],
    ellipses: list[Ellipse],
    rmse_max: float,
    min_region_size: int,
) -> tuple[list[StraightLine], list[Ellipse]]:
    """Paper step 5: drop outlier points and discard tiny remnants."""
    refined_lines: list[StraightLine] = []
    for line in lines:
        normal = np.array([-line.direction[1], line.direction[0]])
        d = np.abs((line.pts - line.point) @ normal)
        keep = line.pts[d <= rmse_max]
        if len(keep) < min_region_size:
            continue
        refined_lines.append(_fit_line(keep))

    refined_ellipses: list[Ellipse] = []
    for e in ellipses:
        cos_a = np.cos(np.deg2rad(-e.angle))
        sin_a = np.sin(np.deg2rad(-e.angle))
        dx = e.pts[:, 0] - e.center[0]
        dy = e.pts[:, 1] - e.center[1]
        xr = cos_a * dx - sin_a * dy
        yr = sin_a * dx + cos_a * dy
        a, b = e.axes[0] / 2.0, e.axes[1] / 2.0
        radial = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
        approx_dist = np.abs(radial - 1.0) * (a + b) / 2.0
        keep = e.pts[approx_dist <= rmse_max]
        if len(keep) < min_region_size:
            continue
        refit = _fit_ellipse(keep)
        if refit is not None:
            refined_ellipses.append(refit)

    return refined_lines, refined_ellipses


def _is_elongated(pts: np.ndarray, min_ratio: float) -> bool:
    """True iff the PCA major/minor stddev ratio meets the threshold."""
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() <= 1e-6:
        return True
    return float(np.sqrt(eigvals.max() / eigvals.min())) >= min_ratio


def _fit_line(pts: np.ndarray) -> StraightLine:
    """Total-least-squares (Deming-equivalent) line fit via PCA."""
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    distances = centered @ normal
    rmse = float(np.sqrt(np.mean(distances ** 2)))
    return StraightLine(pts=pts, direction=direction, point=centroid, rmse=rmse)


def _fit_ellipse(pts: np.ndarray) -> Ellipse | None:
    try:
        (cx, cy), (a1, a2), angle = cv2.fitEllipse(pts.reshape(-1, 1, 2))
    except cv2.error:
        return None
    a, b = a1 / 2.0, a2 / 2.0
    if a <= 0 or b <= 0:
        return None
    cos_a = np.cos(np.deg2rad(-angle))
    sin_a = np.sin(np.deg2rad(-angle))
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    xr = cos_a * dx - sin_a * dy
    yr = sin_a * dx + cos_a * dy
    radial = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    rmse = float(np.sqrt(np.mean((radial - 1.0) ** 2)) * (a + b) / 2.0)
    return Ellipse(pts=pts, center=(cx, cy), axes=(a1, a2), angle=angle, rmse=rmse)
