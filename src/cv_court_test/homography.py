"""Compute the image-to-court homography from matched keypoints."""

from __future__ import annotations

import cv2
import numpy as np


def homography_from_pairs(
    image_pts: np.ndarray, world_pts: np.ndarray, ransac_thresh: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Robust homography from at least 4 image <-> world correspondences.

    Args:
        image_pts: (N, 2) pixel coords.
        world_pts: (N, 2) court coords in metres.
        ransac_thresh: RANSAC reprojection threshold in pixels.

    Returns:
        (H, inliers): the 3x3 homography mapping image -> world (metres),
        and a boolean mask of which correspondences were classified inliers.
    """
    if image_pts.shape[0] < 4:
        raise ValueError("Need at least 4 point correspondences for a homography.")
    H, mask = cv2.findHomography(
        image_pts.astype(np.float32),
        world_pts.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
    )
    if H is None:
        raise RuntimeError("Homography estimation failed.")
    return H, mask.ravel().astype(bool)


def warp_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points."""
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
    out = (H @ pts_h.T).T
    return out[:, :2] / out[:, 2:3]
