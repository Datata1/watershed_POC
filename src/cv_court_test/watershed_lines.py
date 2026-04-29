"""Stochastic watershed for line-mark segmentation.

Implements the algorithm from Berjón, Cuevas & García (2023):
'Soccer line mark segmentation and classification with stochastic watershed
transform', Signal Processing: Image Communication 118.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.segmentation import watershed


def stochastic_watershed(
    intensity: np.ndarray,
    field_mask: np.ndarray,
    n_rows: int = 20,
    n_cols: int = 30,
    n_experiments: int = 20,
    threshold: float = 0.8,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Detect line points via repeated seeded watersheds with windowed random seeds.

    Args:
        intensity: single-channel uint8 image emphasising line markings
            (e.g. the output of top_hat_min_rgb). Higher = more line-like.
        field_mask: binary playing-field mask (0/255). Watershed lines outside
            the mask are discarded.
        n_rows, n_cols: lattice subdivisions for the windowed seed generator.
        n_experiments: number of independent watershed runs to average.
        threshold: probability threshold T_RWS in [0, 1] for the final mask.
        rng: optional numpy Generator for reproducibility.

    Returns:
        binary uint8 mask of detected line points (0/255).
    """
    if rng is None:
        rng = np.random.default_rng()

    h, w = intensity.shape

    # Watershed needs the line points to be ridges (high), but skimage's
    # watershed floods low values; invert so dark = line ridges to climb.
    elevation = cv2.GaussianBlur(intensity, (3, 3), 0).astype(np.float32)
    elevation = elevation.max() - elevation

    accum = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_experiments):
        seeds = _windowed_random_seeds(h, w, n_rows, n_cols, rng)
        markers = np.zeros((h, w), dtype=np.int32)
        for idx, (r, c) in enumerate(seeds, start=1):
            markers[r, c] = idx

        labels = watershed(elevation, markers=markers, watershed_line=True)
        accum += (labels == 0).astype(np.float32)

    prob = accum / n_experiments
    line_mask = (prob >= threshold).astype(np.uint8) * 255
    line_mask[field_mask == 0] = 0
    return line_mask


def _windowed_random_seeds(
    h: int, w: int, n_rows: int, n_cols: int, rng: np.random.Generator
) -> np.ndarray:
    """One uniformly placed seed inside each cell of an n_rows x n_cols lattice.

    The lattice origin is randomised each call (per-experiment) so that flat
    image areas don't develop a lattice-shaped artefact across runs.
    """
    cell_h = h / n_rows
    cell_w = w / n_cols
    r_off = rng.uniform(0, cell_h)
    c_off = rng.uniform(0, cell_w)

    js = np.arange(n_rows)
    ks = np.arange(n_cols)
    jj, kk = np.meshgrid(js, ks, indexing="ij")

    rows = (r_off + jj * cell_h + rng.uniform(0, cell_h, jj.shape)) % h
    cols = (c_off + kk * cell_w + rng.uniform(0, cell_w, kk.shape)) % w

    return np.stack([rows.astype(int).ravel(), cols.astype(int).ravel()], axis=1)
