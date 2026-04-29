"""End-to-end pipeline: image -> line mask -> classification -> debug viz."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .classification import (
    ClassificationResult,
    Ellipse,
    StraightLine,
    classify_line_points,
)
from .field_mask import court_mask_hsv
from .inpaint import inpaint_advertising
from .preprocessing import top_hat_min_rgb
from .visualize import colorize_mask, overlay_classification
from .watershed_lines import stochastic_watershed


@dataclass
class PipelineConfig:
    tophat_kernel: int = 19
    watershed_rows: int = 20
    watershed_cols: int = 30
    watershed_experiments: int = 20
    watershed_threshold: float = 0.85
    seed: int = 42
    # Default tuned for typical blue handball flooring (OpenCV hue 0-179).
    hue_ranges: list[tuple[int, int]] | None = field(
        default_factory=lambda: [(90, 130)]
    )
    crop_top_frac: float = 0.25
    # Higher sat_min excludes the bluish-white advertising-board interiors
    # from the court mask, so they show up as proper holes for inpainting.
    sat_min: int = 70
    inpaint_ads: bool = True
    save_debug: bool = True


@dataclass
class PipelineResult:
    field_mask: np.ndarray
    tophat: np.ndarray
    line_mask: np.ndarray
    lines: list[StraightLine]
    ellipses: list[Ellipse]


def run_pipeline(
    image_bgr: np.ndarray,
    config: PipelineConfig | None = None,
    debug_dir: Path | None = None,
) -> PipelineResult:
    cfg = config or PipelineConfig()
    rng = np.random.default_rng(cfg.seed)

    court, court_raw = court_mask_hsv(
        image_bgr,
        hue_ranges=cfg.hue_ranges,
        sat_min=cfg.sat_min,
        crop_top_frac=cfg.crop_top_frac,
        return_raw=True,
    )
    if cfg.inpaint_ads:
        debug_holes_path = (
            str(debug_dir / "00_holes.png")
            if (debug_dir is not None and cfg.save_debug)
            else None
        )
        if debug_holes_path:
            debug_dir.mkdir(parents=True, exist_ok=True)
        working_bgr, ad_mask = inpaint_advertising(
            image_bgr,
            court,
            raw_court_mask=court_raw,
            debug_holes_path=debug_holes_path,
        )
        # The board area now contains synthetic court colour; treat it as
        # part of the playing field so subsequent stages don't mask it out.
        court = cv2.bitwise_or(court, ad_mask)
    else:
        working_bgr = image_bgr
        ad_mask = np.zeros_like(court)

    tophat_full = top_hat_min_rgb(working_bgr, kernel_diameter=cfg.tophat_kernel)
    # Apply the court mask BEFORE watershed so the algorithm only sees
    # court pixels — otherwise advertising boards and crowd produce ridges.
    tophat = tophat_full.copy()
    tophat[court == 0] = 0
    line_mask = stochastic_watershed(
        intensity=tophat,
        field_mask=court,
        n_rows=cfg.watershed_rows,
        n_cols=cfg.watershed_cols,
        n_experiments=cfg.watershed_experiments,
        threshold=cfg.watershed_threshold,
        rng=rng,
    )
    classification = classify_line_points(line_mask)
    lines, ellipses = classification.lines, classification.ellipses

    if debug_dir is not None and cfg.save_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "01_field_mask.png"), court)
        cv2.imwrite(str(debug_dir / "02_tophat.png"), tophat)
        cv2.imwrite(str(debug_dir / "03_line_mask.png"), line_mask)
        cv2.imwrite(
            str(debug_dir / "04_field_overlay.png"),
            colorize_mask(court, image_bgr, (0, 255, 0), 0.3),
        )
        cv2.imwrite(
            str(debug_dir / "05_classification.png"),
            overlay_classification(working_bgr, lines, ellipses),
        )
        if cfg.inpaint_ads:
            cv2.imwrite(str(debug_dir / "00_inpainted.png"), working_bgr)
            cv2.imwrite(str(debug_dir / "00_ad_mask.png"), ad_mask)

    return PipelineResult(
        field_mask=court, tophat=tophat, line_mask=line_mask,
        lines=lines, ellipses=ellipses,
    )
