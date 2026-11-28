from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rasterregions.alignment import (
    PageAlignmentOptions,
    estimate_page_alignment,
    warp_mask,
)


def _row_mask(angle_deg: float, *, noise: int = 0) -> np.ndarray:
    width, height = 220, 150
    image = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(image)
    slope = np.tan(np.deg2rad(angle_deg))
    for baseline in (30, 65, 100):
        x0, x1 = 18, width - 19
        y0 = round(baseline + slope * (x0 - width / 2))
        y1 = round(baseline + slope * (x1 - width / 2))
        draw.line((x0, y0, x1, y1), fill=1, width=3)
    mask = np.asarray(image, dtype=bool).copy()
    mask[22:24, 32:34] = True
    mask[111:113, 187:189] = True
    if noise:
        rng = np.random.default_rng(1234)
        ys = rng.integers(0, height, size=noise)
        xs = rng.integers(0, width, size=noise)
        mask[ys, xs] = True
    return mask


def _row_concentration(mask: np.ndarray) -> float:
    projection = mask.sum(axis=1).astype(np.float64)
    return float(np.dot(projection, projection) / max(1, int(mask.sum())) ** 2)


@pytest.mark.parametrize("source_angle", [7.0, -7.0, 2.0, -2.0])
def test_estimates_and_rectifies_global_row_rotation(source_angle: float) -> None:
    mask = _row_mask(source_angle, noise=80)

    result = estimate_page_alignment(mask)
    rectified = warp_mask(mask, result)

    assert result.diagnostics.status in {"rotation", "identity"}
    assert result.diagnostics.rotation_deg == pytest.approx(-source_angle, abs=0.8)
    assert result.diagnostics.rotation_confidence >= 0.05
    assert 0 < result.diagnostics.work_units <= 256 * 250_000
    assert _row_concentration(rectified) > _row_concentration(mask)
    assert result.output_size[0] * result.output_size[1] <= 40_000_000


def test_rotation_estimation_is_deterministic_and_accepts_foreground_images() -> None:
    mask = _row_mask(5.0)
    first = estimate_page_alignment(mask)
    second = estimate_page_alignment(mask)
    image = np.where(mask, 0, 255).astype(np.uint8)
    from_image = estimate_page_alignment(image)

    assert first.diagnostics == second.diagnostics
    assert np.array_equal(first.transform.source_to_rectified, second.transform.source_to_rectified)
    assert from_image.diagnostics.rotation_deg == pytest.approx(-5.0, abs=0.8)


def test_blank_and_single_blob_inputs_return_identity_with_insufficient_evidence() -> None:
    blank = np.zeros((80, 120), dtype=bool)
    blob = np.zeros_like(blank)
    blob[30:42, 40:55] = True

    for mask in (blank, blob):
        result = estimate_page_alignment(mask)
        assert result.diagnostics.status == "insufficient-evidence"
        assert result.diagnostics.rotation_deg == 0.0
        assert np.array_equal(result.transform.source_to_rectified, np.eye(3))
        assert result.output_size == (120, 80)
        assert result.diagnostics.warnings


def test_rotation_search_and_output_dimensions_are_bounded() -> None:
    mask = _row_mask(7.0)
    with pytest.raises(ValueError, match="max_rotation_trials"):
        estimate_page_alignment(mask, options=PageAlignmentOptions(max_rotation_trials=5))
    with pytest.raises(ValueError, match="max_output_pixels"):
        estimate_page_alignment(mask, options=PageAlignmentOptions(max_output_pixels=100))


def test_tiny_rotation_steps_are_rejected_before_search_allocation() -> None:
    with pytest.raises(ValueError, match="max_rotation_trials"):
        PageAlignmentOptions(
            rotation_coarse_step_deg=1e-12,
            rotation_refine_step_deg=1e-12,
        )


def test_rotation_sampling_respects_limit_for_extreme_aspect_ratio() -> None:
    mask = np.ones((1, 100_000), dtype=bool)
    options = PageAlignmentOptions(max_rotation_samples=100)

    result = estimate_page_alignment(mask, options=options)

    assert result.diagnostics.status == "insufficient-evidence"
    assert result.diagnostics.work_units <= (
        options.max_rotation_trials * options.max_rotation_samples
    )


def test_auto_perspective_mode_reports_rotation_only_fallback() -> None:
    result = estimate_page_alignment(
        _row_mask(0.0), options=PageAlignmentOptions(perspective_mode="auto-if-reliable")
    )

    assert result.diagnostics.perspective_mode == "auto-if-reliable"
    assert result.diagnostics.perspective_source == "none"
    assert any(
        "Automatic perspective detection is unavailable" in warning
        for warning in result.diagnostics.warnings
    )
