from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rasterregions.alignment import (
    PageAlignmentDiagnostics,
    PageAlignmentOptions,
    PageAlignmentResult,
    ProjectiveTransform2D,
    estimate_page_alignment,
    transform_points,
    warp_mask,
)


def _quad() -> np.ndarray:
    return np.array([[30.0, 20.0], [185.0, 32.0], [175.0, 150.0], [20.0, 140.0]])


def _target_mask(size: tuple[int, int]) -> np.ndarray:
    image = Image.new("1", size, 0)
    draw = ImageDraw.Draw(image)
    for y in (18, size[1] // 2, size[1] - 20):
        draw.line((12, y, size[0] - 13, y), fill=1, width=3)
    return np.asarray(image, dtype=bool).copy()


def _source_mask_from_target(target: np.ndarray, alignment) -> np.ndarray:
    source_width, source_height = 220, 180
    source_to_target = alignment.transform.source_to_rectified
    target_to_source = alignment.transform.rectified_to_source
    generation_transform = ProjectiveTransform2D(target_to_source, source_to_target)
    generation = PageAlignmentResult(
        generation_transform,
        (source_width, source_height),
        PageAlignmentDiagnostics("projective", 0.0, 0.0, perspective_confidence=1.0),
    )
    return warp_mask(target, generation)


def _row_band_count(mask: np.ndarray) -> int:
    projection = mask.sum(axis=1)
    active = projection >= max(2, int(projection.max(initial=0) * 0.5))
    transitions = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    return int(np.count_nonzero(transitions == 1))


def test_provided_quad_rectifies_rows_and_preserves_coordinate_provenance() -> None:
    quad = _quad()
    options = PageAlignmentOptions(estimate_rotation=False, perspective_mode="provided-quad")
    alignment = estimate_page_alignment(
        np.zeros((180, 220), dtype=bool), options=options, page_quad=quad
    )
    target = _target_mask(alignment.output_size)
    source = _source_mask_from_target(target, alignment)

    result = estimate_page_alignment(source, options=options, page_quad=quad)
    rectified = warp_mask(source, result)
    mapped_corners = transform_points(quad, result.transform)
    width, height = result.output_size
    expected = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])

    assert result.diagnostics.status == "projective"
    assert result.diagnostics.perspective_source == "provided"
    assert result.diagnostics.perspective_confidence == 1.0
    assert result.diagnostics.source_quad == tuple(map(tuple, quad))
    assert np.allclose(mapped_corners, expected, atol=1e-7)
    assert result.output_size == alignment.output_size
    assert _row_band_count(rectified) == 3
    assert np.allclose(
        transform_points(mapped_corners, result.transform, inverse=True), quad, atol=1e-9
    )


def test_provided_quad_requires_explicit_mode_and_valid_ordered_geometry() -> None:
    mask = np.zeros((180, 220), dtype=bool)
    options = PageAlignmentOptions(estimate_rotation=False, perspective_mode="provided-quad")
    with pytest.raises(ValueError, match="page_quad is required"):
        estimate_page_alignment(mask, options=options)
    with pytest.raises(ValueError, match="perspective_mode"):
        estimate_page_alignment(mask, page_quad=_quad())
    with pytest.raises(ValueError, match="clockwise convex"):
        estimate_page_alignment(mask, options=options, page_quad=_quad()[[0, 2, 1, 3]])
    with pytest.raises(ValueError, match="clockwise convex"):
        estimate_page_alignment(mask, options=options, page_quad=_quad()[::-1])
    with pytest.raises(ValueError, match="inside the source image"):
        estimate_page_alignment(
            mask,
            options=options,
            page_quad=np.array([[-1.0, 1.0], [180.0, 1.0], [180.0, 140.0], [1.0, 140.0]]),
        )


def test_provided_quad_output_obeys_pixel_limit() -> None:
    options = PageAlignmentOptions(
        estimate_rotation=False,
        perspective_mode="provided-quad",
        max_output_pixels=100,
    )
    with pytest.raises(ValueError, match="max_output_pixels"):
        estimate_page_alignment(
            np.zeros((180, 220), dtype=bool), options=options, page_quad=_quad()
        )


def test_auto_perspective_requires_no_quad_argument() -> None:
    options = PageAlignmentOptions(estimate_rotation=False, perspective_mode="auto-if-reliable")
    with pytest.raises(ValueError, match="requires perspective_mode"):
        estimate_page_alignment(np.zeros((20, 30), dtype=bool), options=options, page_quad=_quad())
