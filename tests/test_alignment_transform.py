from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from rasterregions.alignment import (
    PageAlignmentDiagnostics,
    PageAlignmentOptions,
    PageAlignmentResult,
    ProjectiveTransform2D,
    _fit_transform_to_bounds,
    transform_points,
    warp_image,
    warp_mask,
)


def _result(
    transform: ProjectiveTransform2D | None = None,
    output_size: tuple[int, int] = (8, 6),
    *,
    max_output_pixels: int = 40_000_000,
) -> PageAlignmentResult:
    identity = np.eye(3, dtype=np.float64)
    return PageAlignmentResult(
        transform or ProjectiveTransform2D(identity, identity),
        output_size,
        PageAlignmentDiagnostics("identity", 0.0, 1.0),
        max_output_pixels=max_output_pixels,
    )


def test_identity_and_translation_point_mapping_round_trip() -> None:
    points = np.array([[0.0, 0.0], [3.5, 2.0], [7.0, 5.0]])
    identity = ProjectiveTransform2D(np.eye(3), np.eye(3))
    assert np.array_equal(transform_points(points, identity), points)

    matrix = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])
    translated = ProjectiveTransform2D(matrix, np.linalg.inv(matrix))
    mapped = transform_points(points, translated)
    assert np.allclose(mapped, points + [4.0, -3.0])
    assert np.allclose(transform_points(mapped, translated, inverse=True), points)


def test_known_projective_transform_maps_points_and_round_trips() -> None:
    matrix = np.array([[1.1, 0.03, 5.0], [-0.02, 0.95, 2.0], [0.001, -0.002, 1.0]])
    transform = ProjectiveTransform2D(matrix, np.linalg.inv(matrix))
    points = np.array([[0.0, 0.0], [20.0, 5.0], [42.0, 31.0]])

    rectified = transform_points(points, transform)

    assert np.allclose(transform_points(rectified, transform, inverse=True), points, atol=1e-10)
    assert not transform.source_to_rectified.flags.writeable
    assert not transform.rectified_to_source.flags.writeable


def test_transform_rejects_invalid_and_inconsistent_matrices() -> None:
    identity = np.eye(3)
    with pytest.raises(ValueError, match="finite"):
        ProjectiveTransform2D(np.full((3, 3), np.nan), identity)
    with pytest.raises(ValueError, match="nonsingular"):
        ProjectiveTransform2D(np.zeros((3, 3)), identity)
    with pytest.raises(ValueError, match="inverses"):
        ProjectiveTransform2D(identity, np.diag([1.0, 1.0, 2.0]))


def test_transform_points_rejects_nonfinite_denominator() -> None:
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    transform = ProjectiveTransform2D(matrix, np.linalg.inv(matrix))
    with pytest.raises(ValueError, match="denominator"):
        transform_points([[-1.0, 3.0]], transform)


def test_output_bounds_fit_identity_and_enforce_pixel_limit() -> None:
    transform, size = _fit_transform_to_bounds(np.eye(3), (8, 6), 48)
    assert size == (8, 6)
    assert np.allclose(transform_points([[0.0, 0.0], [7.0, 5.0]], transform), [[0, 0], [7, 5]])
    with pytest.raises(ValueError, match="max_output_pixels"):
        _fit_transform_to_bounds(np.eye(3), (8, 6), 47)
    with pytest.raises(ValueError, match="max_output_pixels"):
        _result(output_size=(8, 6), max_output_pixels=47)


def test_warp_image_and_mask_identity_preserve_pixels() -> None:
    pixels = np.arange(48, dtype=np.uint8).reshape(6, 8)
    image = Image.fromarray(pixels)
    mask = pixels % 3 == 0
    result = _result()

    warped_image = warp_image(image, result)
    warped_mask = warp_mask(mask, result)

    assert warped_image.size == (8, 6)
    assert np.array_equal(np.asarray(warped_image), pixels)
    assert np.array_equal(warped_mask, mask)


def test_identity_warp_processes_output_in_bounded_chunks() -> None:
    pixels = np.arange(300_000, dtype=np.uint8).reshape(500, 600)
    image = Image.fromarray(pixels)

    warped = warp_image(image, _result(output_size=(600, 500)))

    assert np.array_equal(np.asarray(warped), pixels)


def test_options_validate_search_and_allocation_bounds() -> None:
    assert PageAlignmentOptions().max_output_pixels == 40_000_000
    with pytest.raises(ValueError, match="refine_step"):
        PageAlignmentOptions(rotation_coarse_step_deg=0.5, rotation_refine_step_deg=1.0)
    with pytest.raises(ValueError, match="max_output_pixels"):
        PageAlignmentOptions(max_output_pixels=0)
