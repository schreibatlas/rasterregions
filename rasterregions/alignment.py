"""Explicit, reversible page/image alignment and raster rectification."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, isfinite
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
from PIL import Image

from ._image import NormalizedImage
from .mask import foreground_mask
from .models import ForegroundEvidence

_AlignmentInput: TypeAlias = (
    str | Path | Image.Image | np.ndarray | NormalizedImage | ForegroundEvidence
)

PerspectiveMode = Literal["off", "provided-quad", "auto-if-reliable"]
AlignmentStatus = Literal[
    "identity",
    "rotation",
    "projective",
    "insufficient-evidence",
    "rejected",
]
PerspectiveSource = Literal["none", "provided", "auto"]

_DEFAULT_MAX_OUTPUT_PIXELS = 40_000_000
_MATRIX_TOLERANCE = 1e-12
_WARP_CHUNK_PIXELS = 262_144


def _canonical_matrix(matrix: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (3, 3) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        raise ValueError(f"{name} must be nonsingular")
    normalized = values / scale
    singular_values = np.linalg.svd(normalized, compute_uv=False)
    if singular_values[-1] <= singular_values[0] * _MATRIX_TOLERANCE:
        raise ValueError(f"{name} must be nonsingular")
    first_nonzero = normalized.flat[np.flatnonzero(normalized)[0]]
    if first_nonzero < 0.0:
        normalized = -normalized
    return normalized


def _inverse_matrix(matrix: np.ndarray) -> np.ndarray:
    return _canonical_matrix(np.linalg.inv(matrix), "rectified_to_source")


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _output_size(value: tuple[int, int], max_output_pixels: int) -> tuple[int, int]:
    try:
        dimensions = tuple(value)
    except TypeError as exc:
        raise ValueError("output_size must be a (width, height) pair") from exc
    if len(dimensions) != 2:
        raise ValueError("output_size must be a (width, height) pair")
    width = _positive_integer(dimensions[0], "output width")
    height = _positive_integer(dimensions[1], "output height")
    if width * height > max_output_pixels:
        raise ValueError("output_size exceeds max_output_pixels")
    return width, height


def _check_inverse_pair(source_to_rectified: np.ndarray, rectified_to_source: np.ndarray) -> None:
    product = rectified_to_source @ source_to_rectified
    product /= float(np.max(np.abs(product)))
    scalar = float(np.trace(product) / 3.0)
    if abs(scalar) <= _MATRIX_TOLERANCE or not np.allclose(
        product, np.eye(3, dtype=np.float64) * scalar, rtol=1e-8, atol=1e-8
    ):
        raise ValueError("transform matrices must be inverses of one another")


def _apply_homography(
    points: np.ndarray, matrix: np.ndarray, *, reject_infinite: bool = True
) -> np.ndarray:
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim == 0 or coordinates.shape[-1] != 2:
        raise ValueError("points must have a final dimension of size two")
    if not np.isfinite(coordinates).all():
        raise ValueError("points must be finite")
    flat = coordinates.reshape(-1, 2)
    homogeneous = np.column_stack((flat, np.ones(flat.shape[0], dtype=np.float64)))
    mapped = homogeneous @ matrix.T
    denominator = mapped[:, 2]
    invalid = ~np.isfinite(mapped).all(axis=1) | (np.abs(denominator) <= _MATRIX_TOLERANCE)
    if reject_infinite and np.any(invalid):
        raise ValueError("transform denominator is zero or too close to zero for these points")
    result = np.full((flat.shape[0], 2), np.nan, dtype=np.float64)
    valid = ~invalid
    result[valid] = mapped[valid, :2] / denominator[valid, None]
    if reject_infinite and not np.isfinite(result).all():
        raise ValueError("transformed points must be finite")
    return result.reshape(coordinates.shape)


@dataclass(frozen=True)
class ProjectiveTransform2D:
    """An invertible homography between source and rectified pixel coordinates."""

    source_to_rectified: np.ndarray = field(repr=False, compare=False)
    rectified_to_source: np.ndarray = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        forward = _canonical_matrix(self.source_to_rectified, "source_to_rectified")
        inverse = _canonical_matrix(self.rectified_to_source, "rectified_to_source")
        _check_inverse_pair(forward, inverse)
        forward.setflags(write=False)
        inverse.setflags(write=False)
        object.__setattr__(self, "source_to_rectified", forward)
        object.__setattr__(self, "rectified_to_source", inverse)


@dataclass(frozen=True)
class PageAlignmentOptions:
    """Explicit search, perspective, confidence, and allocation limits."""

    estimate_rotation: bool = True
    max_abs_rotation_deg: float = 12.0
    rotation_coarse_step_deg: float = 1.0
    rotation_refine_step_deg: float = 0.1
    perspective_mode: PerspectiveMode = "off"
    max_output_pixels: int = _DEFAULT_MAX_OUTPUT_PIXELS
    minimum_confidence: float = 0.05
    max_rotation_trials: int = 256
    max_rotation_samples: int = 250_000

    def __post_init__(self) -> None:
        if not isinstance(self.estimate_rotation, bool):
            raise ValueError("estimate_rotation must be a bool")
        for name in (
            "max_abs_rotation_deg",
            "rotation_coarse_step_deg",
            "rotation_refine_step_deg",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.rotation_refine_step_deg > self.rotation_coarse_step_deg:
            raise ValueError("rotation_refine_step_deg must not exceed rotation_coarse_step_deg")
        if self.perspective_mode not in {"off", "provided-quad", "auto-if-reliable"}:
            raise ValueError("unsupported perspective_mode")
        if (
            isinstance(self.minimum_confidence, bool)
            or not isfinite(self.minimum_confidence)
            or not 0.0 <= self.minimum_confidence <= 1.0
        ):
            raise ValueError("minimum_confidence must be finite and between zero and one")
        _positive_integer(self.max_output_pixels, "max_output_pixels")
        _positive_integer(self.max_rotation_trials, "max_rotation_trials")
        _positive_integer(self.max_rotation_samples, "max_rotation_samples")
        coarse_span = 2.0 * self.max_abs_rotation_deg / self.rotation_coarse_step_deg
        refine_span = 2.0 * self.rotation_coarse_step_deg / self.rotation_refine_step_deg
        if (
            not isfinite(coarse_span)
            or not isfinite(refine_span)
            or ceil(coarse_span) + ceil(refine_span) + 4 > self.max_rotation_trials
        ):
            raise ValueError("rotation search exceeds max_rotation_trials")


@dataclass(frozen=True)
class PageAlignmentDiagnostics:
    """Decision and bounded-work information for an alignment estimate."""

    status: AlignmentStatus
    rotation_deg: float
    rotation_confidence: float
    perspective_confidence: float | None = None
    source_quad: tuple[tuple[float, float], ...] | None = None
    warnings: tuple[str, ...] = ()
    work_units: int = 0
    perspective_mode: PerspectiveMode = "off"
    perspective_source: PerspectiveSource = "none"

    def __post_init__(self) -> None:
        if self.status not in {
            "identity",
            "rotation",
            "projective",
            "insufficient-evidence",
            "rejected",
        }:
            raise ValueError("unsupported alignment status")
        if isinstance(self.rotation_deg, bool) or not isfinite(self.rotation_deg):
            raise ValueError("rotation_deg must be finite")
        if (
            isinstance(self.rotation_confidence, bool)
            or not isfinite(self.rotation_confidence)
            or not 0.0 <= self.rotation_confidence <= 1.0
        ):
            raise ValueError("rotation_confidence must be between zero and one")
        if self.perspective_confidence is not None and (
            isinstance(self.perspective_confidence, bool)
            or not isfinite(self.perspective_confidence)
            or not 0.0 <= self.perspective_confidence <= 1.0
        ):
            raise ValueError("perspective_confidence must be between zero and one")
        if (
            isinstance(self.work_units, bool)
            or not isinstance(self.work_units, int)
            or self.work_units < 0
        ):
            raise ValueError("work_units must be a nonnegative integer")
        if self.perspective_mode not in {"off", "provided-quad", "auto-if-reliable"}:
            raise ValueError("unsupported perspective_mode")
        if self.perspective_source not in {"none", "provided", "auto"}:
            raise ValueError("unsupported perspective_source")
        if self.source_quad is not None:
            quad = tuple(tuple(float(value) for value in point) for point in self.source_quad)
            if len(quad) != 4 or any(len(point) != 2 for point in quad):
                raise ValueError("source_quad must contain four (x, y) points")
            if not np.isfinite(np.asarray(quad, dtype=np.float64)).all():
                raise ValueError("source_quad points must be finite")
            object.__setattr__(self, "source_quad", quad)
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True)
class PageAlignmentResult:
    """A transform estimate and its (width, height) rectified output size."""

    transform: ProjectiveTransform2D
    output_size: tuple[int, int]
    diagnostics: PageAlignmentDiagnostics
    max_output_pixels: int = _DEFAULT_MAX_OUTPUT_PIXELS

    def __post_init__(self) -> None:
        max_pixels = _positive_integer(self.max_output_pixels, "max_output_pixels")
        size = _output_size(self.output_size, max_pixels)
        if not isinstance(self.transform, ProjectiveTransform2D):
            raise ValueError("transform must be a ProjectiveTransform2D")
        if not isinstance(self.diagnostics, PageAlignmentDiagnostics):
            raise ValueError("diagnostics must be PageAlignmentDiagnostics")
        object.__setattr__(self, "output_size", size)
        object.__setattr__(self, "max_output_pixels", max_pixels)


def transform_points(
    points: np.ndarray | tuple[tuple[float, float], ...],
    transform: ProjectiveTransform2D,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Map ``(..., 2)`` pixel coordinates between source and rectified frames."""

    if not isinstance(transform, ProjectiveTransform2D):
        raise ValueError("transform must be a ProjectiveTransform2D")
    matrix = transform.rectified_to_source if inverse else transform.source_to_rectified
    return _apply_homography(np.asarray(points), matrix)


def _transform_for_matrix(matrix: np.ndarray) -> ProjectiveTransform2D:
    forward = _canonical_matrix(matrix, "source_to_rectified")
    return ProjectiveTransform2D(forward, _inverse_matrix(forward))


def _fit_transform_to_bounds(
    matrix: np.ndarray,
    source_size: tuple[int, int],
    max_output_pixels: int,
) -> tuple[ProjectiveTransform2D, tuple[int, int]]:
    width, height = source_size
    edge_corners = np.array(
        [(-0.5, -0.5), (width - 0.5, -0.5), (width - 0.5, height - 0.5), (-0.5, height - 0.5)],
        dtype=np.float64,
    )
    normalized = _canonical_matrix(matrix, "source_to_rectified")
    homogeneous = np.column_stack((edge_corners, np.ones(4, dtype=np.float64)))
    projected = homogeneous @ normalized.T
    denominators = projected[:, 2]
    if np.any(np.abs(denominators) <= _MATRIX_TOLERANCE) or not (
        np.all(denominators > 0.0) or np.all(denominators < 0.0)
    ):
        raise ValueError("transform denominator crosses zero over the source image bounds")
    corners = projected[:, :2] / denominators[:, None]
    if not np.isfinite(corners).all():
        raise ValueError("transformed image bounds must be finite")
    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)
    extent = maximum - minimum
    output_width = max(1, int(ceil(float(extent[0]) - 1e-12)))
    output_height = max(1, int(ceil(float(extent[1]) - 1e-12)))
    size = _output_size((output_width, output_height), max_output_pixels)
    translation = np.array(
        [[1.0, 0.0, -0.5 - minimum[0]], [0.0, 1.0, -0.5 - minimum[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    transform = _transform_for_matrix(translation @ normalized)
    return transform, size


def _output_grid(
    result: PageAlignmentResult, start: int, stop: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, _ = result.output_size
    indices = np.arange(start, stop, dtype=np.int64)
    coordinates = np.column_stack((indices % width, indices // width)).astype(np.float64)
    source = _apply_homography(
        coordinates, result.transform.rectified_to_source, reject_infinite=False
    )
    valid = np.isfinite(source).all(axis=1)
    return source[:, 0], source[:, 1], valid


def _sample_nearest(
    source: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    fill: float | tuple[float, ...],
) -> np.ndarray:
    height, width = source.shape[:2]
    safe_x = np.where(valid, x, 0.0)
    safe_y = np.where(valid, y, 0.0)
    nearest_x = np.floor(safe_x + 0.5).astype(np.int64)
    nearest_y = np.floor(safe_y + 0.5).astype(np.int64)
    inside = (
        valid & (nearest_x >= 0) & (nearest_x < width) & (nearest_y >= 0) & (nearest_y < height)
    )
    output_shape = (x.shape[0], *source.shape[2:])
    fill_values = np.asarray(fill)
    output = np.empty(output_shape, dtype=np.result_type(source.dtype, fill_values.dtype))
    output[...] = fill
    output[inside] = source[nearest_y[inside], nearest_x[inside]]
    return output


def _sample_bilinear(
    source: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    fill: float | tuple[float, ...],
) -> np.ndarray:
    height, width = source.shape[:2]
    inside = valid & (x >= 0.0) & (x <= width - 1) & (y >= 0.0) & (y <= height - 1)
    safe_x = np.clip(np.where(valid, x, 0.0), 0.0, width - 1)
    safe_y = np.clip(np.where(valid, y, 0.0), 0.0, height - 1)
    x0 = np.floor(safe_x).astype(np.int64)
    y0 = np.floor(safe_y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    dx = safe_x - x0
    dy = safe_y - y0
    if source.ndim == 3:
        dx = dx[..., None]
        dy = dy[..., None]
    values = (
        source[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + source[y0, x1] * dx * (1.0 - dy)
        + source[y1, x0] * (1.0 - dx) * dy
        + source[y1, x1] * dx * dy
    )
    output = np.asarray(values, dtype=np.float64)
    fill_values = np.asarray(fill, dtype=np.float64)
    if source.ndim == 3 and fill_values.ndim == 1:
        fill_values = fill_values.reshape((1, -1))
    output[~inside] = fill_values
    return output


def _warp_array(
    source: np.ndarray,
    result: PageAlignmentResult,
    *,
    nearest: bool,
    fill: float | tuple[float, ...],
) -> np.ndarray:
    pixels = np.asarray(source)
    if pixels.ndim not in (2, 3) or pixels.shape[0] == 0 or pixels.shape[1] == 0:
        raise ValueError("source raster must be a non-empty 2D or 3D array")
    if pixels.ndim == 3 and pixels.shape[2] not in (1, 3, 4):
        raise ValueError("source raster must have one, three, or four channels")
    if pixels.dtype.kind not in "buif" or not np.isfinite(pixels).all():
        raise ValueError("source raster values must be finite numeric values")
    height, width = result.output_size[1], result.output_size[0]
    pixel_count = width * height
    channels = pixels.shape[2:]
    if nearest:
        output = np.empty(
            (pixel_count, *channels),
            dtype=np.result_type(pixels.dtype, np.asarray(fill).dtype),
        )
        sampler = _sample_nearest
        sampling_source = pixels
    else:
        output = np.empty((pixel_count, *channels), dtype=np.float32)
        sampler = _sample_bilinear
        sampling_source = pixels.astype(np.float64, copy=False)
    for start in range(0, pixel_count, _WARP_CHUNK_PIXELS):
        stop = min(start + _WARP_CHUNK_PIXELS, pixel_count)
        x, y, valid = _output_grid(result, start, stop)
        output[start:stop] = sampler(sampling_source, x, y, valid, fill)
    return output.reshape((height, width, *channels))


def warp_image(
    image: Image.Image | np.ndarray,
    result: PageAlignmentResult,
    *,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
    fill: int | tuple[int, ...] = 255,
) -> Image.Image:
    """Warp an image through inverse mapping, using bilinear sampling by default."""

    if not isinstance(result, PageAlignmentResult):
        raise ValueError("result must be a PageAlignmentResult")
    pixels = np.asarray(image)
    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if resample == Image.Resampling.NEAREST:
        warped = _warp_array(pixels, result, nearest=True, fill=fill)
    elif resample == Image.Resampling.BILINEAR:
        warped = _warp_array(pixels, result, nearest=False, fill=fill)
    else:
        raise ValueError("resample must be Image.Resampling.NEAREST or BILINEAR")
    if np.issubdtype(pixels.dtype, np.integer) or pixels.dtype == np.bool_:
        limits = np.iinfo(pixels.dtype) if pixels.dtype != np.bool_ else None
        if limits is None:
            warped = warped >= 0.5
        else:
            warped = np.clip(np.rint(warped), limits.min, limits.max).astype(pixels.dtype)
    elif pixels.ndim == 2:
        warped = warped.astype(np.float32)
    else:
        warped = np.clip(warped, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(warped)


def warp_mask(mask: np.ndarray, result: PageAlignmentResult) -> np.ndarray:
    """Warp a boolean foreground mask using nearest-neighbor semantics."""

    if not isinstance(result, PageAlignmentResult):
        raise ValueError("result must be a PageAlignmentResult")
    values = np.asarray(mask)
    if values.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")
    return _warp_array(values.astype(bool, copy=False), result, nearest=True, fill=False).astype(
        bool
    )


def _rotation_sample(mask: np.ndarray, max_samples: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    sample_height = min(
        height,
        max_samples,
        max(1, int(np.sqrt(max_samples * height / width))),
    )
    sample_width = min(width, max(1, max_samples // sample_height))
    factor_y = max(1, int(ceil(height / sample_height)))
    factor_x = max(1, int(ceil(width / sample_width)))
    pad_height = (-height) % factor_y
    pad_width = (-width) % factor_x
    padded = np.pad(mask, ((0, pad_height), (0, pad_width)), constant_values=False)
    reduced = padded.reshape(
        padded.shape[0] // factor_y,
        factor_y,
        padded.shape[1] // factor_x,
        factor_x,
    ).any(axis=(1, 3))
    ys, xs = np.nonzero(reduced)
    source_x = np.minimum((xs + 0.5) * factor_x - 0.5, width - 1)
    source_y = np.minimum((ys + 0.5) * factor_y - 0.5, height - 1)
    return source_x.astype(np.float64), source_y.astype(np.float64)


def _rotation_score(x: np.ndarray, y: np.ndarray, angle_deg: float) -> tuple[float, int]:
    radians = np.deg2rad(angle_deg)
    center_y = (float(y.min()) + float(y.max())) / 2.0
    projected_y = np.sin(radians) * (x - (float(x.min()) + float(x.max())) / 2.0) + np.cos(
        radians
    ) * (y - center_y)
    bins = np.floor(projected_y - projected_y.min() + 0.5).astype(np.int64)
    projection = np.bincount(bins)
    total = int(projection.sum())
    score = float(np.dot(projection, projection) / (total * total))
    return score, int(projection.size)


def _rotation_row_bands(x: np.ndarray, y: np.ndarray, angle_deg: float) -> int:
    radians = np.deg2rad(angle_deg)
    projected_y = np.sin(radians) * (x - (float(x.min()) + float(x.max())) / 2.0) + np.cos(
        radians
    ) * (y - (float(y.min()) + float(y.max())) / 2.0)
    bins = np.floor(projected_y - projected_y.min() + 0.5).astype(np.int64)
    projection = np.bincount(bins).astype(np.float64)
    smoothed = np.convolve(projection, np.ones(3) / 3.0, mode="same")
    active = smoothed >= max(1.0, float(smoothed.max()) * 0.18)
    transitions = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    return int(np.count_nonzero(transitions == 1))


def _angle_candidates(start: float, stop: float, step: float) -> np.ndarray:
    values = np.arange(start, stop + step * 1e-9, step, dtype=np.float64)
    if values.size == 0 or not np.isclose(values[-1], stop, atol=step * 1e-8):
        values = np.append(values, stop)
    return values


def _estimate_rotation(
    mask: np.ndarray, options: PageAlignmentOptions
) -> tuple[float, float, int, tuple[str, ...]]:
    original_count = int(mask.sum())
    if original_count < 12:
        return 0.0, 0.0, 0, ("Insufficient foreground pixels for rotation estimation.",)
    ys, xs = np.nonzero(mask)
    if np.ptp(xs) < max(8, int(mask.shape[1] * 0.15)):
        return 0.0, 0.0, 0, ("Insufficient horizontal extent for rotation estimation.",)

    sample_x, sample_y = _rotation_sample(mask, options.max_rotation_samples)
    coarse = _angle_candidates(
        -options.max_abs_rotation_deg,
        options.max_abs_rotation_deg,
        options.rotation_coarse_step_deg,
    )
    if coarse.size > options.max_rotation_trials:
        raise ValueError("rotation search exceeds max_rotation_trials")
    coarse_scores = [_rotation_score(sample_x, sample_y, float(angle))[0] for angle in coarse]
    score_by_angle = dict(zip(map(float, coarse), coarse_scores, strict=True))
    coarse_index = max(
        range(len(coarse)), key=lambda index: (coarse_scores[index], -abs(float(coarse[index])))
    )
    coarse_angle = float(coarse[coarse_index])
    refine = _angle_candidates(
        max(-options.max_abs_rotation_deg, coarse_angle - options.rotation_coarse_step_deg),
        min(options.max_abs_rotation_deg, coarse_angle + options.rotation_coarse_step_deg),
        options.rotation_refine_step_deg,
    )
    angles = np.unique(np.concatenate((coarse, refine)))
    if angles.size > options.max_rotation_trials:
        raise ValueError("rotation search exceeds max_rotation_trials")
    scores = []
    for angle in angles:
        value = float(angle)
        if value not in score_by_angle:
            score_by_angle[value] = _rotation_score(sample_x, sample_y, value)[0]
        scores.append(score_by_angle[value])
    best_index = max(
        range(len(angles)), key=lambda index: (scores[index], -abs(float(angles[index])))
    )
    best_angle = float(angles[best_index])
    best_score = scores[best_index]
    exclusion = max(options.rotation_coarse_step_deg, options.rotation_refine_step_deg * 2.0)
    alternatives = [
        score
        for angle, score in zip(angles, scores, strict=True)
        if abs(float(angle) - best_angle) >= exclusion
    ]
    second_score = max(alternatives, default=0.0)
    confidence = float(np.clip((best_score - second_score) / max(best_score, 1e-12), 0.0, 1.0))
    bands = _rotation_row_bands(sample_x, sample_y, best_angle)
    if bands < 2:
        return (
            0.0,
            0.0,
            int(angles.size * sample_x.size),
            ("Insufficient distinct foreground row evidence for rotation estimation.",),
        )
    work_units = int(angles.size * sample_x.size)
    if confidence < options.minimum_confidence:
        return (
            0.0,
            confidence,
            work_units,
            ("Rotation estimate rejected because its confidence is below minimum_confidence.",),
        )
    return best_angle, confidence, work_units, ()


def _alignment_input_mask(image_or_mask: _AlignmentInput) -> np.ndarray:
    if isinstance(image_or_mask, ForegroundEvidence):
        mask = image_or_mask.mask
    else:
        values = (
            np.asarray(image_or_mask)
            if isinstance(image_or_mask, (np.ndarray, Image.Image))
            else None
        )
        if values is not None and values.dtype == np.bool_ and values.ndim == 2:
            mask = values
        else:
            mask = foreground_mask(image_or_mask).mask
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError("image_or_mask must provide a non-empty 2D foreground mask")
    return mask


def _identity_result(
    shape: tuple[int, int], options: PageAlignmentOptions, diagnostics: PageAlignmentDiagnostics
) -> PageAlignmentResult:
    height, width = shape
    identity = ProjectiveTransform2D(np.eye(3), np.eye(3))
    return PageAlignmentResult(
        identity,
        (width, height),
        diagnostics,
        max_output_pixels=options.max_output_pixels,
    )


def _validate_page_quad(
    page_quad: tuple[tuple[float, float], ...] | np.ndarray,
    source_size: tuple[int, int],
) -> np.ndarray:
    quad = np.asarray(page_quad, dtype=np.float64)
    width, height = source_size
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError("page_quad must contain four finite (x, y) points")
    if np.any(quad[:, 0] < 0.0) or np.any(quad[:, 0] > width - 1):
        raise ValueError("page_quad points must lie inside the source image")
    if np.any(quad[:, 1] < 0.0) or np.any(quad[:, 1] > height - 1):
        raise ValueError("page_quad points must lie inside the source image")
    edges = np.roll(quad, -1, axis=0) - quad
    next_edges = np.roll(edges, -1, axis=0)
    cross_products = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if np.any(cross_products <= 1e-8):
        raise ValueError("page_quad must be a non-degenerate clockwise convex polygon")
    area = 0.5 * float(
        np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - quad[:, 1] * np.roll(quad[:, 0], -1))
    )
    if area <= 1.0:
        raise ValueError("page_quad area must be greater than one pixel")
    return quad


def _normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    mean_distance = float(np.linalg.norm(points - center, axis=1).mean())
    if mean_distance <= 1e-12:
        raise ValueError("quadrilateral points are degenerate")
    scale = np.sqrt(2.0) / mean_distance
    transform = np.array(
        [[scale, 0.0, -scale * center[0]], [0.0, scale, -scale * center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    normalized = (points - center) * scale
    return normalized, transform


def _homography_from_points(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    normalized_source, source_normalization = _normalize_points(source)
    normalized_destination, destination_normalization = _normalize_points(destination)
    rows: list[list[float]] = []
    for (x, y), (u, v) in zip(normalized_source, normalized_destination, strict=True):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    design = np.asarray(rows, dtype=np.float64)
    _, singular_values, right_vectors = np.linalg.svd(design, full_matrices=True)
    if singular_values[-1] <= singular_values[0] * _MATRIX_TOLERANCE:
        raise ValueError("page_quad does not define a stable projective transform")
    normalized_homography = right_vectors[-1].reshape(3, 3)
    homography = (
        np.linalg.inv(destination_normalization) @ normalized_homography @ source_normalization
    )
    return _canonical_matrix(homography, "source_to_rectified")


def _provided_quad_result(
    page_quad: tuple[tuple[float, float], ...] | np.ndarray,
    source_shape: tuple[int, int],
    options: PageAlignmentOptions,
) -> PageAlignmentResult:
    height, width = source_shape
    quad = _validate_page_quad(page_quad, (width, height))
    edge_lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    output_width = int(ceil(float(max(edge_lengths[0], edge_lengths[2])))) + 1
    output_height = int(ceil(float(max(edge_lengths[1], edge_lengths[3])))) + 1
    output_size = _output_size((output_width, output_height), options.max_output_pixels)
    target = np.array(
        [
            [0.0, 0.0],
            [output_width - 1.0, 0.0],
            [output_width - 1.0, output_height - 1.0],
            [0.0, output_height - 1.0],
        ],
        dtype=np.float64,
    )
    matrix = _homography_from_points(quad, target)
    homogeneous = np.column_stack((quad, np.ones(4, dtype=np.float64))) @ matrix.T
    denominators = homogeneous[:, 2]
    if np.any(np.abs(denominators) <= _MATRIX_TOLERANCE) or not (
        np.all(denominators > 0.0) or np.all(denominators < 0.0)
    ):
        raise ValueError("page_quad transform denominator crosses zero over the page")
    transform = _transform_for_matrix(matrix)
    source_quad = tuple((float(x), float(y)) for x, y in quad)
    diagnostics = PageAlignmentDiagnostics(
        "projective",
        0.0,
        0.0,
        perspective_confidence=1.0,
        source_quad=source_quad,
        work_units=1,
        perspective_mode="provided-quad",
        perspective_source="provided",
    )
    return PageAlignmentResult(
        transform,
        output_size,
        diagnostics,
        max_output_pixels=options.max_output_pixels,
    )


def estimate_page_alignment(
    image_or_mask: _AlignmentInput,
    *,
    options: PageAlignmentOptions | None = None,
    page_quad: tuple[tuple[float, float], ...] | np.ndarray | None = None,
) -> PageAlignmentResult:
    """Estimate one global page transform without changing segmentation APIs."""

    selected_options = options if options is not None else PageAlignmentOptions()
    if not isinstance(selected_options, PageAlignmentOptions):
        raise ValueError("options must be PageAlignmentOptions")
    if selected_options.perspective_mode == "provided-quad":
        if page_quad is None:
            raise ValueError("page_quad is required when perspective_mode is 'provided-quad'")
        mask = _alignment_input_mask(image_or_mask)
        return _provided_quad_result(page_quad, mask.shape, selected_options)
    if page_quad is not None:
        raise ValueError("page_quad requires perspective_mode='provided-quad'")

    if selected_options.perspective_mode == "auto-if-reliable":
        perspective_warning: tuple[str, ...] = (
            "Automatic perspective detection is unavailable; using rotation-only alignment.",
        )
    else:
        perspective_warning = ()

    mask = _alignment_input_mask(image_or_mask)
    if not selected_options.estimate_rotation:
        diagnostics = PageAlignmentDiagnostics(
            "identity",
            0.0,
            0.0,
            warnings=perspective_warning,
            perspective_mode=selected_options.perspective_mode,
        )
        return _identity_result(mask.shape, selected_options, diagnostics)

    angle, confidence, work_units, warnings = _estimate_rotation(mask, selected_options)
    if warnings:
        diagnostics = PageAlignmentDiagnostics(
            "insufficient-evidence",
            0.0,
            confidence,
            warnings=warnings + perspective_warning,
            work_units=work_units,
            perspective_mode=selected_options.perspective_mode,
        )
        return _identity_result(mask.shape, selected_options, diagnostics)

    height, width = mask.shape
    radians = np.deg2rad(angle)
    cosine = float(np.cos(radians))
    sine = float(np.sin(radians))
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    rotation = np.array(
        [
            [cosine, -sine, center_x - cosine * center_x + sine * center_y],
            [sine, cosine, center_y - sine * center_x - cosine * center_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    transform, output_size = _fit_transform_to_bounds(
        rotation, (width, height), selected_options.max_output_pixels
    )
    status: AlignmentStatus = "rotation" if abs(angle) > 1e-10 else "identity"
    diagnostics = PageAlignmentDiagnostics(
        status,
        angle,
        confidence,
        warnings=perspective_warning,
        work_units=work_units,
        perspective_mode=selected_options.perspective_mode,
    )
    return PageAlignmentResult(
        transform,
        output_size,
        diagnostics,
        max_output_pixels=selected_options.max_output_pixels,
    )


def warp_evidence(evidence: ForegroundEvidence, result: PageAlignmentResult) -> ForegroundEvidence:
    """Warp the foreground mask and continuous decision field into one frame."""

    if not isinstance(evidence, ForegroundEvidence):
        raise ValueError("evidence must be ForegroundEvidence")
    if not isinstance(result, PageAlignmentResult):
        raise ValueError("result must be a PageAlignmentResult")
    mask = warp_mask(evidence.mask, result)
    decision = _warp_array(evidence.decision_field, result, nearest=False, fill=-1.0).astype(
        np.float32
    )
    mismatched = (decision >= 0.0) != mask
    if np.any(mismatched):
        positive_epsilon = np.nextafter(np.float32(0.0), np.float32(1.0))
        negative_epsilon = np.nextafter(np.float32(0.0), np.float32(-1.0))
        decision[mismatched & mask] = positive_epsilon
        decision[mismatched & ~mask] = negative_epsilon
    return ForegroundEvidence(
        mask,
        decision,
        evidence.confidence,
        evidence.method,
        evidence.warnings,
        threshold=evidence.threshold,
    )
