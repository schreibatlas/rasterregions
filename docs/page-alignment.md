# Page alignment

RasterRegions keeps page alignment separate from foreground extraction and region detection. Estimate one transform for a page or other explicitly chosen input scope, warp the evidence you need, then call the existing segmentation API on the rectified image. Existing functions such as `foreground_mask`, `detect_rows`, `detect_regions`, and `detect_spaced_regions` never align their input implicitly.

## Rotation-only workflow

```python
from rasterregions import (
    PageAlignmentOptions,
    detect_regions,
    estimate_page_alignment,
    foreground_evidence,
    warp_evidence,
    warp_image,
)

source = ...  # Pillow image or NumPy raster
options = PageAlignmentOptions(
    estimate_rotation=True,
    max_abs_rotation_deg=12.0,
    rotation_coarse_step_deg=1.0,
    rotation_refine_step_deg=0.1,
)
alignment = estimate_page_alignment(source, options=options)
rectified_image = warp_image(source, alignment)
rectified_evidence = warp_evidence(foreground_evidence(source), alignment)
regions = detect_regions(rectified_image)
```

The estimator accepts a boolean 2D mask, `ForegroundEvidence`, or an image source accepted by `foreground_mask`. Image inputs use the package's existing foreground-mask selection. It searches one global bounded rotation using generic foreground row concentration. It does not inspect letters or rotate individual regions.

The default search is limited to ±12 degrees. `max_rotation_trials` bounds candidate angles, `max_rotation_samples` bounds sampled foreground pixels per score, and `max_output_pixels` bounds allocated rectified rasters. Rotation estimation rejects candidate settings whose coarse and refinement grids exceed the trial limit. Raster sampling processes bounded chunks.

When foreground rows do not provide enough evidence, the result has status `insufficient-evidence`, an identity transform, and warnings. The estimator does not return the arbitrary best angle for a blank input or a single compact blob. Otherwise, status is `identity` or `rotation`. `rotation_deg` is the correction applied to source coordinates, `rotation_confidence` is the separated-best-score margin, and `work_units` counts sampled point evaluations across candidate angles.

## Provided page quadrilateral

For a reliable, externally supplied page boundary, pass four source-image pixel coordinates in clockwise order, starting at the top-left corner: top-left, top-right, bottom-right, bottom-left.

```python
options = PageAlignmentOptions(
    estimate_rotation=False,
    perspective_mode="provided-quad",
)
alignment = estimate_page_alignment(
    source,
    options=options,
    page_quad=((x_tl, y_tl), (x_tr, y_tr), (x_br, y_br), (x_bl, y_bl)),
)
rectified_image = warp_image(source, alignment)
```

The quadrilateral must be finite, inside the source raster, non-degenerate, convex, and clockwise. Its corners map to the corners of a rectangular output whose dimensions are derived from the longer opposing edges. Invalid geometry and output sizes over `max_output_pixels` raise `ValueError`. The result has status `projective`, records the supplied source quad, and reports perspective confidence as 1.0 because the geometry was explicitly provided, not automatically inferred.

`perspective_mode="auto-if-reliable"` currently has no built-in page-border detector. It reports that automatic detection is unavailable and falls back to rotation-only alignment. It never invents a homography from slanted text rows. Automatic perspective success requires a future reliable, bounded detector or a caller-supplied quadrilateral.

## Coordinates and raster sampling

`ProjectiveTransform2D` stores both `source_to_rectified` and `rectified_to_source` 3×3 homographies. Coordinates are `(x, y)` pixel-center coordinates. Map points in either direction with:

```python
from rasterregions import transform_points

rectified_points = transform_points(source_points, alignment.transform)
source_points_again = transform_points(
    rectified_points, alignment.transform, inverse=True
)
```

Both matrices are finite, nonsingular, read-only, and checked as inverse mappings. Point transforms reject near-zero projective denominators and non-finite results. Rectified region boxes remain axis-aligned in the rectified frame; map their coordinates back through `alignment.transform` when source-image provenance is needed.

`warp_image` uses inverse mapping and bilinear interpolation by default. Its default fill is white (`255`); pass `fill` to select another background. `warp_mask` uses nearest-neighbor sampling and false fill, so a mask is never reconstructed from a separately warped display image. `warp_evidence` bilinearly warps the continuous signed decision field, nearest-warps the boolean mask, preserves confidence/method/warnings/threshold, and keeps the evidence invariant `mask == decision_field >= 0`. At pixels where interpolation and nearest-neighbor classification disagree, the decision field's sign is adjusted only to the smallest representable float on the required side of zero.

All warp functions use the same `PageAlignmentResult` and output dimensions. Image and evidence transforms are independently testable, and the result preserves the mapping needed to report source coordinates later. Existing segmentation results are otherwise unchanged.
