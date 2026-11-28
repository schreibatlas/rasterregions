from __future__ import annotations

import numpy as np
from PIL import Image

from rasterregions import ForegroundEvidence, components
from rasterregions.alignment import (
    PageAlignmentDiagnostics,
    PageAlignmentResult,
    ProjectiveTransform2D,
    warp_evidence,
    warp_image,
    warp_mask,
)


def test_image_mask_and_evidence_share_geometry_and_preserve_decision_metadata() -> None:
    height, width = 6, 8
    xx = np.broadcast_to(np.arange(width, dtype=np.float32), (height, width))
    decision = xx - 3.25
    mask = decision >= 0.0
    evidence = ForegroundEvidence(
        mask,
        decision,
        confidence=0.8,
        method="grayscale",
        warnings=("source evidence",),
        threshold=12.0,
    )
    matrix = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    transform = ProjectiveTransform2D(matrix, np.linalg.inv(matrix))
    result = PageAlignmentResult(
        transform,
        (width, height),
        PageAlignmentDiagnostics("projective", 0.0, 0.0),
    )
    image = np.broadcast_to((xx * 10).astype(np.uint8), (height, width)).copy()

    warped_image = warp_image(Image.fromarray(image), result)
    warped_mask = warp_mask(mask, result)
    warped_evidence = warp_evidence(evidence, result)

    assert warped_image.size == result.output_size
    assert warped_mask.shape == warped_evidence.mask.shape == (height, width)
    assert warped_evidence.decision_field.shape == warped_evidence.mask.shape
    assert np.array_equal(warped_mask, warped_evidence.mask)
    assert np.array_equal(warped_evidence.mask, warped_evidence.decision_field >= 0.0)
    assert np.isfinite(warped_evidence.decision_field).all()
    assert warped_evidence.decision_field[2, 4] == np.float32(0.25)
    assert warped_evidence.confidence == evidence.confidence
    assert warped_evidence.method == evidence.method
    assert warped_evidence.warnings == evidence.warnings
    assert warped_evidence.threshold == evidence.threshold
    assert not warped_evidence.mask.flags.writeable
    assert not warped_evidence.decision_field.flags.writeable
    assert len(components(warped_evidence.mask)) == 1


def test_identity_warp_preserves_continuous_evidence_values() -> None:
    decision = np.array([[-1.0, -0.2, 0.0], [0.1, 0.8, 1.2]], dtype=np.float32)
    evidence = ForegroundEvidence(decision >= 0.0, decision, 1.0, "dark")
    identity = np.eye(3)
    result = PageAlignmentResult(
        ProjectiveTransform2D(identity, identity),
        (3, 2),
        PageAlignmentDiagnostics("identity", 0.0, 1.0),
    )

    warped = warp_evidence(evidence, result)

    assert np.array_equal(warped.decision_field, decision)
    assert np.array_equal(warped.mask, evidence.mask)
