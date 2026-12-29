"""NDT acceptance criteria and indication grouping rules (ISO 3452 / ASTM E1417)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .vision import Indication


@dataclass(frozen=True)
class AcceptanceCriteria:
    """Configurable PT acceptance thresholds in millimeters."""

    relevant_min_mm: float = 1.5
    max_linear_mm: float = 0.0  # Aerospace PT typically rejects any confirmed linear crack
    max_rounded_mm: float = 3.0
    max_aligned_group_mm: float = 6.0
    aligned_spacing_mm: float = 2.0


@dataclass(frozen=True)
class EvaluationSummary:
    """Result of evaluating detected indications against :class:`AcceptanceCriteria`."""

    disposition: str  # "ACCEPT" or "REVIEW_REQUIRED"
    relevant_count: int
    rejectable_ids: list[int]
    reasons: list[str]


def center_distance_mm(a: Indication, b: Indication, pixels_per_mm: float) -> float:
    """Euclidean distance in millimeters between two indication centers."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive.")
    dx = a.center_px[0] - b.center_px[0]
    dy = a.center_px[1] - b.center_px[1]
    return math.hypot(dx, dy) / pixels_per_mm


def evaluate_indications(
    indications: list[Indication],
    pixels_per_mm: float = 10.0,
    criteria: AcceptanceCriteria | None = None,
) -> EvaluationSummary:
    """Evaluate indications against PT acceptance rules and return a disposition."""
    rules = criteria or AcceptanceCriteria()
    relevant = [ind for ind in indications if ind.length_mm >= rules.relevant_min_mm]

    rejectable: list[int] = []
    reasons: list[str] = []

    for ind in relevant:
        if ind.kind == "LINEAR" and ind.length_mm > rules.max_linear_mm:
            rejectable.append(ind.id)
            reasons.append(
                f"Indication #{ind.id}: LINEAR ({ind.length_mm:.2f} mm > {rules.max_linear_mm:.2f} mm)"
            )
        elif ind.kind == "ROUNDED" and ind.length_mm > rules.max_rounded_mm:
            rejectable.append(ind.id)
            reasons.append(
                f"Indication #{ind.id}: ROUNDED ({ind.length_mm:.2f} mm > {rules.max_rounded_mm:.2f} mm)"
            )

    # Check closely spaced pairs that exceed aligned/clustered limits
    for i in range(len(relevant)):
        for j in range(i + 1, len(relevant)):
            a, b = relevant[i], relevant[j]
            gap_mm = center_distance_mm(a, b, pixels_per_mm)
            combined_span = gap_mm + (a.length_mm + b.length_mm) / 2.0
            if gap_mm <= rules.aligned_spacing_mm and combined_span > rules.max_aligned_group_mm:
                for item in (a, b):
                    if item.id not in rejectable:
                        rejectable.append(item.id)
                reasons.append(
                    f"Cluster #{a.id}+#{b.id}: span {combined_span:.2f} mm > {rules.max_aligned_group_mm:.2f} mm"
                )

    disposition = "REVIEW_REQUIRED" if rejectable else "ACCEPT"
    return EvaluationSummary(
        disposition=disposition,
        relevant_count=len(relevant),
        rejectable_ids=sorted(rejectable),
        reasons=reasons,
    )