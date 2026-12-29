import pytest

from pyFPI.metrics import AcceptanceCriteria, center_distance_mm, evaluate_indications
from pyFPI.report import build_report
from pyFPI.vision import Indication


def _ind(idx: int, kind: str, length_mm: float, center_px: tuple[int, int] = (50, 50)) -> Indication:
    return Indication(
        id=idx,
        kind=kind,
        length_mm=length_mm,
        width_mm=0.5 if kind == "LINEAR" else length_mm,
        aspect_ratio=round(length_mm / 0.5, 2) if kind == "LINEAR" else 1.0,
        center_px=center_px,
        bbox_px=(center_px[0], center_px[1], 10, 10),
    )


def test_accept_when_only_small_rounded_indication():
    summary = evaluate_indications([_ind(1, "ROUNDED", 2.0)], pixels_per_mm=10.0)
    assert summary.disposition == "ACCEPT"
    assert summary.relevant_count == 1
    assert summary.rejectable_ids == []


def test_non_relevant_micro_indications_ignored():
    # Below default 1.5 mm relevant threshold
    summary = evaluate_indications([_ind(1, "LINEAR", 1.0)], pixels_per_mm=10.0)
    assert summary.disposition == "ACCEPT"
    assert summary.relevant_count == 0


def test_linear_above_limit_triggers_review():
    summary = evaluate_indications([_ind(1, "LINEAR", 4.5)], pixels_per_mm=10.0)
    assert summary.disposition == "REVIEW_REQUIRED"
    assert summary.rejectable_ids == [1]
    assert "LINEAR" in summary.reasons[0]


def test_closely_spaced_rounded_cluster_triggers_review():
    # Two 2.8 mm rounded indications 1.5 mm apart -> combined span 4.3 mm > 4.0 mm limit
    criteria = AcceptanceCriteria(max_rounded_mm=3.0, aligned_spacing_mm=2.0, max_aligned_group_mm=4.0)
    inds = [
        _ind(1, "ROUNDED", 2.8, center_px=(100, 100)),
        _ind(2, "ROUNDED", 2.8, center_px=(115, 100)),  # 15 px / 10 px/mm = 1.5 mm apart
    ]
    summary = evaluate_indications(inds, pixels_per_mm=10.0, criteria=criteria)
    assert summary.disposition == "REVIEW_REQUIRED"
    assert summary.rejectable_ids == [1, 2]
    assert "Cluster #1+#2" in summary.reasons[0]


def test_build_report_embeds_evaluation_and_invalid_scale():
    report = build_report([_ind(1, "LINEAR", 5.0)], part_id="WING-SPAR-01", pixels_per_mm=10.0)
    assert report.disposition == "REVIEW_REQUIRED"
    assert report.evaluation.rejectable_ids == [1]

    with pytest.raises(ValueError, match="pixels_per_mm"):
        center_distance_mm(_ind(1, "ROUNDED", 2.0), _ind(2, "ROUNDED", 2.0), pixels_per_mm=0)
