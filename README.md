# pyFPI

![Tests](https://github.com)

**Python toolkit for Fluorescent Penetrant Inspection (FPI) capture, millimeter indication sizing, and ISO 3452 / ASTM E1417 audit reporting.**

`pyFPI` provides a modular computer-vision assistant for Non-Destructive Testing (NDT) workflows under 365 nm UV-A illumination—bridging industrial camera acquisition (`pyGigEVision` / `OpenCV`) with deterministic geometry classification and traceable inspection reports.

> **NDT Compliance Note:** `pyFPI` is a computer-vision measurement and reporting aid. Final indication evaluation and part acceptance always require verification by a certified **PT Level 2 or Level 3 inspector** per **ISO 3452** or **ASTM E1417**.

---

## Features

- **Unified Acquisition (`pyFPI.capture`)**: Stream frames identically from GigE Vision booth cameras (`pyGigEVision`, including 16-bit monochrome normalization), local USB cameras (`OpenCV`), or offline image folders.
- **Spatial Pixel-to-mm Calibration (`pyFPI.calibration`)**: Computes `pixels_per_mm` from two ruler endpoints or automatically from a reference calibration marker.
- **UV-A Fluorescence Segmentation & Sizing (`pyFPI.vision`)**: Isolates yellow-green fluorescent bleed-out in HSV color space, fits rotated minimum-area bounding boxes (`cv2.minAreaRect`), and classifies indications in millimeters (`LINEAR` when `length > 3 × width`, otherwise `ROUNDED`).
- **Acceptance Criteria & Cluster Rules (`pyFPI.metrics`)**: Evaluates indications against configurable millimeter thresholds (`relevant_min_mm`, `max_linear_mm`, `max_rounded_mm`, and closely spaced `aligned_spacing_mm` groups).
- **Auditable Report Bundles (`pyFPI.report` & `pyfpi` CLI)**: Exports `annotated.png`, `indications.csv`, and `report.json` with part ID, inspector metadata, UTC timestamps, and disposition summary.
- **Offline Synthetic Test Plate Generator (`pyFPI.synthetic`)**: Generates realistic UV-A illuminated test panels with known ground-truth linear and rounded defects for offline calibration and unit testing.

---

## Installation

```bash
git clone https://github.com/Ahoudou/pyFPI.git
cd pyFPI
pip install -e .
```

For GigE Vision industrial camera support:

```bash
pip install pyGigEVision
```

---

## Quick Start

### 1. Spatial Calibration (`pyfpi calibrate`)

Compute `pixels_per_mm` from a ruler (`--p1` and `--p2` in pixels) or from a reference calibration marker:

```bash
pyfpi calibrate --known-mm 10.0 --p1 100 200 --p2 250 200
pyfpi calibrate --known-mm 10.0 --image marker.png
```

### 2. Command-Line Interface (`pyfpi inspect`)

Generate a synthetic UV-A test plate and run an inspection audit:

```bash
pyfpi synthetic samples/plate_01.png --pixels-per-mm 10.0
pyfpi inspect samples/plate_01.png --part-id "TURBINE-BLADE-04" --inspector "M. A. Adamou" --out-dir reports/
```

This creates three files inside `reports/`:
- `annotated.png` — visual overlay with bounding boxes and millimeter measurements
- `indications.csv` — tabular indication dimensions and coordinates
- `report.json` — structured inspection audit log and disposition (`ACCEPT` or `REVIEW_REQUIRED`)

### 3. Python API

```python
from pyFPI import (
    AcceptanceCriteria,
    ImageFileSource,
    analyze_fpi_frame,
    build_report,
    save_report_bundle,
)

with ImageFileSource("samples/plate_01.png") as src:
    frame = src.read()

annotated, indications = analyze_fpi_frame(frame, pixels_per_mm=10.0)
report = build_report(
    indications,
    part_id="WING-SPAR-01",
    inspector="M. A. Adamou",
    pixels_per_mm=10.0,
    criteria=AcceptanceCriteria(max_linear_mm=0.0, max_rounded_mm=3.0),
)
save_report_bundle(report, annotated, out_dir="reports/")
print(report.disposition, report.evaluation.reasons)
```

---

## Running Tests

```bash
python -m pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE.txt) for details.
