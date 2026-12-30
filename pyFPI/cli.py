"""Command-line interface for ``pyfpi``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .calibration import calibrate_from_marker, calibrate_from_points
from .capture import ImageFileSource
from .metrics import AcceptanceCriteria
from .report import build_report, save_report_bundle
from .synthetic import generate_fpi_plate
from .vision import analyze_fpi_frame, check_ambient_darkness


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyfpi",
        description="Fluorescent Penetrant Inspection (FPI) capture and sizing assistant.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pyfpi inspect <image>
    p_insp = sub.add_parser("inspect", help="Analyze an FPI image and export an audit bundle.")
    p_insp.add_argument("image", help="Path to an FPI image file (PNG, JPG, TIFF).")
    p_insp.add_argument("--part-id", default="UNSPECIFIED", help="Part or serial identifier.")
    p_insp.add_argument("--inspector", default="UNSPECIFIED", help="Inspector name or ID.")
    p_insp.add_argument(
        "--pixels-per-mm", type=float, default=10.0, help="Calibration scale (pixels per mm)."
    )
    p_insp.add_argument(
        "--min-length-mm", type=float, default=0.5, help="Minimum indication length to report."
    )
    p_insp.add_argument(
        "--out-dir", default="fpi_report", help="Output directory for annotated PNG, CSV, and JSON."
    )
    p_insp.add_argument(
        "--hsv-lower",
        nargs=3,
        type=int,
        default=[25, 25, 85],
        metavar=("H", "S", "V"),
        help="Lower HSV bound for fluorescent dye segmentation (default: 25 25 85).",
    )
    p_insp.add_argument(
        "--hsv-upper",
        nargs=3,
        type=int,
        default=[105, 255, 255],
        metavar=("H", "S", "V"),
        help="Upper HSV bound for fluorescent dye segmentation (default: 105 255 255).",
    )
    p_insp.add_argument(
        "--relevant-min-mm",
        type=float,
        default=1.5,
        help="Minimum indication length (mm) considered relevant (default: 1.5).",
    )
    p_insp.add_argument(
        "--max-linear-mm",
        type=float,
        default=0.0,
        help="Maximum allowable linear indication length in mm (default: 0.0).",
    )
    p_insp.add_argument(
        "--max-rounded-mm",
        type=float,
        default=3.0,
        help="Maximum allowable rounded indication length in mm (default: 3.0).",
    )

    # pyfpi synthetic <out_path>
    p_syn = sub.add_parser("synthetic", help="Generate a synthetic UV-A FPI test image.")
    p_syn.add_argument("out_path", help="Destination PNG file path.")
    p_syn.add_argument("--pixels-per-mm", type=float, default=10.0, help="Scale in pixels/mm.")
    p_syn.add_argument("--seed", type=int, default=42, help="Random seed for noise.")

    # pyfpi calibrate
    p_cal = sub.add_parser("calibrate", help="Compute pixels-per-mm scale from ruler points or a marker.")
    p_cal.add_argument("--known-mm", type=float, required=True, help="Known physical length in mm.")
    p_cal.add_argument("--p1", nargs=2, type=float, metavar=("X1", "Y1"), help="First ruler pixel coordinate.")
    p_cal.add_argument("--p2", nargs=2, type=float, metavar=("X2", "Y2"), help="Second ruler pixel coordinate.")
    p_cal.add_argument("--image", help="Image containing a bright reference marker (if not using --p1/--p2).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "synthetic":
        _, defects = generate_fpi_plate(
            pixels_per_mm=args.pixels_per_mm,
            seed=args.seed,
            save_path=args.out_path,
        )
        print(f"Generated {args.out_path} with {len(defects)} ground-truth defects.")
        return 0

    if args.command == "inspect":
        with ImageFileSource(args.image) as src:
            frame = src.read()
        _, _, ambient_warning = check_ambient_darkness(frame)
        warnings = [ambient_warning] if ambient_warning else []
        if ambient_warning:
            print(f"WARNING: {ambient_warning}")

        annotated, indications = analyze_fpi_frame(
            frame,
            pixels_per_mm=args.pixels_per_mm,
            min_length_mm=args.min_length_mm,
            hsv_lower=tuple(args.hsv_lower),
            hsv_upper=tuple(args.hsv_upper),
        )
        criteria = AcceptanceCriteria(
            relevant_min_mm=args.relevant_min_mm,
            max_linear_mm=args.max_linear_mm,
            max_rounded_mm=args.max_rounded_mm,
        )
        report = build_report(
            indications,
            part_id=args.part_id,
            inspector=args.inspector,
            pixels_per_mm=args.pixels_per_mm,
            criteria=criteria,
            warnings=warnings,
        )
        paths = save_report_bundle(report, annotated, args.out_dir)
        print(
            f"Part {report.part_id}: {report.total_indications} indications "
            f"({report.linear_count} linear, {report.rounded_count} rounded) "
            f"-> {report.disposition}"
        )
        print(f"Saved report bundle to {Path(args.out_dir).resolve()} ({paths['json'].name})")
        return 0

    if args.command == "calibrate":
        if args.p1 and args.p2:
            cal = calibrate_from_points(tuple(args.p1), tuple(args.p2), known_mm=args.known_mm)
        elif args.image:
            with ImageFileSource(args.image) as src:
                frame = src.read()
            cal = calibrate_from_marker(frame, known_marker_mm=args.known_mm)
        else:
            parser.error("calibrate requires either --p1 X1 Y1 --p2 X2 Y2 or --image PATH")
        print(f"Scale: {cal.pixels_per_mm} px/mm ({cal.mm_per_pixel} mm/px) via {cal.method}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
