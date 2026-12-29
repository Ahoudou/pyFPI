import csv
import json

from pyFPI.cli import main


def test_cli_synthetic_and_inspect_end_to_end(tmp_path, capsys):
    plate_path = tmp_path / "plate.png"
    out_dir = tmp_path / "audit_out"

    rc_syn = main(["synthetic", str(plate_path), "--pixels-per-mm", "10.0", "--seed", "7"])
    assert rc_syn == 0
    assert plate_path.exists()

    rc_insp = main(
        [
            "inspect",
            str(plate_path),
            "--part-id",
            "AERO-BRACKET-12",
            "--inspector",
            "M. A. Adamou",
            "--pixels-per-mm",
            "10.0",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_insp == 0

    captured = capsys.readouterr().out
    assert "AERO-BRACKET-12: 2 indications (1 linear, 1 rounded)" in captured

    assert (out_dir / "annotated.png").exists()
    csv_file = out_dir / "indications.csv"
    json_file = out_dir / "report.json"
    assert csv_file.exists()
    assert json_file.exists()

    with csv_file.open(encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["id", "kind", "length_mm", "width_mm", "aspect_ratio", "center_x", "center_y"]
    assert len(rows) == 3  # header + 2 indications
    assert rows[1][1] == "LINEAR"
    assert rows[2][1] == "ROUNDED"

    data = json.loads(json_file.read_text(encoding="utf-8"))
    assert data["part_id"] == "AERO-BRACKET-12"
    assert data["inspector"] == "M. A. Adamou"
    assert data["total_indications"] == 2
    assert "PT Level 2 or Level 3" in data["verification_note"]
