"""Exercise the public instructions in a clean directory, without model downloads."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_paper_reproduction(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "review" / "reproduce.py")],
                   cwd=tmp_path, check=True, timeout=180)
    out = tmp_path / "reproduction"
    with (out / "matched.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert [(r["encoder"], r["task"], int(r["geometry"]), int(r["pixel_flips"]),
             int(r["open_cases"])) for r in rows] == [
        ("Learned", "MNIST", 26, 59, 142), ("Learned", "Fashion", 28, 105, 58),
        ("PCA", "MNIST", 189, 22, 14), ("PCA", "Fashion", 174, 24, 5)]
    for row in rows:
        assert int(row["correct"]) == sum(int(row[k]) for k in
                                         ("circuit_4096", "pixel_flips", "open_cases"))

    with (out / "paired.csv").open(newline="") as stream:
        paired = list(csv.DictReader(stream))
    assert len(paired) == 8
    assert [(int(r["cap"]), int(r["circuit"]), int(r["fidelity"])) for r in paired] == [
        (4096, 187, 187), (4096, 158, 153), (4096, 318, 292), (4096, 278, 256),
        (64, 19, 6), (256, 32, 23), (1024, 47, 41), (4096, 63, 56)]
    assert [(float(r["low_pp"]), float(r["high_pp"])) for r in paired] == [
        (0, 0), (.25, 2.5), (3.75, 9.75), (2.5, 9),
        (1.75, 5), (1, 3.75), (.25, 3), (.5, 3)]
    assert len(json.loads((out / "inputs.json").read_text())) == 4
    for figure in (ROOT / "review" / "figures").glob("*.pdf"):
        data = (out / figure.name).read_bytes()
        assert data.startswith(b"%PDF-")
        if figure.name == "overview_of_verihyq.pdf":
            assert data == figure.read_bytes()
