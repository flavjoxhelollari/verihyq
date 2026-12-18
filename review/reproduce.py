"""Replay the example and regenerate the reported comparisons from public records."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from figures import CAPS, ROOT, TASKS, records, subdivision


def require(condition, message):
    if not condition:
        raise ValueError(message)


def accepted(row, cap):
    """A first-box witness can never be a successful proof."""
    return (row["correct"] == "1" and row["outcome"] == "certified"
            and 1 <= int(row["completed"]) <= cap)


def pairs(rows, inputs):
    """Join both methods to one image group without using original image IDs."""
    groups = {}
    for row in inputs:
        key = row["case"]
        group = (int(row["stratum"]), int(row["image_group"]))
        require(groups.setdefault(key, group) == group, "Conflicting image groups")
    expected = {(s, i): 5 for s in range(2) for i in range(40)}
    require(Counter(groups.values()) == expected, "Expected five checkpoints per image")
    paired = defaultdict(dict)
    for row in rows:
        key, family = row["case"], row["family"]
        require(key in groups and family not in paired[key], "Unknown or duplicate case")
        require(row["correct"] in {"0", "1"}, "Invalid correctness indicator")
        require(row["outcome"] in {"certified", "angle_witness", "unresolved"}, "Bad outcome")
        if row["outcome"] == "certified":
            require(1 <= int(row["completed"]) <= 4096, "Bad completion count")
        else:
            require(not row["completed"], "Completion count on a non-certificate")
        paired[key][family] = row
    require(set(groups) == set(paired), "Missing cases")
    for key, pair in paired.items():
        require(set(pair) == {"C", "F"}, "Unpaired decision")
        require(pair["C"]["correct"] == pair["F"]["correct"], "Different predictions")
        require({r["outcome"] for r in pair.values()} != {"certified", "angle_witness"},
                "Inconsistent proof and witness")
    return groups, paired


def compare(groups, matched, cap, rng):
    # Aggregate the five checkpoint differences before stratified image resampling.
    delta = np.zeros((2, 40), dtype=int)
    counts = Counter()
    for key, pair in matched.items():
        c, f = int(accepted(pair["C"], cap)), int(accepted(pair["F"], cap))
        delta[groups[key]] += c - f
        counts["circuit"] += c
        counts["fidelity"] += f
        counts["circuit_only"] += c * (1 - f)
        counts["fidelity_only"] += f * (1 - c)
    scale = 100 / len(matched)
    draws = sum(rng.choice(v, size=(4000, 40)).sum(axis=1) for v in delta)
    lo, hi = np.quantile(draws * scale, [.025, .975])
    return dict(cap=cap, **counts, gain_pp=delta.sum() * scale,
                low_pp=round(float(lo), 5), high_pp=round(float(hi), 5))


def compute():
    source = records("subdivision.csv")
    inputs = records("data/input_outcomes.csv")
    require(len(inputs) == 1600 and len(source) == 3200, "Unexpected record count")
    tables, comparisons = [], []
    for encoder in ("Learned", "PCA"):
        for task in TASKS:
            def select(frame):
                return [r for r in frame if (r["encoder"], r["task"]) == (encoder, task)]
            flags = select(inputs)
            require(len(flags) == 400, "Expected one input outcome per case")
            groups, matched = pairs(select(source), flags)
            totals, _ = subdivision(source, encoder, task)
            correct = geometry = flips = 0
            for row in flags:
                c = matched[row["case"]]["C"]
                valid = int(c["correct"])
                g, flip = int(row["geometry"]), int(row["pixel_flip"])
                require(0 <= g <= int(accepted(c, 1)), "Inconsistent geometry flag")
                require(0 <= flip <= valid - int(accepted(c, 4096)), "Inconsistent pixel flip")
                correct += valid
                geometry += g
                flips += flip
            result = compare(groups, matched, 4096, np.random.default_rng(20261123))
            require(result["circuit"] == totals["C"][-1] and
                    result["fidelity"] == totals["F"][-1], "Figure and table disagree")
            comparisons.append(dict(encoder=encoder, task=task, **result))
            tables.append(dict(encoder=encoder, task=task, correct=correct,
                               geometry=geometry, fidelity_1=totals["F"][0],
                               circuit_1=totals["C"][0], fidelity_4096=result["fidelity"],
                               circuit_4096=result["circuit"], pixel_flips=flips,
                               open_cases=correct - result["circuit"] - flips))
    eight = records("data/eight_qubit.csv")
    groups, matched = pairs(eight, eight)
    rng = np.random.default_rng(20261120)
    for cap in CAPS[1:]:
        comparisons.append(dict(encoder="Learned-8q", task="MNIST",
                                **compare(groups, matched, cap, rng)))
    return tables, comparisons


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduction"))
    dest = parser.parse_args().out.resolve()
    require(dest not in (ROOT.parent, ROOT, ROOT / "figures", ROOT / "data"),
            "Choose a separate output folder")
    dest.mkdir(parents=True, exist_ok=True)

    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / script), *args], cwd=dest, check=True)

    run("checks.py")
    run("example.py")
    run("verihyq_decision_checker.py", "example_trace.json")
    tables, comparisons = compute()
    write_rows(dest / "matched.csv", tables)
    write_rows(dest / "paired.csv", comparisons)
    for script in ("overview.py", "proof_diagram.py", "figures.py"):
        run(script)
    paths = ("subdivision.csv", "data/input_outcomes.csv", "data/eight_qubit.csv", "scaling.csv")
    manifest = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    (dest / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print((dest / "matched.csv").read_text(encoding="utf-8"))
    print((dest / "paired.csv").read_text(encoding="utf-8"))
    print("Saved verified example, tables and figures to", dest)


if __name__ == "__main__":
    main()
