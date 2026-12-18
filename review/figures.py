"""Regenerate subdivision and width figures from the two review CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#152C42", "#405569", "#DCE4EA"
BLUE, ORANGE = "#006B9A", "#AB440D"
TASKS = ("MNIST", "Fashion")
NAMES = ("MNIST  3 vs 8", "Fashion-MNIST  top vs shirt")
CAPS = (1, 64, 256, 1024, 4096)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def records(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def subdivision(rows, encoder, task):
    pairs = {}
    for r in rows:
        if (r["encoder"], r["task"]) != (encoder, task):
            continue
        pair = pairs.setdefault(r["case"], {})
        key = r["family"]
        if key in pair or r["outcome"] not in {"certified", "unresolved", "angle_witness"}:
            raise ValueError("Duplicate or invalid case")
        pair[key] = r
    if len(pairs) != 400:
        raise ValueError("Expected 400 pairs")
    totals = {m: [0] * len(CAPS) for m in ("C", "F")}
    upper = 0
    for p in pairs.values():
        if set(p) != set(totals) or p["C"]["correct"] != p["F"]["correct"]:
            raise ValueError("Unpaired decisions")
        if p["C"]["correct"] != "1":
            continue
        witness = any(r["outcome"] == "angle_witness" for r in p.values())
        upper += int(not witness)
        for m, r in p.items():
            if r["outcome"] == "certified":
                done = int(r["completed"])
                if witness or not 1 <= done <= CAPS[-1]:
                    raise ValueError("Inconsistent certificate")
                for i, cap in enumerate(CAPS):
                    totals[m][i] += int(done <= cap)
    return totals, upper


def legend(fig, circuit, ceiling=False):
    items = [Line2D([], [], color=BLUE, lw=1.6, marker="o", ms=5, label=circuit),
             Line2D([], [], color=ORANGE, lw=1.45, ls="--", marker="s", ms=4.4,
                    mfc="white", mew=1.15, label="Fidelity")]
    if ceiling:
        items.append(Line2D([], [], color=MUTED, ls=(0, (2, 2)), lw=1.1,
                            label="Upper bound on the angle region"))
        for h in items[:2]:
            h.set_linestyle("None")
    fig.legend(handles=items, ncol=len(items), loc="upper center",
               frameon=False, bbox_to_anchor=(.51, 1), borderaxespad=.15,
               columnspacing=1.7, handlelength=1.7, handletextpad=.45)


def budget_figure(rows):
    fig, axs = plt.subplots(2, 2, figsize=(7.35, 4.05))
    fig.subplots_adjust(left=.092, right=.887, top=.79, bottom=.135,
                        wspace=.65, hspace=.65)
    legend(fig, "Circuit", True)
    for i, enc in enumerate(("Learned", "PCA")):
        for j, task in enumerate(TASKS):
            ax = axs[i, j]
            t, upper = subdivision(rows, enc, task)
            if not i:
                ax.text(.635, 1.39, NAMES[j], ha="center", transform=ax.transAxes,
                        weight="bold", fontsize=10)
            ax.text(0, 1.085, enc + " encoder", transform=ax.transAxes,
                    fontsize=8.7, weight="bold")
            ax.axvline(upper, ls=(0, (2, 2)), lw=1.05, color=MUTED)
            ax.set_xlim((0, 205) if not i else (150, 350))
            ax.set_xticks(range(0, 201, 50) if not i else range(150, 351, 50))
            ax.set_ylim(4.48, -.48)
            ax.set_yticks(range(5), [f"{c:,}" for c in CAPS])
            ax.tick_params(labelsize=8)
            ax.grid(axis="x", color=GRID, lw=.6)
            ax.set_axisbelow(True)
            for k, (a, b) in enumerate(zip(t["C"], t["F"])):
                ax.plot([a, b], [k, k], lw=1.8, color="#9CAFBF")
                ax.plot(b, k, "s", ms=5.5, mfc="white", mec=ORANGE, mew=1.15)
                ax.plot(a, k, "o", ms=4.25, color=BLUE, mec="white", mew=.4)
            for x, family, name, col in [(1.065, "C", "Circ.", BLUE),
                                          (1.245, "F", "Fid.", ORANGE)]:
                ax.text(x, 1.085, name, ha="center", transform=ax.transAxes,
                        fontsize=8, weight="bold", color=col)
                for k, v in enumerate(t[family]):
                    ax.text(x, k, str(v), transform=ax.get_yaxis_transform(),
                            va="center", ha="center", fontsize=8.25, color=col,
                            weight="bold" if v == max(t["C"][k], t["F"][k]) else "normal")
    fig.text(.011, .466, "Evaluation cap", rotation=90, va="center", ha="center")
    fig.text(.5, .014, "Correct and certified cases (out of 400)", ha="center")
    return fig


def width_figure(rows):
    fig, axs = plt.subplots(2, 2, figsize=(7.35, 3.72))
    fig.subplots_adjust(left=.099, right=.922, top=.797, bottom=.14,
                        wspace=.365, hspace=.37)
    legend(fig, "Matrix-free Circuit")
    for i, radius in enumerate(("0.1", "0.5")):
        for j, task in enumerate(TASKS):
            ax = axs[i, j]
            d = sorted((r for r in rows if r["task"] == task and r["radius"] == radius),
                       key=lambda r: int(r["qubits"]))
            xs = [int(r["qubits"]) for r in d]
            if xs != [4, 6, 8, 10, 12]:
                raise ValueError("Incomplete width series")
            if not i:
                ax.set_title(NAMES[j], fontsize=10, weight="bold", pad=8)
            ax.set(xlim=(3.75, 12.25), ylim=(-5, 105), xticks=xs,
                   yticks=[0, 25, 50, 75, 100])
            ax.tick_params(labelsize=8, pad=3)
            ax.grid(axis="y", color=GRID, lw=.6)
            ax.set_axisbelow(True)
            ax.text(.04, .085 if not i else .81, "Radius " + radius, transform=ax.transAxes,
                    weight="bold", fontsize=8.6)
            for method, color, mark, style in [("fidelity", ORANGE, "s", "--"),
                                                ("circuit", BLUE, "o", "-")]:
                ys = [100 * int(r[method]) / int(r["cases"]) for r in d]
                ax.plot(xs, ys, color=color, marker=mark, lw=1.55, ls=style,
                        ms=4.7 if mark=="o" else 5.1, mec="white" if mark=="o" else color,
                        mfc=color if mark=="o" else "white", mew=.5 if mark=="o" else 1.1)
                if i and not j and mark=="s":
                    continue
                both = i == 1 and j == 0
                dy = (5 if mark=="o" else -5) if i and j else 0
                ax.annotate(("1.25%" if ys[-1] == 1.25 else f"{ys[-1]:.1f}%") if not both else "Both 0%",
                            xy=(12, ys[-1]), xytext=(7, dy), textcoords="offset points",
                            va="center", fontsize=8, weight="bold", color=INK if both else color)
    fig.text(.014, .47, "Certified accuracy (%)", rotation=90, va="center", ha="center")
    fig.text(.5, .026, "Qubits", ha="center")
    return fig


if __name__ == "__main__":
    for fig, name in [(budget_figure(records("subdivision.csv")), "pca_subdivision"),
                      (width_figure(records("scaling.csv")), "scaling_by_radius")]:
        fig.savefig(name + ".pdf", metadata={"CreationDate": None})
        fig.savefig(name + ".png", dpi=180)
        plt.close(fig)
