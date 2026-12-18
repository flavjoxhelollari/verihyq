"""Small deterministic example of proof construction and independent replay."""
from pathlib import Path
import numpy as np

from fidelity import fidelity_evaluator
from verihyq_decision import Model, make_trace, save_json, split_trace
from verihyq_decision_checker import check_split, check_trace


def toy():
    # x in [0,1]^2, x0=(1/2,1/2), radius 0.275, angles 4*(x-x0).
    # The operator norm of 4I is 4, hence the angle radius is 1.1.
    model = Model([[0., 1.], [0., 0.]], [0., 0.], theta=np.zeros((1, 2, 3)))
    width = np.full(2, 1.1)
    return model, np.zeros(2), 0, width, width, 1.1


def main():
    model, a, y, u, v, d = toy()
    print("Fidelity lower bound", fidelity_evaluator(model, a, y, u, d)[0][1])
    single = make_trace(model, a, y, u, v, d)
    print("Circuit at anchor", check_trace(single))
    tree = split_trace(model, a, y, u, v, d, split_rule="widest", max_boxes=256)
    if tree is None:
        raise RuntimeError("Subdivision did not certify this region")
    print("Circuit after subdivision", check_split(tree))
    dest = Path("example_trace.json")
    save_json(tree, dest)
    print("Saved", dest)


if __name__ == "__main__":
    main()
