"""Fidelity baseline for a supplied angle enclosure. No shifted queries."""
import numpy as np

from verihyq_decision import geometry_Dstar


def fidelity_evaluator(model, center, label, width, radius):
    logits = model.logits(center)[0]
    distance = geometry_Dstar(radius, width)
    bounds, anchor = {}, {}
    for rival in range(model.K):
        if rival == label:
            continue
        gap = float(logits[label]-logits[rival])
        bias = model.b[label]-model.b[rival]
        spread = float(np.abs(model.W[label]-model.W[rival]).sum())
        anchor[rival] = {"gap": gap}
        if spread == 0:
            bounds[rival] = bias
        else:
            lower, upper = bias-spread, bias+spread
            p = np.clip((gap-lower)/(upper-lower), 0, 1)
            amplitude = max(0., np.sqrt(p)*np.sqrt(max(0., 1-distance**2))-np.sqrt(1-p)*distance)
            bounds[rival] = lower+(upper-lower)*amplitude**2-1e-10
    return bounds, anchor
