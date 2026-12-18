"""VeriHyQ decision-level certificates for product-R_y hybrid classifiers.

Producer side.  It computes, for a fixed trained circuit and an angle region
    R = { a' : -u <= a' - a <= v,  ||a' - a||_2 <= d },
the rival-gap allowances admitted by rule R-Gap* of the paper:

    (i)   Theorem 4.2       spec/comm/taylor, Euclidean and box forms
    (ii)  Proposition 4.3   spread * D_*  (exact geometry on the intersection of a box and ball)
    (iii) eq. (signed-taylor)  signed first-order rule + 1/2 w^T Q w
    (iv)  Proposition 4.4   exact per-axis loss + mixed remainder

It also implements angle-region splitting (derived rule R-Split) and writes
machine-readable decision traces that verihyq_decision_checker.py replays
independently in outward-rounded interval arithmetic.

The default circuit follows the paper: product R_y(a_i)|0> encoding, L layers
of per-qubit R_y R_z R_y rotations followed by a CNOT ring, Z features and an
affine readout.  Pass `unitary` to `Model` to use another (noiseless) circuit,
for example the unitary of an archived checkpoint.
"""
from __future__ import annotations

import heapq
import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# Circuit simulation
# ----------------------------------------------------------------------------
_I2 = np.eye(2, dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)


def ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)


def _apply_1q(state, gate, i, q):
    # state: (2,)*q + (N,)
    state = np.tensordot(gate, state, axes=([1], [i]))
    return np.moveaxis(state, 0, i)


def _apply_cnot(state, c, t, q):
    state = state.copy()
    idx1 = [slice(None)] * (q + 1)
    idx1[c] = 1
    sub = state[tuple(idx1)]  # control = 1, target axis shifts if t > c
    tt = t if t < c else t - 1
    sub = np.flip(sub, axis=tt)
    state[tuple(idx1)] = sub
    return state


def circuit_unitary(theta: np.ndarray) -> np.ndarray:
    """theta has shape (L, q, 3).  Returns the 2^q x 2^q unitary.

    Qubit 0 is the most significant bit of the computational-basis index.
    """
    L, q, _ = theta.shape
    n = 2 ** q
    state = np.eye(n, dtype=complex).reshape((2,) * q + (n,))
    for l in range(L):
        for i in range(q):
            g = ry(theta[l, i, 2]) @ rz(theta[l, i, 1]) @ ry(theta[l, i, 0])
            state = _apply_1q(state, g, i, q)
        if q > 1:
            for i in range(q):
                state = _apply_cnot(state, i, (i + 1) % q, q)
    return state.reshape(n, n)


def z_diag(q: int) -> np.ndarray:
    """Row i holds the diagonal of Z_i in the computational basis."""
    idx = np.arange(2 ** q)
    return np.stack([1.0 - 2.0 * ((idx >> (q - 1 - i)) & 1) for i in range(q)])


def y_op(i: int, q: int) -> np.ndarray:
    m = np.array([[1.0 + 0j]])
    for k in range(q):
        m = np.kron(m, _Y if k == i else _I2)
    return m


def product_states(A: np.ndarray) -> np.ndarray:
    """Rows of A are angle vectors; returns encoded product states (N, 2^q)."""
    A = np.atleast_2d(A)
    N, q = A.shape
    out = np.ones((N, 1), dtype=complex)
    for i in range(q):
        v = np.stack([np.cos(A[:, i] / 2), np.sin(A[:, i] / 2)], axis=1)
        out = (out[:, :, None] * v[:, None, :]).reshape(N, -1)
    return out


# ----------------------------------------------------------------------------
# Model and rival constants
# ----------------------------------------------------------------------------
def opnorm_herm(M: np.ndarray) -> float:
    ev = np.linalg.eigvalsh((M + M.conj().T) / 2)
    return float(max(abs(ev[0]), abs(ev[-1])))


@dataclass
class Model:
    W: np.ndarray            # (K, q)
    b: np.ndarray            # (K,)
    theta: np.ndarray | None = None   # (L, q, 3)
    unitary: np.ndarray | None = None
    _consts: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.W = np.asarray(self.W, float)
        self.b = np.asarray(self.b, float)
        self.K, self.q = self.W.shape
        if self.unitary is None:
            self.unitary = circuit_unitary(np.asarray(self.theta, float))
        self.U = np.asarray(self.unitary, complex)
        self.Zd = z_diag(self.q)

    # features and logits at many angle vectors
    def features(self, A):
        psi = product_states(A) @ self.U.T
        p = np.abs(psi) ** 2
        return p @ self.Zd.T

    def logits(self, A):
        return self.features(A) @ self.W.T + self.b

    def rival_constants(self, y: int, j: int) -> dict:
        """Point-independent constants of Theorem 4.2 for the gap y - j."""
        key = (y, j)
        if key in self._consts:
            return self._consts[key]
        q = self.q
        dW = self.W[y] - self.W[j]
        h = dW @ self.Zd                                  # diagonal of H_yj
        Ht = self.U.conj().T @ (h[:, None] * self.U)      # U^dag H U
        G = [0.5 * y_op(i, q) for i in range(q)]
        D = [1j * (Gi @ Ht - Ht @ Gi) for Gi in G]
        Dn = np.array([opnorm_herm(Di) for Di in D])
        Q = np.zeros((q, q))
        for i in range(q):
            for k in range(i, q):
                C = 1j * (G[k] @ D[i] - D[i] @ G[k])
                Q[i, k] = Q[k, i] = opnorm_herm(C)
        spread = float(h.max() - h.min())
        R = 2.0 * float(np.abs(dW).sum())
        out = dict(spread=spread, R=R, Dn=Dn, Q=Q, dW=dW, db=float(self.b[y] - self.b[j]))
        self._consts[key] = out
        return out

    def anchor_values(self, a: np.ndarray, y: int) -> dict:
        """Center gaps and parameter-shift gaps f(a +- pi/2 e_i) for every rival."""
        q = self.q
        pts = [a] + [a + s * (math.pi / 2) * np.eye(q)[i] for i in range(q) for s in (1, -1)]
        Lg = self.logits(np.array(pts))
        res = {}
        for j in range(self.K):
            if j == y:
                continue
            g = Lg[:, y] - Lg[:, j]
            res[j] = dict(gap=float(g[0]), fplus=g[1::2].copy(), fminus=g[2::2].copy())
        return res


# ----------------------------------------------------------------------------
# Allowance sources (floating point; the checker re-derives them soundly)
# ----------------------------------------------------------------------------
def geometry_Dstar(d: float, w: np.ndarray) -> float:
    c = np.sort(np.minimum(np.asarray(w, float), math.pi) ** 2)[::-1]
    rem, logprod = d * d, 0.0
    for ci in c:
        t = min(ci, max(rem, 0.0))
        rem -= ci
        s2 = math.sin(math.sqrt(t) / 2) ** 2
        if s2 >= 1.0:
            return 1.0
        logprod += math.log1p(-s2)
    return math.sqrt(max(0.0, -math.expm1(logprod)))   # stable 1 - prod cos^2


def _one_minus_prod_cos2(w):
    s2 = np.sin(np.asarray(w, float) / 2) ** 2
    if np.any(s2 >= 1.0):
        return 1.0
    return float(-np.expm1(np.sum(np.log1p(-s2))))


def axis_loss(gap0, fp, fm, lo, hi):
    """Exact max of gap0 - f(a + t e_i) over t in [lo, hi] (Prop. 4.4)."""
    g = (fp - fm) / 2.0
    c = gap0 - (fp + fm) / 2.0
    phi = lambda t: c * (1 - math.cos(t)) - g * math.sin(t)
    best = max(phi(lo), phi(hi), 0.0 if lo <= 0 <= hi else -math.inf)
    if c != 0 or g != 0:
        t0 = math.atan2(-g, -c)
        for k in range(-2, 3):
            t = t0 + 2 * math.pi * k
            if lo <= t <= hi:
                best = max(best, c + math.hypot(c, g))
    return best


def allowances(consts: dict, anchor: dict, u, v, d) -> dict:
    """All R-Gap* sources for one rival under  E(d) /\\ B^pm(u, v)  at the anchor."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    w = np.maximum(u, v)
    spr, Dn, Q = consts["spread"], consts["Dn"], consts["Q"]
    fp, fm, gap0 = anchor["fplus"], anchor["fminus"], anchor["gap"]
    g = (fp - fm) / 2.0
    lamQ = float(np.linalg.eigvalsh(Q)[-1])
    M = Q.copy()
    np.fill_diagonal(M, 0.0)
    lamM = float(np.linalg.eigvalsh(M)[-1]) if len(M) > 1 else 0.0
    wc = np.minimum(w, math.pi)
    out = {
        "spec-euc": spr * min(1.0, d / 2.0),
        "spec-box": spr * math.sqrt(max(0.0, _one_minus_prod_cos2(wc))),
        "geom-exact": spr * geometry_Dstar(d, w),
        "comm-euc": float(np.linalg.norm(Dn)) * d,
        "comm-box": float(Dn @ w),
        "taylor-euc": float(np.linalg.norm(g)) * d + 0.5 * lamQ * d * d,
        "taylor-box": float(np.abs(g) @ w) + 0.5 * float(w @ Q @ w),
        "signed-taylor": float(np.maximum(g, 0) @ u + np.maximum(-g, 0) @ v) + 0.5 * float(w @ Q @ w),
    }
    lo, hi = -np.minimum(u, d), np.minimum(v, d)
    bvec = np.maximum(-lo, hi)
    A = sum(axis_loss(gap0, fp[i], fm[i], lo[i], hi[i]) for i in range(len(u)))
    out["axis"] = A + 0.5 * min(float(bvec @ M @ bvec), lamM * d * d)
    out["_lamQ"], out["_lamM"] = lamQ, lamM
    return out


SOURCE_SETS = {
    # Geometry, the earlier circuit rule and the full circuit rule
    "G": ["spec-euc", "spec-box", "geom-exact"],
    "P": ["spec-euc", "spec-box", "geom-exact", "comm-euc", "comm-box",
          "taylor-euc", "taylor-box", "signed-taylor"],
    "C": ["spec-euc", "spec-box", "geom-exact", "comm-euc", "comm-box",
          "taylor-euc", "taylor-box", "signed-taylor", "axis"],
}


def decide(model: Model, a, y, u, v, d, family="C"):
    """Returns (certified, margins, per-rival allowance dicts, anchor values)."""
    a = np.asarray(a, float)
    anc = model.anchor_values(a, y)
    margins, alls = {}, {}
    for j, av in anc.items():
        al = allowances(model.rival_constants(y, j), av, u, v, d)
        best = min(al[k] for k in SOURCE_SETS[family])
        margins[j] = av["gap"] - best
        alls[j] = al
    return all(m > 0 for m in margins.values()), margins, alls, anc


# ----------------------------------------------------------------------------
# Trace export (schema verihyq-decision/1)
# ----------------------------------------------------------------------------
def _up(x):
    """Round a nonnegative claimed bound upward slightly so that the checker's
    outward-rounded recomputation cannot exceed it through float error."""
    return float(np.nextafter(x * (1 + 1e-10) + 1e-14, np.inf))


def make_trace(model: Model, a, y, u, v, d, family="C", meta=None) -> dict:
    a = np.asarray(a, float)
    ok, margins, alls, anc = decide(model, a, y, u, v, d, family)
    rivals = []
    for j, av in anc.items():
        cst = model.rival_constants(y, j)
        al = alls[j]
        srcs = [{"kind": k, "value": _up(al[k])} for k in SOURCE_SETS[family]]
        best = min(s["value"] for s in srcs)
        rivals.append({
            "j": int(j),
            "constants": {
                "spread": cst["spread"], "R": cst["R"],
                "Dn": cst["Dn"].tolist(), "Q": cst["Q"].tolist(),
                "lamQ_cert": _up(al["_lamQ"]), "lamM_cert": _up(max(al["_lamM"], 0.0)),
                "gap_center": av["gap"], "gap_plus": av["fplus"].tolist(),
                "gap_minus": av["fminus"].tolist(),
            },
            "sources": srcs,
            "allowance": best,
        })
    cert = all(r["constants"]["gap_center"] - r["allowance"] > 0 for r in rivals)
    return {
        "schema": "verihyq-decision/1",
        "meta": meta or {},
        "label": int(y), "num_classes": int(model.K), "num_qubits": int(model.q),
        "steps": [
            {"rule": "R-Encl", "anchor": a.tolist(), "u": list(map(float, u)),
             "v": list(map(float, v)), "d": float(d),
             "provenance": (meta or {}).get("enclosure", "supplied")},
            {"rule": "R-Gap*", "precondition": "E-and-signedB", "anchor_equality": True,
             "rivals": rivals},
            {"rule": "Decision", "verdict": "Certified" if cert else "Inconclusive"},
        ],
    }


# ----------------------------------------------------------------------------
# Angle-region splitting (derived rule R-Split)
# ----------------------------------------------------------------------------
@dataclass(order=True)
class _Node:
    prio: float
    nid: int = field(compare=False)
    lo: np.ndarray = field(compare=False)
    hi: np.ndarray = field(compare=False)


def _dist_to_box(a, lo, hi):
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - a, a - hi))))


def split_verify(model: Model, a, y, u, v, d, family="C", max_boxes=4096,
                 time_limit=60.0, checkpoints=(64, 256, 1024, 4096),
                 record_tree=False, split_rule="influence", evaluator=None):
    """Best-first branch and bound over the angle region.

    Returns a dict with outcome in {'certified', 'angle_witness', 'unresolved'},
    the number of evaluated boxes, the box count at completion, checkpoint
    statuses, and optionally the split tree for the checker.
    """
    if max_boxes < 1:
        raise ValueError("Need at least one box")
    if split_rule not in {"widest", "influence"}:
        raise ValueError("Unknown splitting rule")
    a = np.asarray(a, float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    t0 = time.time()
    # round the root box outward so that it contains the exact signed box
    lo0, hi0 = np.nextafter(a - u, -np.inf), np.nextafter(a + v, np.inf)
    nid = 0
    tree = {}
    heap = []

    def evaluate(lo, hi, parent, nid):
        c = (lo + hi) / 2.0
        wc = np.maximum(c - lo, hi - c)
        wc = np.nextafter(wc, np.inf)
        dc = min(float(np.linalg.norm(wc)), d + float(np.linalg.norm(c - a)))
        dc = _up(dc)
        if _dist_to_box(a, lo, hi) > d * (1 + 1e-12) + 1e-15:
            rec = dict(status="pruned", lo=lo, hi=hi, parent=parent)
            return rec, None
        if evaluator is None:
            ok, margins, alls, anc = decide(model, c, y, wc, wc, dc, family)
        else:
            margins, anc = evaluator(model, c, y, wc, dc)
        wit = np.all(c-a >= -u) and np.all(c-a <= v) and (np.linalg.norm(c - a) <= d) and any(anc[j]["gap"] <= 0 for j in anc)
        ok = all(margin > 1e-8 for margin in margins.values())
        rec = dict(status="certified" if ok else ("witness" if wit else "open"),
                   lo=lo, hi=hi, c=c, w=wc, d=dc, parent=parent,
                   worst=min(margins.values()))
        return rec, rec["worst"]

    if split_rule != "widest":
        dn_max = np.max([model.rival_constants(y, j)["Dn"] for j in range(model.K) if j != y], axis=0)
    rec, worst = evaluate(lo0, hi0, None, 0)
    tree[0] = rec
    evaluated = 1
    status_at = {}
    if rec["status"] == "certified":
        outcome, done_at = "certified", 1
    elif rec["status"] == "witness":
        outcome, done_at = "angle_witness", None  # done_at is set only for certified outcomes
    else:
        heapq.heappush(heap, _Node(worst, 0, lo0, hi0))
        outcome, done_at = None, None
    while heap and outcome is None:
        if evaluated + 2 > max_boxes or time.time() - t0 > time_limit:
            break
        node = heapq.heappop(heap)
        lo, hi = node.lo, node.hi
        if split_rule == "widest":
            k = int(np.argmax(hi - lo))
        else:  # "influence": width times the largest commutator norm over rivals
            k = int(np.argmax((hi - lo) * dn_max))
        mid = (lo[k] + hi[k]) / 2.0
        kids = []
        for side in (0, 1):
            clo, chi = lo.copy(), hi.copy()
            if side == 0:
                chi[k] = mid
            else:
                clo[k] = mid
            nid += 1
            r, wv = evaluate(clo, chi, node.nid, nid)
            evaluated += 1
            tree[nid] = r
            kids.append(nid)
            if r["status"] == "witness":
                outcome = "angle_witness"
            elif r["status"] == "open":
                heapq.heappush(heap, _Node(wv, nid, clo, chi))
        tree[node.nid]["split"] = (k, float(mid), kids)
    if outcome is None:
        if not heap:
            outcome, done_at = "certified", evaluated
        else:
            outcome = "unresolved"
    # Best-first order does not depend on the budget, so a run with budget cp
    # follows this run up to cp evaluated boxes.
    for cp in checkpoints:
        if outcome == "certified" and done_at <= cp:
            status_at[cp] = "certified"
        elif outcome == "angle_witness" and evaluated <= cp:
            status_at[cp] = "angle_witness"
        else:
            status_at[cp] = "unresolved"
    res = dict(outcome=outcome, evaluated=evaluated, done_at=done_at,
               status_at=status_at, seconds=time.time() - t0)
    if record_tree:
        res["tree"] = tree
    return res


def split_trace(model: Model, a, y, u, v, d, family="C", tree_result=None, **kw) -> dict | None:
    """Trace of a successful split proof: root enclosure, split tree, and one
    R-Gap* certificate per certified leaf.  Returns None if not certified."""
    res = tree_result if tree_result is not None else split_verify(model, a, y, u, v, d, family, record_tree=True, **kw)
    if res["outcome"] != "certified":
        return None
    nodes = []
    for nid, r in res["tree"].items():
        e = {"id": nid, "lo": r["lo"].tolist(), "hi": r["hi"].tolist(), "status": r["status"]}
        if "split" in r:
            k, mid, kids = r["split"]
            e.update(split_axis=k, split_at=mid, children=kids, status="internal")
        elif r["status"] == "certified":
            e["certificate"] = make_trace(model, r["c"], y, r["w"], r["w"], r["d"], family)
            for rival in e["certificate"]["steps"][1]["rivals"]:
                rival["sources"] = [min(rival["sources"],key=lambda s:s["value"])]
        nodes.append(e)
    return {"schema": "verihyq-split/1", "num_classes":int(model.K), "label": int(y), "root": {
        "anchor": list(map(float, a)), "u": list(map(float, u)), "v": list(map(float, v)),
        "d": float(d)}, "nodes": nodes}


def save_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh)
