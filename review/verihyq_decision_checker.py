"""Independent checker for VeriHyQ decision certificates.

It shares no code with the producer (verihyq_decision.py).  Every allowance is
re-derived from the recorded side conditions in exact rational arithmetic or
in outward-rounded interval arithmetic (mpmath.iv, 80-bit), and a claimed
value is accepted only if it is at least the recomputed upper enclosure.

Trusted base (as for every imported constant in the paper): the recorded
center and parameter-shift gaps, commutator norms Dn, matrix Q and spread are
simulator outputs.  The checker validates their mutual consistency, the rule
sequence, the preconditions, the arithmetic, the eigenvalue certificates and
the final verdict.

Usage:  python verihyq_decision_checker.py trace.json [more.json ...]
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as Fr

from mpmath import iv, mpf
from mpmath.libmp import to_rational

iv.prec = 80
PI = iv.pi
PI_LO = None  # filled below as a Fraction


def up(x) -> Fr:
    return Fr(*to_rational(x._mpi_[1]))


def lo_(x) -> Fr:
    return Fr(*to_rational(x._mpi_[0]))


PI_LO = lo_(PI)


def I(q: Fr):
    """Exact Fraction -> enclosing interval."""
    q = Fr(q)
    return iv.mpf(q.numerator) / q.denominator


def F(x) -> Fr:
    if isinstance(x, bool) or x is None:
        raise CheckError("missing numeric field")
    return Fr(x)  # floats convert exactly


class CheckError(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise CheckError(msg)


# ---------------------------------------------------------------------------
# exact linear algebra: positive-definiteness by rational LDL^T
# ---------------------------------------------------------------------------
def is_pos_def(A):
    n = len(A)
    A = [row[:] for row in A]
    for k in range(n):
        piv = A[k][k]
        if piv <= 0:
            return False
        for i in range(k + 1, n):
            f = A[i][k] / piv
            if f:
                for j in range(k, n):
                    A[i][j] -= f * A[k][j]
    return True


def certify_lambda(lam: Fr, Q) -> bool:
    """True iff lam*I - Q is positive definite, hence lam > lambda_max(Q)."""
    n = len(Q)
    return is_pos_def([[(lam if i == j else 0) - Q[i][j] for j in range(n)] for i in range(n)])


# ---------------------------------------------------------------------------
# allowance enclosures
# ---------------------------------------------------------------------------
def geom_Dstar_up(d: Fr, w) -> Fr:
    if max(w) >= PI_LO and d >= PI_LO:
        return Fr(1)
    c = sorted((wi * wi for wi in w), reverse=True)
    rem = d * d
    prod = iv.mpf(1)
    for ci in c:
        t = min(ci, max(rem, Fr(0)))
        rem -= ci
        s = iv.sqrt(I(t)) / 2
        prod = prod * iv.cos(s) ** 2
    val = 1 - prod
    s = iv.sqrt(val) if lo_(val) >= 0 else iv.sqrt(iv.mpf([0, val.b]))
    return min(Fr(1), up(s))


def spec_box_up(spr: Fr, w) -> Fr:
    if max(w) >= PI_LO:
        return spr
    prod = iv.mpf(1)
    for wi in w:
        prod = prod * iv.cos(I(wi) / 2) ** 2
    val = 1 - prod
    s = iv.sqrt(iv.mpf([0, val.b])) if lo_(val) < 0 else iv.sqrt(val)
    return spr * min(Fr(1), up(s))


def axis_up(gap0: Fr, fp: Fr, fm: Fr, lo: Fr, hi: Fr, depth=40) -> Fr:
    g = (fp - fm) / 2
    c = gap0 - (fp + fm) / 2
    gI, cI = I(g), I(c)
    glob = up(cI + iv.sqrt(cI * cI + gI * gI))  # exact global maximum of phi

    def phi(t):
        return cI * (1 - iv.cos(t)) - gI * iv.sin(t)

    def dphi(t):
        return cI * iv.sin(t) - gI * iv.cos(t)

    best = max(up(phi(I(lo))), up(phi(I(hi))), Fr(0))
    if g == 0 and c == 0:
        return Fr(0)
    # The maximum can occur at an endpoint or at atan2(-g,-c) modulo 2*pi.
    # Since the interval contains zero, either endpoint beyond a full turn
    # already covers the global maximum. Tiny uncertainty only widens the bound.
    if lo <= -2*PI_LO or hi >= 2*PI_LO:
        return max(best, glob)
    phase = iv.atan2(-gI,-cI)
    for k in (-1,0,1):
        peak = phase + 2*k*PI
        if lo_(peak) <= hi and up(peak) >= lo:
            best = max(best,glob)
    return best


ANCHOR_SOURCES = {"taylor-euc", "taylor-box", "signed-taylor", "axis"}
ALLOWED = {
    "E-and-signedB": {"spec-euc", "spec-box", "geom-exact", "comm-euc", "comm-box",
                      "taylor-euc", "taylor-box", "signed-taylor", "axis"},
    "E": {"spec-euc", "comm-euc", "taylor-euc"},
    "B": {"spec-box", "comm-box", "taylor-box"},
}


def recompute(kind, C, u, v, d, q):
    w = [max(a, b) for a, b in zip(u, v)]
    spr = C["spread"]
    Dn, Q = C["Dn"], C["Q"]
    g = [(C["gap_plus"][i] - C["gap_minus"][i]) / 2 for i in range(q)]
    wQw = sum(w[i] * Q[i][k] * w[k] for i in range(q) for k in range(q))
    if kind == "spec-euc":
        return spr * min(Fr(1), d / 2)
    if kind == "spec-box":
        return spec_box_up(spr, w)
    if kind == "geom-exact":
        return spr * geom_Dstar_up(d, w)
    if kind == "comm-euc":
        return up(iv.sqrt(I(sum(x * x for x in Dn))) * I(d))
    if kind == "comm-box":
        return sum(Dn[i] * w[i] for i in range(q))
    if kind == "taylor-euc":
        return up(iv.sqrt(I(sum(x * x for x in g))) * I(d)) + C["lamQ_cert"] * d * d / 2
    if kind == "taylor-box":
        return sum(abs(g[i]) * w[i] for i in range(q)) + wQw / 2
    if kind == "signed-taylor":
        return sum(max(g[i], 0) * u[i] + max(-g[i], 0) * v[i] for i in range(q)) + wQw / 2
    if kind == "axis":
        lo = [-min(u[i], d) for i in range(q)]
        hi = [min(v[i], d) for i in range(q)]
        b = [max(-lo[i], hi[i]) for i in range(q)]
        A = sum(axis_up(C["gap_center"], C["gap_plus"][i], C["gap_minus"][i], lo[i], hi[i])
                for i in range(q))
        bMb = sum(b[i] * Q[i][k] * b[k] for i in range(q) for k in range(q) if i != k)
        return A + min(bMb, C["lamM_cert"] * d * d) / 2
    raise CheckError(f"unknown allowance source {kind!r}")


# ---------------------------------------------------------------------------
# trace checking
# ---------------------------------------------------------------------------
def _consts(raw, q, tol):
    C = {}
    try:
        C["spread"] = F(raw["spread"])
        C["Dn"] = [F(x) for x in raw["Dn"]]
        C["Q"] = [[F(x) for x in row] for row in raw["Q"]]
        C["lamQ_cert"] = F(raw["lamQ_cert"])
        C["lamM_cert"] = F(raw["lamM_cert"])
        C["gap_center"] = F(raw["gap_center"])
        C["gap_plus"] = [F(x) for x in raw["gap_plus"]]
        C["gap_minus"] = [F(x) for x in raw["gap_minus"]]
        R = F(raw["R"]) if "R" in raw else None
    except (KeyError, TypeError, ValueError) as e:
        raise CheckError(f"malformed constants: {e}")
    need(len(C["Dn"]) == q and len(C["Q"]) == q and all(len(r) == q for r in C["Q"]),
         "constant dimensions do not match the number of qubits")
    need(len(C["gap_plus"]) == q and len(C["gap_minus"]) == q, "shift dimensions mismatch")
    Q = C["Q"]
    need(all(Q[i][k] == Q[k][i] for i in range(q) for k in range(q)), "Q is not symmetric")
    need(all(Q[i][k] >= 0 for i in range(q) for k in range(q)), "Q has a negative entry")
    need(all(x >= 0 for x in C["Dn"]) and C["spread"] >= 0, "negative norm or spread")
    if R is not None:
        need(C["spread"] <= R * (1 + tol) + tol, "spread exceeds the score range R")
    # one-coordinate harmonic consistency (exact Pauli-rotation structure)
    for i in range(q):
        g = (C["gap_plus"][i] - C["gap_minus"][i]) / 2
        c = C["gap_center"] - (C["gap_plus"][i] + C["gap_minus"][i]) / 2
        rho = iv.sqrt(I(g * g + c * c))
        slack = tol * (1 + abs(C["gap_center"]) + C["spread"])
        need(lo_(rho) <= C["Dn"][i] + slack, f"axis {i}: derivative amplitude exceeds ||D_i||")
        need(lo_(rho) <= Q[i][i] + slack, f"axis {i}: curvature amplitude exceeds Q_ii")
        need(2 * lo_(rho) <= C["spread"] + slack, f"axis {i}: gap range exceeds spread")
    M = [[Q[i][k] if i != k else Fr(0) for k in range(q)] for i in range(q)]
    need(certify_lambda(C["lamQ_cert"], Q), "lambda certificate for Q fails")
    need(certify_lambda(C["lamM_cert"], M), "lambda certificate for M fails")
    return C


def check_trace(tr, tol=1e-9, expect_label=None):
    """Returns dict(status='Verified', verdict=..., margins=[...]) or raises CheckError."""
    need(tr.get("schema") == "verihyq-decision/1", "unknown schema")
    steps = tr.get("steps", [])
    need([s.get("rule") for s in steps] == ["R-Encl", "R-Gap*", "Decision"],
         "rule sequence must be R-Encl ; R-Gap* ; Decision")
    y, K, q = tr["label"], tr["num_classes"], tr["num_qubits"]
    need(type(K) is int and K >= 2 and type(q) is int and q >= 1 and type(y) is int and 0 <= y < K, "invalid label or model dimensions")
    if expect_label is not None:
        need(y == expect_label, "label differs from the enclosing proof")
    enc, gap, dec = steps
    u = [F(x) for x in enc["u"]]
    v = [F(x) for x in enc["v"]]
    need(len(u) == q and len(v) == q and len(enc["anchor"]) == q, "enclosure dimension mismatch")
    need(all(x >= 0 for x in u + v), "signed box widths must be nonnegative")
    d = F(enc["d"]) if enc.get("d") is not None else None
    pre = gap.get("precondition")
    need(pre in ALLOWED, "unknown precondition")
    if pre in ("E", "E-and-signedB"):
        need(d is not None and d >= 0, "Euclidean precondition requires d")
    if pre == "B":
        need(u == v, "symmetric box precondition with signed widths")
    rivals = gap.get("rivals", [])
    js = sorted(r["j"] for r in rivals)
    need(js == [j for j in range(K) if j != y], "rival set must be every label except y")
    margins = []
    for r in rivals:
        C = _consts(r["constants"], q, tol)
        srcs = r.get("sources", [])
        need(len(srcs) > 0, "empty allowance source set")
        claimed = []
        for s in srcs:
            kind = s["kind"]
            need(kind in ALLOWED[pre], f"source {kind} not admissible under precondition {pre}")
            if kind in ANCHOR_SOURCES:
                need(gap.get("anchor_equality") is True, f"source {kind} requires the anchor equality")
            val = F(s["value"])
            need(val >= recompute(kind, C, u, v, d if d is not None else Fr(0), q),
                 f"rival {r['j']}: claimed {kind} allowance is below its recomputed bound")
            claimed.append(val)
        A = F(r["allowance"])
        need(A >= min(claimed), f"rival {r['j']}: allowance below every valid source")
        margins.append(C["gap_center"] - A)
    verdict = dec.get("verdict")
    need(verdict in ("Certified", "Inconclusive"), "unknown verdict")
    if verdict == "Certified":
        need(all(m > 0 for m in margins), "Certified verdict with a nonpositive lower margin")
    return {"status": "Verified", "verdict": verdict, "margins": [float(m) for m in margins]}


def check_split(tr, tol=1e-9):
    """Checks a verihyq-split/1 proof: tiling, pruning, leaf containment, leaf certificates."""
    need(tr.get("schema") == "verihyq-split/1", "unknown schema")
    y = tr["label"]
    root = tr["root"]
    a = [F(x) for x in root["anchor"]]
    u = [F(x) for x in root["u"]]
    v = [F(x) for x in root["v"]]
    d = F(root["d"])
    q = len(a)
    nodes = {n["id"]: n for n in tr["nodes"]}
    need(type(tr.get("num_classes")) is int and tr["num_classes"]>=2 and type(y) is int and 0<=y<tr["num_classes"], "invalid root class signature")
    need(q>=1 and len(u)==len(v)==q and d>=0 and all(x>=0 for x in u+v),"invalid root region")
    need(len(nodes)==len(tr["nodes"]),"duplicate node identifiers")
    need(0 in nodes, "missing root node")
    lo0 = [F(x) for x in nodes[0]["lo"]]
    hi0 = [F(x) for x in nodes[0]["hi"]]
    need(all(lo0[i] <= a[i] - u[i] and hi0[i] >= a[i] + v[i] for i in range(q)),
         "root box does not contain the signed angle box")
    seen, stack, leaves = set(), [0], 0
    while stack:
        nid = stack.pop()
        need(nid not in seen, "split tree is not a tree")
        seen.add(nid)
        n = nodes.get(nid)
        need(n is not None, "dangling child reference")
        lo = [F(x) for x in n["lo"]]
        hi = [F(x) for x in n["hi"]]
        need(all(lo[i] <= hi[i] for i in range(q)), "empty or inverted box")
        if n["status"] == "internal":
            k, m = n["split_axis"], F(n["split_at"])
            need(type(k) is int and 0<=k<q and len(n["children"])==2,"invalid bisection")
            need(lo[k] <= m <= hi[k], "split point outside the box")
            c0, c1 = nodes.get(n["children"][0]), nodes.get(n["children"][1])
            need(c0 is not None and c1 is not None, "missing child")
            exp0 = (lo, [hi[i] if i != k else m for i in range(q)])
            exp1 = ([lo[i] if i != k else m for i in range(q)], hi)
            got0 = ([F(x) for x in c0["lo"]], [F(x) for x in c0["hi"]])
            got1 = ([F(x) for x in c1["lo"]], [F(x) for x in c1["hi"]])
            need(got0 == exp0 and got1 == exp1, "children do not tile the parent box")
            stack += list(n["children"])
            continue
        leaves += 1
        if n["status"] == "pruned":
            dist2 = sum(max(Fr(0), lo[i] - a[i], a[i] - hi[i]) ** 2 for i in range(q))
            need(dist2 > d * d, "pruned box meets the Euclidean ball")
            continue
        need(n["status"] == "certified", "uncertified leaf in a split proof")
        cert = n["certificate"]
        need(cert["num_classes"]==tr["num_classes"] and cert["num_qubits"]==q,"leaf model dimensions differ from root")
        res = check_trace(cert, tol, expect_label=y)
        need(res["verdict"] == "Certified", "leaf certificate is not Certified")
        enc = cert["steps"][0]
        c = [F(x) for x in enc["anchor"]]
        cu = [F(x) for x in enc["u"]]
        cv = [F(x) for x in enc["v"]]
        cd = F(enc["d"])
        need(all(lo[i] >= c[i] - cu[i] and hi[i] <= c[i] + cv[i] for i in range(q)),
             "leaf box is not inside its certificate's signed box")
        ok_box = cd * cd >= sum(max(cu[i], cv[i]) ** 2 for i in range(q))
        dist = iv.sqrt(I(sum((c[i] - a[i]) ** 2 for i in range(q))))
        ok_ball = cd >= up(I(d) + dist)
        need(ok_box or ok_ball, "leaf Euclidean radius does not cover the leaf region")
    need(seen==set(nodes),"unreachable nodes")
    return {"status": "Verified", "verdict": "Certified", "leaves": leaves}


def main(paths):
    bad = 0
    for p in paths:
        with open(p) as fh:
            tr = json.load(fh)
        try:
            res = check_split(tr) if tr.get("schema") == "verihyq-split/1" else check_trace(tr)
            print(f"{p}: {res['status']} {res['verdict']}")
        except CheckError as e:
            bad += 1
            print(f"{p}: Rejected ({e})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
