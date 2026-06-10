"""Independent certificate re-checker (the Python analogue of the paper's
small proof-checking kernel).

This module deliberately does NOT import the bound composer. It re-evaluates
the proof trace stored inside a certificate with exact rational arithmetic
(`fractions.Fraction`), checks that:

  1. every step uses a known rule with a legal (tier_in -> tier_out) signature
     and a legal arithmetic op for that rule;
  2. multiplicative constants and additive budgets are non-negative, and the
     contraction constant eta is <= 1;
  3. each step's output equals op(input, constant, addend) exactly (up to a
     tiny rational tolerance for the float -> Fraction conversion);
  4. consecutive steps chain (out_i == in_{i+1}, tier_out_i == tier_in_{i+1});
  5. the postcondition bound equals the final step output;
  6. the stored certificate bound equals the postcondition bound;
  7. the stored verdict is consistent with bound vs tolerance
     (PASS iff bound <= tau; WARN iff tau < bound <= warn_factor*tau).

A certificate accepted here witnesses that the *derivation* is arithmetically
sound given the supplied side conditions; it does not (and cannot) certify
that the side conditions themselves are correct, exactly as in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Tuple

# Rational tolerance for float -> Fraction round-trips inside one chain.
_REL_TOL = Fraction(1, 10**9)

# rule -> (allowed ops, allowed (tier_in, tier_out) pairs)
RULE_TABLE: Dict[str, Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]]] = {
    "R-CLip": (("mul",), (("input", "angle"), ("input", "input"), ("angle", "angle"))),
    "R-Enc": (("mul",), (("angle", "trace"),)),
    "R-Noise": (("mul",), (("trace", "trace"),)),
    "R-ZExpExtract": (("mul",), (("trace", "feature"),)),
    "R-LinearSoftmaxRead": (("mul",), (("feature", "tv"),)),
    "R-MeasRead": (("mul",), (("trace", "tv"),)),
    "Derived-Classical-Compare": (("init",), (("angle", "angle"),)),
    "Derived-Encoder-Compare": (("affine",), (("angle", "trace"),)),
    "Derived-Noise-Compare": (("affine",), (("trace", "trace"),)),
    "Derived-MeasRead-Compare": (("add",), (("tv", "tv"),)),
    "FiniteShot-Hoeffding": (("add",), (("feature", "feature"),)),
}

CONTRACTION_CONSTANTS = {"eta"}


@dataclass
class KernelVerdict:
    verified: bool
    verdict: str  # VERIFIED | REJECTED
    failures: List[str] = field(default_factory=list)
    recomputed_bound: float | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verified": self.verified,
            "verdict": self.verdict,
            "failures": list(self.failures),
            "recomputed_bound": self.recomputed_bound,
        }


def _frac(x: Any) -> Fraction:
    return Fraction(str(float(x)))


def _close(a: Fraction, b: Fraction) -> bool:
    scale = max(abs(a), abs(b), Fraction(1))
    return abs(a - b) <= _REL_TOL * scale


def check_trace(trace: Dict[str, Any]) -> KernelVerdict:
    failures: List[str] = []
    steps = trace.get("steps", [])
    if not isinstance(steps, list) or not steps:
        return KernelVerdict(False, "REJECTED", ["empty or missing proof trace"], None)

    pre = trace.get("precondition", {})
    current = _frac(pre.get("bound", 0.0))
    current_tier = str(pre.get("tier", steps[0].get("tier_in", "")))

    for idx, s in enumerate(steps):
        rule = str(s.get("rule", ""))
        op = str(s.get("op", ""))
        tier_in = str(s.get("tier_in", ""))
        tier_out = str(s.get("tier_out", ""))
        if rule not in RULE_TABLE:
            failures.append(f"step {idx}: unknown rule {rule!r}")
            continue
        ops, tiers = RULE_TABLE[rule]
        if op not in ops:
            failures.append(f"step {idx}: rule {rule} does not admit op {op!r}")
        if (tier_in, tier_out) not in tiers:
            failures.append(f"step {idx}: rule {rule} does not admit tiers {tier_in}->{tier_out}")
        if tier_in != current_tier:
            failures.append(f"step {idx}: tier mismatch (chain at {current_tier!r}, step expects {tier_in!r})")

        v_in = _frac(s.get("in", 0.0))
        v_out = _frac(s.get("out", 0.0))
        if op != "init" and not _close(v_in, current):
            failures.append(f"step {idx}: input {float(v_in)} does not chain from previous output {float(current)}")

        const = s.get("constant", None)
        addend = s.get("addend", None)
        cname = s.get("constant_name", "")
        c = _frac(const) if const is not None else None
        a = _frac(addend) if addend is not None else Fraction(0)
        if c is not None and c < 0:
            failures.append(f"step {idx}: negative constant {cname}={float(c)}")
        if a < 0:
            failures.append(f"step {idx}: negative additive budget {s.get('addend_name')}={float(a)}")
        if cname in CONTRACTION_CONSTANTS and c is not None and c > 1:
            failures.append(f"step {idx}: contraction constant {cname}={float(c)} exceeds 1")

        if op == "mul":
            expected = v_in * (c if c is not None else Fraction(1))
        elif op == "affine":
            expected = v_in * (c if c is not None else Fraction(1)) + a
        elif op == "add":
            expected = v_in + a
        elif op == "init":
            expected = a
        else:
            failures.append(f"step {idx}: unknown op {op!r}")
            expected = v_out
        if not _close(expected, v_out):
            failures.append(
                f"step {idx}: arithmetic mismatch for {rule}: expected {float(expected)}, stored {float(v_out)}"
            )
        current = v_out
        current_tier = tier_out

    post = trace.get("postcondition", {})
    post_bound = _frac(post.get("bound", float("nan")))
    if not _close(post_bound, current):
        failures.append(f"postcondition bound {float(post_bound)} != final step output {float(current)}")
    if str(post.get("tier", "")) != current_tier:
        failures.append(f"postcondition tier {post.get('tier')!r} != final tier {current_tier!r}")
    if current_tier != "tv":
        failures.append(f"final tier is {current_tier!r}; a certificate must end at the tv tier")

    ok = not failures
    return KernelVerdict(ok, "VERIFIED" if ok else "REJECTED", failures, float(current))


def check_certificate(cert: Dict[str, Any], warn_factor: float = 1.15) -> KernelVerdict:
    """Check a full certificate dict: trace arithmetic + bound/verdict consistency."""
    kv = check_trace(cert.get("proof_trace", {}))
    failures = list(kv.failures)
    if kv.recomputed_bound is not None:
        stored = float(cert.get("bound", float("nan")))
        if not _close(_frac(stored), _frac(kv.recomputed_bound)):
            failures.append(f"stored bound {stored} != recomputed bound {kv.recomputed_bound}")
        tau = float(cert.get("tolerance", float("nan")))
        status = str(cert.get("status", ""))
        b = kv.recomputed_bound
        expected_status = "PASS" if b <= tau else ("WARN" if b <= warn_factor * tau else "FAIL")
        if status != expected_status:
            failures.append(f"stored verdict {status} inconsistent with bound {b} vs tolerance {tau} (expected {expected_status})")
        clipped = cert.get("bound_clipped", None)
        if clipped is not None and not _close(_frac(clipped), min(_frac(b), Fraction(1))):
            failures.append(f"bound_clipped {clipped} != min(bound, 1)")
        vac = cert.get("vacuous", None)
        if vac is not None and bool(vac) != (b >= 1.0):
            failures.append(f"vacuous flag {vac} inconsistent with bound {b}")
    ok = not failures
    return KernelVerdict(ok, "VERIFIED" if ok else "REJECTED", failures, kv.recomputed_bound)


def check_directory(cert_dir: str) -> Dict[str, Any]:
    """Re-check every *.json certificate under a directory tree."""
    import json
    from pathlib import Path

    results = []
    n_ok = 0
    paths = sorted(Path(cert_dir).rglob("*.json"))
    for p in paths:
        try:
            cert = json.loads(p.read_text())
        except Exception as e:  # noqa: BLE001
            results.append({"path": str(p), "verdict": "REJECTED", "failures": [f"unreadable: {e}"]})
            continue
        if "proof_trace" not in cert:
            continue
        kv = check_certificate(cert)
        n_ok += int(kv.verified)
        results.append({"path": str(p), **kv.to_dict()})
    return {
        "n_certificates": len(results),
        "n_verified": n_ok,
        "n_rejected": len(results) - n_ok,
        "all_verified": n_ok == len(results) and len(results) > 0,
        "results": results,
    }
