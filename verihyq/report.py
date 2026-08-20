"""Self-contained HTML report for audit results.

`write_html_report(audit_result, path)` emits a single static HTML file with
no external assets: overall verdict banner, one card per certificate (bound
vs tolerance gauge, vacuity flag, certified radius, confidence, dominant
term, Python trace re-check), the full proof-trace step table, the constants
table with modes/provenance, and the declared assumptions. This is the
"pre-deployment checker" artifact a reviewer or operator can open anywhere.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict

VERDICT_COLORS = {"PASS": "#1a7f37", "WARN": "#9a6700", "FAIL": "#cf222e"}
KERNEL_COLORS = {"VERIFIED": "#1a7f37", "REJECTED": "#cf222e"}

_CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
     margin:0;background:#f6f8fa;color:#1f2328}
.wrap{max-width:1080px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:24px 0 8px}
.sub{color:#57606a;font-size:13px;margin-bottom:16px}
.banner{padding:14px 18px;border-radius:8px;color:#fff;font-size:18px;font-weight:600;margin:12px 0}
.cards{display:flex;gap:14px;flex-wrap:wrap}
.card{flex:1 1 300px;background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:14px}
.card h3{margin:0 0 6px;font-size:15px;text-transform:capitalize}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;color:#fff;font-size:12px;font-weight:600}
.kv{font-size:13px;line-height:1.7}
.kv b{display:inline-block;min-width:150px;color:#57606a;font-weight:500}
.gauge{height:10px;background:#eaeef2;border-radius:5px;margin:8px 0;position:relative;overflow:hidden}
.gauge .fill{height:100%;border-radius:5px}
.gauge .tol{position:absolute;top:-2px;bottom:-2px;width:2px;background:#1f2328}
table{border-collapse:collapse;width:100%;background:#fff;font-size:12.5px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left}
th{background:#f6f8fa}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.warnnote{background:#fff8c5;border:1px solid #d4a72c66;border-radius:6px;padding:10px 12px;font-size:13px;margin:10px 0}
.foot{color:#57606a;font-size:12px;margin-top:28px}
details{margin:8px 0}
summary{cursor:pointer;font-size:13px;color:#0969da}
"""


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.6g}"
    return _esc(v)


def _gauge(bound: float, tolerance: float) -> str:
    cap = max(1.0, bound, tolerance * 1.2, 1e-9)
    fill_pct = min(100.0, 100.0 * bound / cap)
    tol_pct = min(100.0, 100.0 * tolerance / cap)
    color = VERDICT_COLORS["PASS"] if bound <= tolerance else VERDICT_COLORS["FAIL"]
    return (
        f'<div class="gauge"><div class="fill" style="width:{fill_pct:.2f}%;background:{color}"></div>'
        f'<div class="tol" style="left:{tol_pct:.2f}%" title="tolerance"></div></div>'
        f'<div style="font-size:12px;color:#57606a">bound {bound:.4g} vs tolerance {tolerance:.4g}'
        f'{" — clipped at TV ceiling 1.0 (vacuous beyond)" if bound > 1.0 else ""}</div>'
    )


def _trace_table(trace: Dict[str, Any]) -> str:
    rows = []
    for i, s in enumerate(trace.get("steps", [])):
        const = f'{_esc(s.get("constant_name", ""))}={_fmt(s.get("constant"))}' if s.get("constant_name") else ""
        add = f'{_esc(s.get("addend_name", ""))}={_fmt(s.get("addend"))}' if s.get("addend_name") else ""
        rows.append(
            f"<tr><td>{i}</td><td class=mono>{_esc(s.get('rule'))}</td><td>{_esc(s.get('op'))}</td>"
            f"<td>{_esc(s.get('tier_in'))} → {_esc(s.get('tier_out'))}</td>"
            f"<td class=mono>{const}</td><td class=mono>{add}</td>"
            f"<td class=mono>{_fmt(s.get('in'))} → {_fmt(s.get('out'))}</td>"
            f"<td>{_esc(s.get('note', ''))}</td></tr>"
        )
    return (
        "<table><tr><th>#</th><th>rule</th><th>op</th><th>tier</th><th>constant</th>"
        "<th>budget</th><th>bound</th><th>note</th></tr>" + "".join(rows) + "</table>"
    )


def _cert_card(cert: Dict[str, Any]) -> str:
    status = cert.get("status", "FAIL")
    kernel = cert.get("kernel_verdict", "n/a")
    badge = f'<span class="badge" style="background:{VERDICT_COLORS.get(status, "#57606a")}">{_esc(status)}</span>'
    kbadge = f'<span class="badge" style="background:{KERNEL_COLORS.get(kernel, "#57606a")}">trace: {_esc(kernel)}</span>'
    extra = ""
    if cert.get("property") == "robustness" and cert.get("certified_radius") is not None:
        extra += f'<div><b>certified radius r*</b> {_fmt(cert["certified_radius"])}</div>'
    if cert.get("confidence", 1.0) < 1.0:
        extra += f'<div><b>confidence</b> {_fmt(cert["confidence"])} (probabilistic shot bound)</div>'
    emp = cert.get("empirical_tv")
    emp_html = f'<div><b>empirical TV (max)</b> {_fmt(emp)}</div>' if emp is not None else ""
    vac = '<div class="warnnote">Bound ≥ 1: this certificate is <b>vacuous</b> at the declared envelope.</div>' if cert.get("vacuous") else ""
    return f"""
    <div class="card">
      <h3>{_esc(cert.get('property'))} {badge} {kbadge}</h3>
      {_gauge(float(cert.get('bound', 0.0)), float(cert.get('tolerance', 0.0)))}
      <div class="kv">
        <div><b>bound / clipped</b> {_fmt(cert.get('bound'))} / {_fmt(cert.get('bound_clipped'))}</div>
        <div><b>tolerance</b> {_fmt(cert.get('tolerance'))}</div>
        <div><b>dominant term</b> <span class=mono>{_esc(cert.get('dominant_term'))}</span></div>
        <div><b>scope</b> {_esc(cert.get('scope'))}</div>
        {extra}{emp_html}
      </div>
      {vac}
      <details><summary>proof trace ({len(cert.get('proof_trace', {}).get('steps', []))} steps, composed by R-Seq)</summary>
        {_trace_table(cert.get('proof_trace', {}))}
      </details>
    </div>"""


def render_audit_html(audit: Dict[str, Any]) -> str:
    overall = audit.get("overall_verdict", "FAIL")
    constants = audit.get("constants", {})
    const_rows = "".join(
        f"<tr><td class=mono>{_esc(k)}</td><td class=mono>{_fmt(v)}</td></tr>"
        for k, v in sorted(constants.items(), key=lambda kv: str(kv[0]))
    )
    spec_rows = "".join(
        f"<tr><td class=mono>{_esc(k)}</td><td class=mono>{_fmt(v)}</td></tr>"
        for k, v in sorted(audit.get("spec", {}).items())
    )
    cards = "".join(_cert_card(c) for c in audit.get("certificates", []))
    emp = audit.get("empirical", {})
    emp_html = ""
    local_html = ""
    li = (emp or {}).get("local_lipschitz")
    if li and li.get("applied"):
        local_html = (
            f'<div class="warnnote" style="background:#dafbe1;border-color:#1a7f3766">'
            f'Local Lipschitz certificate applied: L_feature '
            f'{_fmt(li.get("L_feature_global"))} &rarr; {_fmt(li.get("L_feature_local"))} '
            f'(&times;{_fmt(li.get("ratio_local_global"))}) over the &#8467;2 ball of radius '
            f'{_fmt(li.get("radius_l2"))} around {_esc(li.get("n_anchors"))} anchors. '
            f'The robustness claim is <b>anchor-local</b>.</div>'
        )
    if emp:
        emp_rows = "".join(
            f"<tr><td class=mono>{_esc(k)}</td><td class=mono>{_fmt(v)}</td></tr>"
            for k, v in emp.items() if k != "local_lipschitz"
        )
        if emp_rows:
            emp_html = f"<h2>Empirical stress tests (lower-bound evidence only)</h2><table>{emp_rows}</table>"
    kc = audit.get("kernel_check", {})
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>VeriHyQ pre-deployment audit — {_esc(Path(str(audit.get('checkpoint',''))).name)}</title>
<style>{_CSS}</style></head><body><div class="wrap">
<h1>VeriHyQ pre-deployment audit</h1>
<div class="sub">checkpoint <span class=mono>{_esc(audit.get('checkpoint'))}</span> ·
runtime {_fmt(audit.get('runtime_sec'))}s ·
Python trace re-check {kc.get('n_verified', 0)}/{kc.get('n_certificates', 0)} verified</div>
<div class="banner" style="background:{VERDICT_COLORS.get(overall, '#57606a')}">Overall verdict: {_esc(overall)}</div>
{local_html}
<div class="cards">{cards}</div>
{emp_html}
<h2>Declared tolerance spec &amp; deployment envelope</h2><table>{spec_rows}</table>
<h2>Certified constants (frozen checkpoint)</h2><table>{const_rows}</table>
<div class="foot">
A PASS certifies distributional closeness (total variation) under the declared pipeline,
input region, constants, and deployment envelope — not accuracy, calibration, or behavior
outside the modeled variation. A FAIL means the supplied constants do not establish the
requested tolerance; it is not by itself evidence of empirical failure. Probabilistic
reliability certificates hold with the stated confidence (Hoeffding finite-shot bound).
Generated by verihyq (schema {_esc(audit.get('certificates', [{}])[0].get('schema_version', '?') if audit.get('certificates') else '?')}).
</div></div></body></html>"""


def write_html_report(audit: "Dict[str, Any] | Any", out_path: str | Path) -> Path:
    if hasattr(audit, "to_dict"):
        audit = audit.to_dict()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_audit_html(audit), encoding="utf-8")
    return out


def write_html_report_from_json(audit_json: str | Path, out_path: str | Path) -> Path:
    audit = json.loads(Path(audit_json).read_text())
    return write_html_report(audit, out_path)
