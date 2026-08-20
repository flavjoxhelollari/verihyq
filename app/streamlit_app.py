"""Public Streamlit front-end for the VeriHyQ pre-deployment checker.

Run locally:

    PYTHONPATH=. streamlit run app/streamlit_app.py

The UI is intentionally conservative. It reports three separate properties
(robustness, stability, reliability), distinguishes policy tolerances from the
claim envelope, labels empirical stress tests as diagnostics only, and calls
the Python trace verifier an arithmetic re-checker rather than an independent
proof kernel.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st
import torch

from verihyq.checker import ToleranceSpec, audit_checkpoint
from verihyq.demo import create_demo_checkpoint, demo_anchors
from verihyq.manifest import ArtifactValidationError, load_anchor_tensor_file
from verihyq.report import render_audit_html

st.set_page_config(
    page_title="VeriHyQ Checker",
    page_icon="✓",
    layout="wide",
    initial_sidebar_state="expanded",
)

VERDICT_COLOR = {"PASS": "#238636", "WARN": "#9a6700", "FAIL": "#cf222e"}
RECHECK_COLOR = {"VERIFIED": "#238636", "REJECTED": "#cf222e"}
MAX_UPLOAD_MB = 25

st.markdown(
    """
<style>
.block-container {max-width: 1220px; padding-top: 2.2rem; padding-bottom: 4rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(49,51,63,.12);}
.hero {padding: 1.35rem 1.45rem; border: 1px solid rgba(49,51,63,.14); border-radius: 16px; margin-bottom: 1rem;}
.hero h1 {font-size: 2.15rem; margin: 0 0 .35rem 0;}
.hero p {margin: 0; color: #5b6470; font-size: 1rem;}
.chips {display:flex; gap:.45rem; flex-wrap:wrap; margin-top:.9rem;}
.chip {font-size:.78rem; padding:.28rem .58rem; border:1px solid rgba(49,51,63,.16); border-radius:999px;}
.status-card {padding:1rem 1.05rem; border:1px solid rgba(49,51,63,.14); border-radius:14px; min-height:155px;}
.status-title {font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:#6a737d; margin-bottom:.45rem;}
.status-value {font-size:1.42rem; font-weight:700; margin-bottom:.55rem;}
.muted {color:#6a737d; font-size:.85rem;}
.kicker {font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:#6a737d; margin-bottom:.25rem;}
.small-note {font-size:.82rem; color:#6a737d;}
</style>
""",
    unsafe_allow_html=True,
)


def _badge(text: str, color: str) -> str:
    return (
        f"<span style='display:inline-block;background:{color};color:white;"
        "padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700'>"
        f"{text}</span>"
    )


def _safe_upload_to_temp(uploaded_file, *, allowed_suffixes: set[str]) -> Path:
    if uploaded_file is None:
        raise ValueError("No uploaded file")
    name = Path(uploaded_file.name).name
    suffix = Path(name).suffix.lower()
    if suffix not in allowed_suffixes:
        raise ArtifactValidationError(f"Unsupported file type: {suffix}")
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ArtifactValidationError(
            f"Upload is {len(raw)/(1024*1024):.1f} MB; public checker limit is {MAX_UPLOAD_MB} MB"
        )
    tmp_dir = Path(tempfile.mkdtemp(prefix="verihyq_upload_"))
    out = tmp_dir / name
    out.write_bytes(raw)
    return out


def _load_anchors(uploaded_file) -> torch.Tensor | None:
    if uploaded_file is None:
        return None
    path = _safe_upload_to_temp(uploaded_file, allowed_suffixes={".pt", ".pth", ".npy", ".npz"})
    # Final dimensional/domain validation happens after the checkpoint manifest
    # is loaded by audit_checkpoint.
    tensor = load_anchor_tensor_file(path, strict_domain=False)
    return tensor if tensor.numel() else None


@st.cache_resource(show_spinner=False)
def _demo_path() -> str:
    path = Path(tempfile.gettempdir()) / "verihyq_public_demo.pt"
    create_demo_checkpoint(path)
    return str(path)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <div class="kicker">Pre-deployment verification</div>
  <h1>VeriHyQ Checker</h1>
  <p>Audit a frozen hybrid quantum–classical checkpoint against explicit
  robustness, stability, and reliability tolerances. No retraining is performed.</p>
  <div class="chips">
    <span class="chip">Frozen checkpoints</span>
    <span class="chip">Proof-trace certificates</span>
    <span class="chip">Safe tensor-only loading</span>
    <span class="chip">Python arithmetic re-check</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.info(
    "**Scope:** VeriHyQ certifies distributional closeness inside a declared envelope. "
    "It does not certify model accuracy, quantum advantage, fairness, calibration, or unmodeled hardware effects."
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Audit setup")
    source_mode = st.radio(
        "Checkpoint source",
        ["Demo", "Upload"],
        horizontal=True,
        help="The demo is synthetic and exists only to exercise the workflow.",
    )

    uploaded = None
    if source_mode == "Upload":
        uploaded = st.file_uploader(
            "VeriHyQ checkpoint",
            type=["pt", "pth"],
            help=(
                "Only tensor-only VeriHyQ checkpoints are accepted. Legacy PyTorch files are loaded "
                "with weights_only=True; arbitrary pickle objects are rejected."
            ),
        )
        st.caption(f"Maximum upload size in this public UI: {MAX_UPLOAD_MB} MB.")
    else:
        st.caption("Synthetic 4-qubit demo. Not a paper result or benchmark model.")

    if os.getenv("VERIHYQ_ENABLE_LOCAL_PATHS", "0") == "1":
        local_path = st.text_input("Local checkpoint path (developer mode)", value="")
    else:
        local_path = ""

    st.divider()
    st.markdown("### Acceptance tolerances")
    st.caption("Policy thresholds: the maximum output-distribution TV movement you will accept.")
    tau_rob = st.slider("Robustness τ", 0.0, 1.0, 0.05, 0.005)
    tau_stab = st.slider("Stability τ", 0.0, 1.0, 0.05, 0.005)
    tau_rel = st.slider("Reliability τ", 0.0, 1.0, 0.05, 0.005)

    st.divider()
    st.markdown("### Claim envelope")
    st.caption("The certificate is valid only inside these declared conditions.")
    radius = st.slider("Input radius r (L2)", 0.0, 1.0, 0.02, 0.002)
    drift = st.slider("Parameter drift fraction", 0.0, 0.10, 0.01, 0.001)
    p_dep = st.slider("Deployment depolarizing rate p", 0.0, 0.20, 0.01, 0.001)
    shots = st.select_slider(
        "Shots",
        options=[128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768],
        value=4096,
    )
    readout_error = st.slider("Declared readout error", 0.0, 0.10, 0.0, 0.001)

    with st.expander("Advanced certificate settings"):
        input_lo = st.number_input("Input lower bound", value=0.0, step=0.1)
        input_hi = st.number_input("Input upper bound", value=1.0, step=0.1)
        beta = st.select_slider("Shot-bound failure budget β", options=[1e-2, 1e-3, 1e-4], value=1e-3)
        constant_source = st.radio(
            "Feature-map constant",
            ["global", "local"],
            format_func=lambda x: "Global analytic" if x == "global" else "Certified local IBP",
            help=(
                "Local IBP can tighten the feature-map constant at smaller radii, but only over the "
                "declared anchor-local region. It does not always improve the global certificate."
            ),
        )
        encoder_mode = st.selectbox("Encoder bound", ["pure_state_tight", "legacy_sqrtd"])
        softmax_mode = st.selectbox("Softmax bound", ["tight", "legacy"])

    st.divider()
    st.markdown("### Optional anchors")
    anchors_file = None
    if source_mode == "Upload":
        anchors_file = st.file_uploader(
            "Anchor tensor",
            type=["pt", "pth", "npy", "npz"],
            key="anchors",
            help="Required for certified local IBP; optional for empirical diagnostics.",
        )
        anchors_available = anchors_file is not None
    else:
        anchors_available = True
        st.caption("The demo includes 16 deterministic synthetic anchors.")

    run_empirical = st.checkbox(
        "Run empirical diagnostics",
        value=False,
        help="PGD/random-search and observed TV are diagnostics only; they never change certificate verdicts.",
    )

    local_missing = constant_source == "local" and not anchors_available
    if local_missing:
        st.warning("Certified local IBP requires anchors.")

    run = st.button(
        "Run audit",
        type="primary",
        use_container_width=True,
        disabled=local_missing,
    )

# ---------------------------------------------------------------------------
# Landing state
# ---------------------------------------------------------------------------
if not run:
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("### Three separate questions")
        st.markdown(
            "**Robustness** — same pipeline, nearby inputs.  \n"
            "**Stability** — same input, nearby pipeline variant.  \n"
            "**Reliability** — same input, deployed implementation versus a designated reference."
        )
        st.caption(
            "VeriHyQ deliberately reports these separately. A pipeline can pass one property and fail another."
        )
    with right:
        st.markdown("### What the checker returns")
        st.markdown(
            "A certificate for each property, the derived TV bound, the declared tolerance, "
            "the proof trace, a vacuity flag, a certified robustness radius where applicable, "
            "and a second Python arithmetic re-check of the stored derivation."
        )
    st.stop()

# ---------------------------------------------------------------------------
# Resolve artifacts
# ---------------------------------------------------------------------------
try:
    if source_mode == "Demo":
        ckpt_path = Path(_demo_path())
        anchors = demo_anchors(16)
    elif uploaded is not None:
        ckpt_path = _safe_upload_to_temp(uploaded, allowed_suffixes={".pt", ".pth"})
        anchors = _load_anchors(anchors_file)
    elif local_path.strip():
        ckpt_path = Path(local_path.strip()).expanduser().resolve()
        anchors = _load_anchors(anchors_file)
    else:
        st.error("Upload a checkpoint before running the audit.")
        st.stop()
except ArtifactValidationError as exc:
    st.error(f"Artifact rejected: {exc}")
    st.stop()

spec = ToleranceSpec(
    tau_robust=float(tau_rob),
    tau_stability=float(tau_stab),
    tau_reliability=float(tau_rel),
    radius_l2=float(radius),
    parameter_drift_frac=float(drift),
    input_lo=float(input_lo),
    input_hi=float(input_hi),
    noise_p_dep=float(p_dep),
    shots=int(shots),
    readout_error=float(readout_error),
    beta=float(beta),
    encoder_mode=str(encoder_mode),
    softmax_mode=str(softmax_mode),
    constant_source=str(constant_source),
)

try:
    with st.spinner("Building and re-checking certificates…"):
        result = audit_checkpoint(
            str(ckpt_path),
            spec,
            anchors_x=anchors,
            empirical=bool(run_empirical),
        )
except (ArtifactValidationError, ValueError) as exc:
    st.error(f"Audit rejected the supplied artifact or envelope: {exc}")
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.exception(exc)
    st.stop()

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
st.markdown("## Audit result")

kc = result.kernel_check
recheck_label = "VERIFIED" if kc.get("all_verified") else "REJECTED"
recheck_color = RECHECK_COLOR[recheck_label]

summary_cols = st.columns([1.25, 1, 1])
with summary_cols[0]:
    st.markdown(
        f"<div class='status-card'><div class='status-title'>Combined status · worst property</div>"
        f"<div class='status-value' style='color:{VERDICT_COLOR[result.overall_verdict]}'>{result.overall_verdict}</div>"
        "<div class='muted'>This is only a convenience summary. The three property verdicts below remain logically distinct.</div></div>",
        unsafe_allow_html=True,
    )
with summary_cols[1]:
    st.markdown(
        f"<div class='status-card'><div class='status-title'>Python trace re-check</div>"
        f"<div class='status-value'>{_badge(recheck_label, recheck_color)}</div>"
        f"<div class='muted'>{kc.get('n_verified',0)}/{kc.get('n_certificates',0)} stored derivations passed the separate arithmetic checker.</div></div>",
        unsafe_allow_html=True,
    )
with summary_cols[2]:
    st.markdown(
        f"<div class='status-card'><div class='status-title'>Runtime</div>"
        f"<div class='status-value'>{result.runtime_sec:.2f} s</div>"
        "<div class='muted'>Certificate generation only; empirical diagnostics can add substantial runtime.</div></div>",
        unsafe_allow_html=True,
    )

if not kc.get("all_verified"):
    st.error(
        "At least one stored derivation failed the Python arithmetic re-check. Treat the affected certificate as unusable."
    )

local_info = (result.empirical or {}).get("local_lipschitz", {})
if local_info.get("applied"):
    st.success(
        "Certified local IBP applied: "
        f"L_feature {local_info['L_feature_global']:.4g} → {local_info['L_feature_local']:.4g} "
        f"(ratio {local_info['ratio_local_global']:.3f}) over radius {local_info['radius_l2']:.4g} "
        f"around {local_info['n_anchors']} anchors. The robustness certificate is local to that scope."
    )

# Compact comparison table.
rows = []
for cert in result.certificates:
    rows.append(
        {
            "Property": cert["property"].capitalize(),
            "Status": cert["status"],
            "TV bound": cert["bound"],
            "Tolerance τ": cert["tolerance"],
            "Slack to τ": cert["tolerance"] - cert["bound"],
            "Scope": cert.get("scope", "global"),
            "Vacuous": bool(cert.get("vacuous", False)),
            "Certified r*": cert.get("certified_radius"),
            "Trace re-check": cert.get("kernel_verdict", "n/a"),
        }
    )
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# Property cards.
property_tabs = st.tabs([c["property"].capitalize() for c in result.certificates])
for tab, cert in zip(property_tabs, result.certificates):
    with tab:
        top = st.columns([1, 1, 1, 1])
        top[0].metric("Status", cert["status"])
        top[1].metric("Derived TV bound", f"{cert['bound']:.5g}")
        top[2].metric("Tolerance τ", f"{cert['tolerance']:.5g}")
        if cert["property"] == "robustness" and cert.get("certified_radius") is not None:
            top[3].metric("Certified radius r*", f"{cert['certified_radius']:.5g}")
        else:
            top[3].metric("Confidence", f"{cert.get('confidence',1.0):.4g}")

        if cert.get("vacuous"):
            st.warning(
                "The raw upper bound is ≥ 1, so the certificate is formally valid but uninformative at this envelope. "
                "Tighten the envelope or, for robustness, evaluate a certified local constant with anchors."
            )

        st.markdown(
            f"**Scope:** `{cert.get('scope','global')}`  ·  "
            f"**Dominant term:** `{cert.get('dominant_term','n/a')}`  ·  "
            f"**Trace re-check:** `{cert.get('kernel_verdict','n/a')}`"
        )
        if cert.get("empirical_tv") is not None:
            st.caption(
                f"Observed max TV diagnostic: {cert['empirical_tv']:.5g}. "
                "This is lower-bound evidence from stress testing and does not determine the formal verdict."
            )

        with st.expander("Proof trace"):
            st.dataframe(pd.DataFrame(cert["proof_trace"]["steps"]), use_container_width=True, hide_index=True)
            failures = cert.get("kernel_failures") or []
            if failures:
                st.error("Trace re-check failures:\n- " + "\n- ".join(failures))

with st.expander("Certified constants and provenance"):
    st.json(result.constants)

if result.empirical:
    with st.expander("Empirical diagnostics / local-IBP details"):
        st.json(result.empirical)

st.markdown("### Export")
audit_json = json.dumps(result.to_dict(), indent=2, default=str)
html_report = render_audit_html(result.to_dict())
export_cols = st.columns(2)
export_cols[0].download_button(
    "Download audit JSON",
    audit_json,
    file_name=f"audit_{Path(str(result.checkpoint)).stem}.json",
    mime="application/json",
    use_container_width=True,
)
export_cols[1].download_button(
    "Download HTML report",
    html_report,
    file_name=f"audit_{Path(str(result.checkpoint)).stem}.html",
    mime="text/html",
    use_container_width=True,
)

st.caption(
    "The Python arithmetic re-checker validates the stored derivation and verdict consistency given the supplied side conditions. "
    "It is not a completed independently verified proof kernel or Isabelle/HOL mechanization."
)
