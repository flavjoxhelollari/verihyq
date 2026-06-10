"""VeriHyQ pre-deployment checker — interactive UI (optional).

    pip install streamlit
    PYTHONPATH=. streamlit run app/streamlit_app.py

The same audit runs headlessly via `python -m verihyq.cli check ...`; this
app is a thin interactive front-end over `verihyq.checker.audit_checkpoint`.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json

import streamlit as st

from verihyq.checker import ToleranceSpec, audit_checkpoint
from verihyq.report import render_audit_html

st.set_page_config(page_title="VeriHyQ pre-deployment checker", layout="wide")
st.title("VeriHyQ pre-deployment checker")
st.caption(
    "Audit a frozen hybrid quantum-classical checkpoint against declared TV tolerances. "
    "Verdicts come from proof-backed certificates; an independent kernel re-checks every derivation."
)

VERDICT_COLOR = {"PASS": "#1a7f37", "WARN": "#9a6700", "FAIL": "#cf222e"}

with st.sidebar:
    st.header("Checkpoint")
    uploaded = st.file_uploader("Upload a .pt checkpoint", type=["pt"])
    path_text = st.text_input("…or path to a checkpoint on disk", value="")

    st.header("Tolerances (TV)")
    tau_rob = st.slider("tau robustness", 0.0, 1.0, 0.05, 0.005)
    tau_stab = st.slider("tau stability", 0.0, 1.0, 0.05, 0.005)
    tau_rel = st.slider("tau reliability", 0.0, 1.0, 0.05, 0.005)

    st.header("Deployment envelope")
    radius = st.slider("input radius r (l2)", 0.0, 1.0, 0.1, 0.005)
    drift = st.slider("parameter drift fraction", 0.0, 0.1, 0.01, 0.001)
    p_dep = st.slider("deployed depolarizing rate p", 0.0, 0.2, 0.01, 0.001)
    shots = st.select_slider("shots", options=[128, 256, 512, 1024, 2048, 4096, 8192, 16384], value=4096)
    readout_error = st.slider("declared readout error", 0.0, 0.1, 0.0, 0.001)
    beta = st.select_slider("shot-bound failure budget beta", options=[1e-2, 1e-3, 1e-4], value=1e-3)

    st.header("Constant modes")
    encoder_mode = st.selectbox("encoder bound", ["pure_state_tight", "legacy_sqrtd"])
    softmax_mode = st.selectbox("softmax bound", ["tight", "legacy"])

    run = st.button("Run audit", type="primary", use_container_width=True)

if run:
    ckpt_path = None
    if uploaded is not None:
        tmp = Path(tempfile.mkdtemp()) / uploaded.name
        tmp.write_bytes(uploaded.getvalue())
        ckpt_path = tmp
    elif path_text.strip():
        ckpt_path = Path(path_text.strip())
    if ckpt_path is None or not Path(ckpt_path).exists():
        st.error("Provide a checkpoint (upload or valid path).")
        st.stop()

    spec = ToleranceSpec(
        tau_robust=tau_rob, tau_stability=tau_stab, tau_reliability=tau_rel,
        radius_l2=radius, parameter_drift_frac=drift,
        noise_p_dep=p_dep, shots=int(shots), readout_error=readout_error,
        beta=float(beta), encoder_mode=encoder_mode, softmax_mode=softmax_mode,
    )
    with st.spinner("Auditing…"):
        result = audit_checkpoint(str(ckpt_path), spec, empirical=False)

    st.markdown(
        f"<div style='padding:14px 18px;border-radius:8px;color:#fff;font-size:20px;font-weight:600;"
        f"background:{VERDICT_COLOR.get(result.overall_verdict, '#57606a')}'>"
        f"Overall verdict: {result.overall_verdict}</div>",
        unsafe_allow_html=True,
    )
    kc = result.kernel_check
    st.caption(f"kernel re-check: {kc['n_verified']}/{kc['n_certificates']} certificates verified · "
               f"runtime {result.runtime_sec:.2f}s")

    cols = st.columns(len(result.certificates))
    for col, cert in zip(cols, result.certificates):
        with col:
            color = VERDICT_COLOR.get(cert["status"], "#57606a")
            st.markdown(f"### {cert['property']}")
            st.markdown(
                f"<span style='background:{color};color:#fff;padding:2px 10px;border-radius:12px;"
                f"font-size:13px;font-weight:600'>{cert['status']}</span>",
                unsafe_allow_html=True,
            )
            st.metric("bound (clipped)", f"{cert['bound_clipped']:.4g}",
                      delta=f"tolerance {cert['tolerance']:.4g}", delta_color="off")
            if cert.get("vacuous"):
                st.warning("Bound ≥ 1: vacuous at this envelope.")
            if cert["property"] == "robustness" and cert.get("certified_radius") is not None:
                st.write(f"certified radius r\\* = `{cert['certified_radius']:.5g}`")
            if cert.get("confidence", 1.0) < 1.0:
                st.write(f"confidence = `{cert['confidence']:.4g}` (probabilistic shot bound)")
            st.write(f"dominant term: `{cert['dominant_term']}`")
            st.write(f"kernel: `{cert.get('kernel_verdict')}`")
            with st.expander("proof trace"):
                st.dataframe(cert["proof_trace"]["steps"], use_container_width=True)

    with st.expander("certified constants"):
        st.json(result.constants)

    audit_json = json.dumps(result.to_dict(), indent=2, default=str)
    html = render_audit_html(result.to_dict())
    c1, c2 = st.columns(2)
    c1.download_button("Download audit JSON", audit_json,
                       file_name=f"audit_{Path(str(result.checkpoint)).stem}.json", mime="application/json")
    c2.download_button("Download HTML report", html,
                       file_name=f"audit_{Path(str(result.checkpoint)).stem}.html", mime="text/html")
else:
    st.info("Choose a checkpoint and tolerances in the sidebar, then click **Run audit**.")
