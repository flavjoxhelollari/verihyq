"""Compact public/paper UI for the VeriHyQ pre-deployment checker."""
from __future__ import annotations

import json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st
import torch

from verihyq.checker import ToleranceSpec, audit_checkpoint
from verihyq.demo import create_demo_checkpoint, demo_anchors
from verihyq.manifest import ArtifactValidationError, load_anchor_tensor_file
from verihyq.report import render_audit_html

PUBLIC = os.getenv("VERIHYQ_PUBLIC_DEMO", "0") == "1"
GITHUB = os.getenv("VERIHYQ_GITHUB_URL", "https://github.com/flavjoxhelollari/verihyq")

st.set_page_config(page_title="VeriHyQ checker", page_icon="✓", layout="wide", initial_sidebar_state="collapsed")
OK, WARN, BAD = "#1a7f37", "#9a6700", "#cf222e"
BLUE, ORANGE, GREEN = "#4c72b0", "#dd8452", "#55a868"
INK, MUTED, LINE, BG = "#24292f", "#66707a", "#d8dee4", "#f6f8fa"
COLOR = {"PASS": OK, "WARN": WARN, "FAIL": BAD}

st.markdown(f"""
<style>
.block-container{{max-width:1180px;padding-top:.8rem;padding-bottom:2rem}}
#MainMenu,footer{{visibility:hidden}}
.vh{{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:10px}}
.k{{font-size:10px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:{MUTED}}}
.t{{font-size:25px;font-weight:750;letter-spacing:-.025em;color:{INK};line-height:1.1}}
.s{{font-size:12px;color:{MUTED};max-width:760px;margin-top:4px;line-height:1.4}}
.chip{{font-size:11px;border:1px solid {LINE};border-radius:999px;padding:4px 9px;background:white;white-space:nowrap}}
.chip a{{color:{INK};text-decoration:none}}
.card,.cert{{background:#fff;border:1px solid {LINE};border-radius:10px;box-shadow:0 1px 2px rgba(31,35,40,.025)}}
.card{{padding:10px 12px;min-height:84px}}
.lab{{font-size:10px;color:{MUTED};text-transform:uppercase;font-weight:700;letter-spacing:.03em}}
.val{{font-size:21px;font-weight:750;margin-top:4px;letter-spacing:-.02em}}
.sub{{font-size:10.8px;color:{MUTED};margin-top:3px;line-height:1.35}}
.cert{{padding:10px 12px;min-height:108px}}
.chead{{display:flex;justify-content:space-between;gap:8px;align-items:center}}
.cname{{font-size:14px;font-weight:700;color:{INK}}}
.ctx{{font-size:10.5px;color:{MUTED}}}
.pill{{font-size:10px;color:white;font-weight:750;border-radius:999px;padding:2px 7px}}
.num{{display:flex;justify-content:space-between;align-items:flex-end;margin-top:7px}}
.bound{{font-size:20px;font-weight:750;color:{INK}}}
.bar{{height:6px;background:#edf0f2;border-radius:999px;margin-top:7px;position:relative}}
.fill{{height:6px;border-radius:999px}}
.mark{{position:absolute;width:2px;top:-2px;bottom:-2px;background:{INK}}}
.section{{display:flex;justify-content:space-between;align-items:baseline;margin-top:11px;margin-bottom:3px}}
.stitle{{font-size:14.5px;font-weight:720;color:{INK}}}.note{{font-size:10.5px;color:{MUTED}}}
.strip{{border:1px solid {LINE};border-left-width:3px;border-radius:8px;padding:6px 9px;background:white;font-size:11px;color:{MUTED};margin-top:5px}}
</style>
""", unsafe_allow_html=True)

RADII = (0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5)
DEFAULT = dict(tau=.05, radius=.01, drift=.001, p_dep=.001, shots=16384, source="local")
PRESETS = {
    "Passing audit": DEFAULT,
    "Break robustness": {**DEFAULT,"radius":.2},
    "Break stability": {**DEFAULT,"drift":.03},
    "Break reliability": {**DEFAULT,"p_dep":.02,"shots":4096},
    "Large-radius failure": {**DEFAULT,"radius":.5,"source":"global"},
}
for k,v in DEFAULT.items(): st.session_state.setdefault(k,v)
st.session_state.setdefault("scenario","Passing audit")

def apply_preset():
    st.session_state.update(PRESETS[st.session_state.scenario])

def fmt(x):
    if x is None: return "—"
    x=float(x)
    return "0" if x==0 else (f"{x:.4g}" if abs(x)>=1e-3 else f"{x:.2e}")

def summary(label,value,sub,color=INK):
    return f"<div class='card'><div class='lab'>{label}</div><div class='val' style='color:{color}'>{value}</div><div class='sub'>{sub}</div></div>"

def cert_card(c):
    status=c["status"]; b=float(c["bound"]); tau=float(c["tolerance"]); scale=max(b,tau,1e-12)*1.15
    fill=min(100,100*b/scale); mark=min(99,100*tau/scale); col=COLOR.get(status,MUTED)
    context={"robustness":"same pipeline · nearby inputs","stability":"same input · nearby pipeline","reliability":"deployment vs reference"}.get(c["property"],"")
    foot=f"scope {c.get('scope','global')} · kernel {c.get('kernel_verdict','n/a')}"
    if c.get("vacuous"): foot += " · VACUOUS"
    return f"<div class='cert'><div class='chead'><div><div class='cname'>{c['property'].capitalize()}</div><div class='ctx'>{context}</div></div><span class='pill' style='background:{col}'>{status}</span></div><div class='num'><div><div class='bound'>{fmt(b)}</div><div class='ctx'>certified TV bound</div></div><div class='ctx'>τ {fmt(tau)}</div></div><div class='bar'><div class='fill' style='width:{fill:.1f}%;background:{col}'></div><div class='mark' style='left:{mark:.1f}%'></div></div><div class='ctx' style='margin-top:5px'>{foot}</div></div>"

@st.cache_resource(show_spinner=False)
def demo_paths():
    d=Path(tempfile.mkdtemp(prefix="verihyq_demo_")); ckpt=create_demo_checkpoint(d/"demo.pt"); anchors=d/"anchors.pt"; torch.save({"anchors":demo_anchors(40)},anchors); return str(ckpt),str(anchors)

@st.cache_data(show_spinner=False)
def audit_cached(ckpt, anchors_bytes, spec):
    a=None
    if anchors_bytes:
        p=Path(tempfile.mkdtemp())/"anchors.pt"; p.write_bytes(anchors_bytes); a=load_anchor_tensor_file(p,strict_domain=False)
    return audit_checkpoint(ckpt,ToleranceSpec(**spec),anchors_x=a,empirical=False).to_dict()

with st.sidebar:
    st.markdown("### Audit declarations")
    mode="Demo model"
    uploaded=anchors_up=None; path=""
    if not PUBLIC:
        mode=st.radio("Model",["Demo model","Upload","Path on disk"],index=0)
        if mode=="Upload":
            uploaded=st.file_uploader("Checkpoint",type=["pt","pth"]); anchors_up=st.file_uploader("Anchors",type=["pt","pth","npy","npz"])
        elif mode=="Path on disk": path=st.text_input("Checkpoint path")
    else: st.caption("Hosted playground · deterministic synthetic demo")
    st.selectbox("Scenario",list(PRESETS),key="scenario",on_change=apply_preset)
    tau=st.select_slider("Tolerance τ",options=[.005,.01,.02,.05,.1,.2],key="tau")
    radius=st.select_slider("Input radius r",options=list(RADII),key="radius")
    drift=st.select_slider("Parameter drift",options=[0,.0005,.001,.002,.005,.01,.03],key="drift")
    p_dep=st.select_slider("Depolarizing rate p",options=[0,.0005,.001,.005,.01,.02,.05],key="p_dep")
    shots=st.select_slider("Shots",options=[128,512,2048,4096,8192,16384,65536],key="shots")
    source=st.radio("Feature bound",["local","global"],key="source",format_func=lambda x:"Local IBP" if x=="local" else "Global analytic")
    profile=st.checkbox("Radius profile",True)

chips=f"<span class='chip'>{'Synthetic demo' if mode=='Demo model' else 'Local audit'}</span><span class='chip'><a href='{GITHUB}' target='_blank'>GitHub ↗</a></span>"
st.markdown(f"<div class='vh'><div><div class='k'>VeriHyQ</div><div class='t'>Pre-deployment certificate checker</div><div class='s'>Audit a frozen hybrid quantum–classical model against robustness, stability, and reliability tolerances. Proof traces and numerical side conditions are re-checked separately; the model is never retrained.</div></div><div style='display:flex;gap:6px'>{chips}</div></div>",unsafe_allow_html=True)

ckpt=None; anchors_bytes=None
try:
    if mode=="Demo model": ckpt,ap=demo_paths(); anchors_bytes=Path(ap).read_bytes()
    elif mode=="Upload" and uploaded:
        p=Path(tempfile.mkdtemp())/uploaded.name; p.write_bytes(uploaded.getvalue()); ckpt=str(p); anchors_bytes=anchors_up.getvalue() if anchors_up else None
    elif mode=="Path on disk" and path and Path(path).is_file(): ckpt=path
except Exception as e: st.error(str(e)); st.stop()
if not ckpt: st.info("Choose a model artifact."); st.stop()
if source=="local" and not anchors_bytes: st.error("Local certification requires anchors; upload anchors or choose Global analytic."); st.stop()

spec=dict(tau_robust=float(tau),tau_stability=float(tau),tau_reliability=float(tau),radius_l2=float(radius),parameter_drift_frac=float(drift),noise_p_dep=float(p_dep),shots=int(shots),readout_error=0.0,beta=1e-3,encoder_mode="pure_state_tight",softmax_mode="tight",constant_source=source,input_lo=0.0,input_hi=1.0)
try: result=audit_cached(ckpt,anchors_bytes,spec)
except (ArtifactValidationError,ValueError) as e: st.error(f"Audit rejected: {e}"); st.stop()
except Exception as e: st.exception(e); st.stop()

certs=result["certificates"]; rob=next(c for c in certs if c["property"]=="robustness")
rstar=rob.get("certified_radius")
if source=="local": rstar=min(float(rstar),float(radius)) if rstar is not None else None
kc=result.get("kernel_check",{}); ok=bool(kc.get("all_verified")); overall=result["overall_verdict"]
cols=st.columns(3,gap="small")
with cols[0]: st.markdown(summary("Overall verdict",overall,f"τ = {fmt(tau)} · 3 trust properties",COLOR.get(overall,MUTED)),unsafe_allow_html=True)
with cols[1]: st.markdown(summary("Certified radius r*",fmt(rstar),f"declared r = {fmt(radius)} · {rob.get('scope','global')} scope",GREEN if rstar is not None and rstar>=radius else ORANGE),unsafe_allow_html=True)
with cols[2]: st.markdown(summary("Trace re-check","VERIFIED" if ok else "REJECTED",f"{kc.get('n_verified',0)}/{kc.get('n_certificates',3)} derivations · {result.get('runtime_sec',0):.2f}s",OK if ok else BAD),unsafe_allow_html=True)

st.markdown("<div class='section'><div class='stitle'>Certificates</div><div class='note'>bar marker = tolerance τ</div></div>",unsafe_allow_html=True)
cc=st.columns(3,gap="small")
for col,c in zip(cc,certs):
    with col: st.markdown(cert_card(c),unsafe_allow_html=True)
if any(c.get("vacuous") for c in certs): st.error("Vacuous certificate: at least one raw TV bound is ≥ 1 and therefore uninformative.")

if profile:
    rows=[]
    base={**spec,"tau_robust":.5,"tau_stability":.5,"tau_reliability":.5}
    for r in RADII:
        s={**base,"radius_l2":r}; rr=audit_cached(ckpt,anchors_bytes,s); c=next(x for x in rr["certificates"] if x["property"]=="robustness"); rows.append({"radius":r,"bound":float(c["bound"]),"plot":max(min(float(c["bound"]),1),1e-5)})
    df=pd.DataFrame(rows); passing=df[df.bound<=tau]; grid_r=float(passing.radius.max()) if len(passing) else 0.0
    st.markdown("<div class='section'><div class='stitle'>Certified robustness profile</div><div class='note'>re-certified at each radius</div></div>",unsafe_allow_html=True)
    basec=alt.Chart(df).encode(x=alt.X("radius:Q",scale=alt.Scale(type="log"),axis=alt.Axis(title="audit radius r (ℓ₂)",values=list(RADII),format=".3~g")),y=alt.Y("plot:Q",scale=alt.Scale(type="log",domain=[1e-4,1.05]),axis=alt.Axis(title="certified TV bound",values=[.001,.01,.1,1])))
    chart=basec.mark_line(color=BLUE,strokeWidth=2.2)+basec.mark_point(color=BLUE,filled=True,size=42)+alt.Chart(pd.DataFrame({"y":[tau]})).mark_rule(color=INK,strokeDash=[5,4]).encode(y="y:Q")+alt.Chart(pd.DataFrame({"x":[radius]})).mark_rule(color=ORANGE,strokeDash=[3,3],strokeWidth=1.8).encode(x="x:Q")
    if grid_r>0: chart=chart+alt.Chart(pd.DataFrame({"x":[grid_r]})).mark_rule(color=GREEN,strokeWidth=1.8).encode(x="x:Q")
    st.altair_chart(chart.properties(height=235).configure_view(stroke=None),use_container_width=True)

li=(result.get("empirical") or {}).get("local_lipschitz",{})
if li.get("applied"):
    st.markdown(f"<div class='strip' style='border-left-color:{OK}'><strong style='color:{INK}'>Local feature bound</strong> · L_feature {fmt(li.get('L_global'))} → {fmt(li.get('L_local'))} ({float(li.get('ratio_local_global',1)):.2f}× global) · {li.get('n_anchors',0)} anchors · scope r={fmt(li.get('radius_l2'))}</div>",unsafe_allow_html=True)

with st.expander("Audit details · proof traces · constants · downloads"):
    t1,t2,t3,t4=st.tabs(["Proof traces","Constants","Spec","Downloads"])
    with t1:
        for c in certs:
            st.markdown(f"**{c['property'].capitalize()}** · `{c.get('kernel_verdict','n/a')}`")
            st.dataframe(pd.DataFrame((c.get("proof_trace") or {}).get("steps",[])),use_container_width=True,hide_index=True)
    with t2: st.json(result.get("constants",{}))
    with t3: st.json(result.get("spec",{}))
    with t4:
        data=json.dumps({**result,"checkpoint":"demo" if PUBLIC else result.get("checkpoint")},indent=2,default=str)
        st.download_button("Download audit JSON",data,file_name="verihyq_audit.json",mime="application/json")
        st.download_button("Download HTML report",render_audit_html(result),file_name="verihyq_audit.html",mime="text/html")

st.caption("PASS means the supplied proof-backed constants establish the requested distributional tolerance inside the declared envelope; it does not certify task accuracy or behavior outside the modeled variation.")
