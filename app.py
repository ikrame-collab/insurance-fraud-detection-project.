"""Streamlit interface: run the three agents and the decision rules on one claim.

    streamlit run app.py
"""
from __future__ import annotations

import json
import os
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st

from demo import HIGH_RISK_TABULAR, LOW_RISK_TABULAR
from src.agents.common import ROOT, check_model_file
from src.pipeline import Claim, analyze_claim

st.set_page_config(page_title="Insurance Fraud Agents", page_icon="🛡️", layout="wide")

SAMPLES_DIR = ROOT / "samples"
NO_SAMPLE = "(none)"
DATA_NONE = "None (skip the Random Forest agent)"
DATA_LOW = "Low-risk example claim"
DATA_HIGH = "High-risk example claim"
DATA_CUSTOM = "Custom (edit the fields)"
NUMERIC_RANGES = {"WeekOfMonth": (1, 5), "WeekOfMonthClaimed": (1, 5), "Age": (0, 100),
                  "RepNumber": (1, 16), "Deductible": (300, 1000), "DriverRating": (1, 4),
                  "Year": (1994, 1996)}

ARCHITECTURE = """
digraph {
  rankdir=LR; node [shape=box, style=rounded];
  "Damage photo" -> "CNN agent\\n(MobileNetV2)";
  "Claim report" -> "Transformer agent\\n(local LLM, Ollama)";
  "Claim data" -> "Random Forest agent";
  "CNN agent\\n(MobileNetV2)" -> "Blackboard";
  "Transformer agent\\n(local LLM, Ollama)" -> "Blackboard";
  "Random Forest agent" -> "Blackboard";
  "Blackboard" -> "Decision rules\\n(deterministic)";
  "Decision rules\\n(deterministic)" -> "NORMAL / REVIEW /\\nINSUFFICIENT_EVIDENCE";
}
"""

# Quick scenarios for the person testing the app: they only fill in the inputs.
SCENARIOS = {
    "Consistent claim (expect NORMAL)": {
        "description": "Small dent on the rear bumper.", "data_mode": DATA_LOW, "sample": "minor"},
    "Suspicious claim (expect REVIEW)": {
        "description": "Just a tiny scratch on the bumper.", "data_mode": DATA_HIGH, "sample": "severe"},
    "Nothing supplied (expect INSUFFICIENT_EVIDENCE)": {
        "description": "", "data_mode": DATA_NONE, "sample": NO_SAMPLE},
}


# ------------------------------------------------------------------ helpers
def sample_photos() -> dict[str, Path]:
    if not SAMPLES_DIR.exists():
        return {}
    return {p.stem: p for p in sorted(SAMPLES_DIR.iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


def check_models() -> list[tuple[str, bool, str]]:
    rows = []
    for label, name in (("CNN model", "cnn_severity.pt"), ("Random Forest model", "rf_pipeline.pkl")):
        try:
            check_model_file(ROOT / "models" / name)
            rows.append((label, True, "ready"))
        except Exception as exc:
            rows.append((label, False, str(exc)))
    return rows


def check_ollama() -> tuple[bool, str]:
    base = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=2) as response:
            names = [m["name"] for m in json.loads(response.read()).get("models", [])]
    except Exception:
        return False, "Ollama is not running (start the Ollama app)"
    if model not in names:
        return False, f"model {model} is not installed (run: ollama pull {model})"
    return True, f"{model} ready"


def rf_form_options():
    """Field names and the exact categories the Random Forest was trained with."""
    try:
        from src.agents.random_forest_agent import _load_rf

        rf = _load_rf()
        pre = rf["pipe"].named_steps["preprocess"]
        cat_columns = pre.transformers_[1][2]
        categories = pre.named_transformers_["cat"].named_steps["onehot"].categories_
        return {c: [str(v) for v in values] for c, values in zip(cat_columns, categories)}, rf["columns"]
    except Exception:
        return None


def tabular_form(options: dict, columns: list[str], base: dict) -> dict:
    values, grid = {}, st.columns(3)
    for i, column in enumerate(columns):
        with grid[i % 3]:
            if column in options:
                choices = options[column]
                default = str(base.get(column))
                values[column] = st.selectbox(
                    column, choices, index=choices.index(default) if default in choices else 0,
                    key=f"field_{column}")
            else:
                low, high = NUMERIC_RANGES.get(column, (0, 100))
                start = int(min(max(base.get(column, low), low), high))
                values[column] = st.number_input(column, min_value=low, max_value=high,
                                                 value=start, step=1, key=f"field_{column}")
    return values


def apply_scenario() -> None:
    scenario = SCENARIOS.get(st.session_state.get("scenario"))
    if not scenario:
        return
    st.session_state["description"] = scenario["description"]
    st.session_state["data_mode"] = scenario["data_mode"]
    if scenario["sample"] == NO_SAMPLE or scenario["sample"] in sample_photos():
        st.session_state["sample"] = scenario["sample"]


# ------------------------------------------------------------------ results
def show_cnn(ev: dict) -> None:
    st.subheader("CNN agent")
    st.caption("Damage severity from the photo")
    if ev["status"] != "ok":
        st.warning(ev["explanation"][0] if ev.get("explanation") else "not run")
        return
    payload = ev["payload"]
    st.metric("Damage severity", payload["severity"].capitalize(), f"{ev['score']:.0%} confidence",
              delta_color="off")
    st.bar_chart(pd.Series(payload["probabilities"], name="probability"))


def show_transformer(ev: dict) -> None:
    st.subheader("Transformer agent")
    st.caption("Severity claimed in the report (local LLM)")
    if ev["status"] != "ok":
        st.warning(ev["explanation"][0] if ev.get("explanation") else "not run")
        return
    payload = ev["payload"]
    st.metric("Severity claimed", payload["claimed_severity"].capitalize())
    if payload["summary"]:
        st.write(payload["summary"])
    if payload["red_flags"]:
        st.write("Red flags (for the reviewer, not used to decide):")
        for flag in payload["red_flags"]:
            st.write("- " + flag)
    else:
        st.write("No red flags reported.")


def show_forest(ev: dict) -> None:
    st.subheader("Random Forest agent")
    st.caption("Fraud probability from the claim data")
    if ev["status"] != "ok":
        st.warning(ev["explanation"][0] if ev.get("explanation") else "not run")
        return
    threshold = ev["payload"]["threshold"]
    st.metric("Fraud probability", f"{ev['score']:.1%}", f"threshold {threshold:.0%}", delta_color="off")
    st.progress(min(max(ev["score"], 0.0), 1.0))
    st.write("Above the threshold: **flag raised**." if ev["score"] >= threshold
             else "Below the threshold: no flag.")


def show_result(result: dict) -> None:
    decision = result["decision"]
    if decision == "NORMAL":
        st.success("DECISION: NORMAL. No flag was raised.")
    elif decision == "REVIEW":
        st.error("DECISION: REVIEW. Send this claim to a human reviewer.")
    else:
        st.warning("DECISION: INSUFFICIENT_EVIDENCE. There is not enough information to decide.")

    if result["flags"]:
        st.write("**Why it was flagged**")
        for flag in result["flags"]:
            st.write("- " + flag)
    if result["notes"]:
        st.write("**Notes**")
        for note in result["notes"]:
            st.write("- " + note)

    evidence = result["evidence"]
    left, middle, right = st.columns(3)
    with left:
        show_cnn(evidence["cnn"])
    with middle:
        show_transformer(evidence["transformer"])
    with right:
        show_forest(evidence["random_forest"])

    with st.expander("Full structured result (JSON)"):
        st.json(result)


# --------------------------------------------------------------------- page
with st.sidebar:
    st.header("System status")
    for label, ok, message in check_models():
        st.write(f"{'✅' if ok else '❌'} {label}: {message}")
    ollama_ok, ollama_message = check_ollama()
    st.write(f"{'✅' if ollama_ok else '❌'} Text agent: {ollama_message}")
    st.caption("An agent that cannot run reports 'unavailable'. Nothing is ever invented.")

st.title("🛡️ Insurance Fraud Agents")
st.caption("Triage tool: three agents examine a car insurance claim and deterministic rules "
           "decide whether it needs human review. It never makes a final fraud decision.")

with st.expander("Architecture"):
    st.graphviz_chart(ARCHITECTURE)

st.session_state.setdefault("description", "")
st.session_state.setdefault("data_mode", DATA_NONE)
st.session_state.setdefault("sample", NO_SAMPLE)

st.selectbox("Quick scenario (fills in the inputs below)", ["(choose one)", *SCENARIOS],
             key="scenario", on_change=apply_scenario)

photo_col, report_col, data_col = st.columns(3)
samples = sample_photos()

with photo_col:
    st.subheader("1. Damage photo")
    uploaded = st.file_uploader("Upload a photo of the damaged car", type=["jpg", "jpeg", "png"])
    if samples:
        st.selectbox("...or use a sample photo", [NO_SAMPLE, *samples], key="sample")
    if uploaded is not None:
        st.image(uploaded.getvalue(), width=260)
    elif samples and st.session_state["sample"] in samples:
        st.image(str(samples[st.session_state["sample"]]), width=260)

with report_col:
    st.subheader("2. Claim report")
    description = st.text_area("What the claimant wrote", key="description", height=180)

with data_col:
    st.subheader("3. Claim data")
    data_mode = st.selectbox("Policy and claim fields",
                             [DATA_NONE, DATA_LOW, DATA_HIGH, DATA_CUSTOM], key="data_mode")

tabular = None
if data_mode == DATA_LOW:
    tabular = LOW_RISK_TABULAR
elif data_mode == DATA_HIGH:
    tabular = HIGH_RISK_TABULAR
elif data_mode == DATA_CUSTOM:
    form = rf_form_options()
    if form is None:
        st.warning("The Random Forest model could not be loaded, so the custom form is unavailable.")
    else:
        with st.expander("Claim fields", expanded=True):
            tabular = tabular_form(form[0], form[1], LOW_RISK_TABULAR)
if tabular is not None and data_mode != DATA_CUSTOM:
    with st.expander("View the claim data that will be used"):
        st.json(tabular)

if st.button("Analyze claim", type="primary"):
    image_path, temp_path = None, None
    try:
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix or ".jpg") as f:
                f.write(uploaded.getvalue())
            temp_path = image_path = f.name
        elif samples and st.session_state["sample"] in samples:
            image_path = str(samples[st.session_state["sample"]])
        claim = Claim("UI-CLAIM", description.strip() or None, image_path, tabular)
        with st.spinner("The agents are working (the local LLM can take up to a minute)..."):
            st.session_state["result"] = analyze_claim(claim)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

if "result" in st.session_state:
    st.divider()
    st.header("Result")
    show_result(st.session_state["result"])
