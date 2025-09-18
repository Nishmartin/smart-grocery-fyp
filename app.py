# app.py
"""
Streamlit demo app for Smart Grocery (MBA + TS + Hybrid)
- Buttons to run pipelines (runs python scripts in your repo)
- Previews output CSVs (rules, forecasts, recommendations)
- Allows download of outputs
- Small file upload utility (optional) to replace datasets for quick testing

IMPORTANT: Edit the CONFIG block below to set correct paths for your environment.
"""

import streamlit as st
import pandas as pd
import subprocess
import os
import time
from pathlib import Path

st.set_page_config(page_title="Smart Grocery Demo", layout="wide")

# ----------------- CONFIG (EDIT THESE PATHS TO MATCH YOUR SYSTEM) -----------------
# Path to root of your project (where mba_analysis.py, hybrid_full_chunked.py, ts script live)
PROJECT_ROOT = Path.cwd()  # by default uses the app folder; change to e.g. Path("C:/.../AFEEF FYP PART1")

# Python command to run in your venv. On Windows in .venv use: ".venv\\Scripts\\python"
PYTHON_CMD = "python"

# Script filenames (assumed in PROJECT_ROOT). Edit if different.
MBA_SCRIPT = PROJECT_ROOT / "C:/Users/Merline/Desktop/AFEEF FYP PT1/AFEEF FYP PART1/mba_analysis.py"
HYBRID_SCRIPT = PROJECT_ROOT / "C:/Users/Merline/Desktop/AFEEF FYP PT1/AFEEF FYP PART1/hybrid.py"
TS_SCRIPT = PROJECT_ROOT / "C:/Users/Merline/Desktop/AFEEF FYP PT1/AFEEF FYP PART1/ts_forecasting_single_eval.py"  # or your ts driver script

# Output locations created by your scripts. Keep these consistent with your pipelines.
MBA_RULES_CSV = PROJECT_ROOT / "C:/Users/Merline/Desktop/AFEEF FYP PT1/AFEEF FYP PART1/outputs/mba/association_rules.csv"
FORECASTS_DIR = PROJECT_ROOT / "C:/Users/Merline/Desktop/AFEEF FYP PT1/AFEEF FYP PART1/outputs/ts"
HYBRID_DIR = PROJECT_ROOT / "C:/Users/Merline/Desktop/AFEEF FYP PT1/AFEEF FYP PART1/outputs/hybrid"

# Optional: daily_agg path (for preview)
DAILY_AGG = PROJECT_ROOT / "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/daily_agg.csv"
# ---------------------------------------------------------------------------------

# Ensure output dirs exist in UI
for p in [MBA_RULES_CSV.parent, FORECASTS_DIR, HYBRID_DIR]:
    p.mkdir(parents=True, exist_ok=True)

st.title("Smart Grocery — FYP Demo")
st.markdown("Interactive demo: run pipelines (MBA, Time Series, Hybrid), preview outputs, and download results.")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Run pipelines")
    if st.button("Run Market Basket Analysis (Apriori)"):
        st.info("Running MBA script... this may take a while for big data.")
        with st.spinner("Running mba_analysis.py ..."):
            proc = subprocess.run([PYTHON_CMD, str(MBA_SCRIPT)], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        if proc.returncode == 0:
            st.success("MBA completed successfully.")
        else:
            st.error("MBA failed. See console output below.")
        st.code(proc.stdout + "\n\n" + proc.stderr)

    if st.button("Run Time-Series Forecasts (TS)"):
        st.info("Running TS forecasting script...")
        with st.spinner("Running TS script ..."):
            proc = subprocess.run([PYTHON_CMD, str(TS_SCRIPT)], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        if proc.returncode == 0:
            st.success("TS script finished.")
        else:
            st.error("TS script failed. See console output below.")
        st.code(proc.stdout + "\n\n" + proc.stderr)

    if st.button("Run Hybrid Recommender"):
        st.info("Running Hybrid script...")
        with st.spinner("Running hybrid_full_chunked.py ..."):
            proc = subprocess.run([PYTHON_CMD, str(HYBRID_SCRIPT)], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        if proc.returncode == 0:
            st.success("Hybrid recommender completed.")
        else:
            st.error("Hybrid failed. See console output below.")
        st.code(proc.stdout + "\n\n" + proc.stderr)

with col2:
    st.header("Quick utilities")
    uploaded = st.file_uploader("Upload small CSV (optional) to replace small dataset for testing", type=["csv"])
    if uploaded is not None:
        fname = st.text_input("Save uploaded file as (relative to project root, e.g. datasets/test.csv):", "datasets/temp_upload.csv")
        if st.button("Save uploaded file to project"):
            dest = PROJECT_ROOT / fname
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                f.write(uploaded.getbuffer())
            st.success(f"Saved uploaded file to {dest}")
            st.info("Now edit script input paths if you want the pipelines to use this file.")

st.markdown("---")
st.header("Preview outputs")

# helper to preview csv
def preview_csv(path: Path, n=100):
    if not path.exists():
        st.warning(f"File not found: {path}")
        return
    try:
        df = pd.read_csv(path, nrows=n)
        st.dataframe(df)
        st.download_button(label="Download CSV", data=path.read_bytes(), file_name=path.name)
    except Exception as e:
        st.error(f"Error loading {path}: {e}")

st.subheader("Association rules (MBA)")
preview_csv(MBA_RULES_CSV, n=200)

st.subheader("Time-series outputs (Forecast files in outputs/ts)")
if FORECASTS_DIR.exists():
    files = sorted([p for p in FORECASTS_DIR.glob("*.csv")], key=lambda x: x.stat().st_mtime, reverse=True)
    if files:
        sel = st.selectbox("Select forecast CSV", [f.name for f in files])
        if sel:
            preview_csv(FORECASTS_DIR / sel, n=200)
    else:
        st.info("No CSV files in outputs/ts (run TS pipeline)")
else:
    st.info("Forecasts directory missing: " + str(FORECASTS_DIR))

st.subheader("Hybrid recommendations")
if HYBRID_DIR.exists():
    rec_files = sorted([p for p in HYBRID_DIR.glob("*.csv")], key=lambda x: x.stat().st_mtime, reverse=True)
    if rec_files:
        rec_sel = st.selectbox("Select recommendations CSV", [f.name for f in rec_files], key="rec_sel")
        if rec_sel:
            preview_csv(HYBRID_DIR / rec_sel, n=200)
    else:
        st.info("No recommendations found. Run Hybrid script.")
else:
    st.info("Hybrid output directory missing: " + str(HYBRID_DIR))

st.markdown("---")
st.caption("If scripts are long-running, Streamlit Cloud may time out; for heavy processing prefer running pipelines locally and use this app to preview outputs.")

st.sidebar.header("About")
st.sidebar.write("Smart Grocery — FYP demo app. For deployment, push this repo to GitHub and connect to Streamlit Cloud.")
st.sidebar.write("Edit CONFIG path variables in the top of app.py to match your folder structure.")

