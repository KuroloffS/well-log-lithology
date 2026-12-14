"""Streamlit demo: upload a LAS file (or pick a test well) and see the predicted lithology.

streamlit run demo/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lithology.data import TARGET, read_force_csv  # noqa: E402
from lithology.labels import NAMES  # noqa: E402
from lithology.las_io import read_las  # noqa: E402
from lithology.plots import plot_well  # noqa: E402
from lithology.predictor import Predictor  # noqa: E402

MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
# Blind test wells: the full download if present, else the copy bundled with the demo
# (10 FORCE 2020 blind wells, CC BY 4.0), else synthetic wells.
BLIND_FILES = [
    ROOT / "data" / "raw" / "hidden_test.csv",
    ROOT / "demo" / "blind_wells.csv.gz",
    ROOT / "data" / "sample" / "hidden_test.csv",
]

st.set_page_config(page_title="Well-log lithology", layout="wide")
st.title("Lithology from well logs")
st.caption("LightGBM trained on 98 North Sea wells (FORCE 2020). Predicts 12 rock types along the borehole.")


@st.cache_resource
def get_predictor() -> Predictor:
    return Predictor.load(MODELS_DIR)


@st.cache_data
def get_blind_wells() -> pd.DataFrame | None:
    for path in BLIND_FILES:
        if path.exists():
            return read_force_csv(path)
    return None


predictor = get_predictor()
if not predictor.models:
    st.error(f"No trained model in {MODELS_DIR}. Run `make train-sample` or `make train` first.")
    st.stop()

source = st.radio("Input", ["Upload a LAS file", "Blind test well"], index=1, horizontal=True)
well_df, truth = None, None
if source == "Upload a LAS file":
    upload = st.file_uploader("LAS 2.0 file", type=["las", "LAS"])
    if upload is not None:
        try:
            well_df = read_las(upload.getvalue())
            st.write("Curves found:", well_df.attrs.get("curve_mapping", {}))
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
else:
    blind = get_blind_wells()
    if blind is None:
        st.info("No test wells found. Run `make data` or `make sample`.")
    else:
        name = st.selectbox("Well", sorted(blind.WELL.unique()))
        well_df = blind[blind.WELL == name].sort_values("DEPTH_MD").reset_index(drop=True)
        truth = well_df[TARGET].to_numpy()
        if not st.checkbox("Use formation tops (GROUP / FORMATION)", value=True):
            well_df = well_df.drop(columns=["GROUP", "FORMATION"])

if well_df is not None:
    well_df = well_df.sort_values("DEPTH_MD").reset_index(drop=True)
    model_used, proba = predictor.predict_proba(well_df)
    pred = proba.argmax(axis=1)
    st.caption(f"Model used: **{model_used}**")
    col_plot, col_stats = st.columns([3, 1])
    with col_plot:
        st.pyplot(plot_well(well_df, pred, truth=truth, title=str(well_df.WELL.iloc[0])))
    with col_stats:
        if truth is not None:
            st.metric("Accuracy vs geologist interpretation", f"{(pred == truth).mean():.1%}")
        fractions = pd.Series([NAMES[i] for i in pred]).value_counts(normalize=True).rename("share")
        st.dataframe(fractions.to_frame().style.format("{:.1%}"))
    out = pd.DataFrame({"DEPTH_MD": well_df.DEPTH_MD, "lithology": [NAMES[i] for i in pred]})
    st.download_button("Download predictions (CSV)", out.to_csv(index=False), file_name="lithology.csv")
