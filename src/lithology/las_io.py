"""Read LAS well-log files into the FORCE column layout, and write predictions back as LAS.

LAS (Log ASCII Standard) is the plain-text format the industry uses to exchange well
logs. Each service company names curves differently (GR / GRC, RHOB / RHOZ, DT / DTC),
so curve names are mapped to FORCE names with the alias table below.
"""

from __future__ import annotations

import io
from pathlib import Path

import lasio
import numpy as np
import pandas as pd

from lithology.labels import CODES, NAMES

# FORCE name -> accepted LAS mnemonics (upper case). The first match in the file wins.
ALIASES: dict[str, list[str]] = {
    "GR": ["GR", "GRC", "GR_EDTC", "HGR", "GRD", "ECGR"],
    "RHOB": ["RHOB", "RHOZ", "DEN", "ZDEN", "HDEN", "RHO8"],
    "NPHI": ["NPHI", "TNPH", "NPOR", "CNC", "NEU", "HNPO", "NPHI_LS"],
    "DTC": ["DTC", "DT", "DTCO", "AC", "DT4P"],
    "RDEP": ["RDEP", "ILD", "RT", "LLD", "RD", "AT90", "RLA5", "HDRS"],
    "RMED": ["RMED", "ILM", "RM", "LLS", "AT30", "RLA3", "HMRS"],
    "RSHA": ["RSHA", "SFL", "SFLU", "AT10", "RLA1"],
    "PEF": ["PEF", "PE", "PEFZ", "HPEF"],
    "CALI": ["CALI", "CAL", "HCAL", "C1", "CALS"],
    "SP": ["SP", "SSP"],
    "BS": ["BS", "BIT"],
    "DRHO": ["DRHO", "HDRA", "ZCOR", "DCOR"],
}
LOCATION = ["X_LOC", "Y_LOC", "Z_LOC"]
FEET_UNITS = {"F", "FT", "FEET", "FOOT"}
FEET_TO_M = 0.3048
# Values used for "no data". The header's NULL value is applied by lasio, but many files
# declare one sentinel and use another, so the common ones are removed as well.
NULL_SENTINELS = [-999.25, -9999.25, -999.0, -9999.0]


def _read(source: str | Path | bytes) -> lasio.LASFile:
    if isinstance(source, bytes):
        source = source.decode("utf-8", errors="replace")
    if isinstance(source, str) and "\n" in source:
        return lasio.read(io.StringIO(source))
    return lasio.read(str(source))


def read_las(source: str | Path | bytes) -> pd.DataFrame:
    """Return a DataFrame with WELL, DEPTH_MD (metres) and whichever FORCE curves were found.

    `source` may be a file path, the LAS text, or the raw bytes of an upload.
    """
    las = _read(source)
    raw = las.df().reset_index().replace(NULL_SENTINELS, np.nan)
    raw.columns = [str(c).upper() for c in raw.columns]

    # The first curve of a LAS file is the index (depth) curve.
    depth = pd.to_numeric(raw[raw.columns[0]], errors="coerce")
    depth_unit = str(las.curves[0].unit or las.well["STRT"].unit or "").strip().upper()
    if depth_unit in FEET_UNITS:
        depth = depth * FEET_TO_M

    out = pd.DataFrame({"DEPTH_MD": depth})
    found = {}
    for force_name, aliases in ALIASES.items():
        match = next((a for a in aliases if a in raw.columns), None)
        if match is not None:
            out[force_name] = pd.to_numeric(raw[match], errors="coerce").to_numpy()
            found[force_name] = match
    for col in LOCATION:
        if col in raw.columns:
            out[col] = pd.to_numeric(raw[col], errors="coerce").to_numpy()

    well_name = str(las.well["WELL"].value).strip() if "WELL" in las.well else ""
    out.insert(0, "WELL", well_name or "uploaded_well")
    out.attrs["curve_mapping"] = found
    out = out.dropna(subset=["DEPTH_MD"]).reset_index(drop=True)
    if "GR" not in out.columns:
        raise ValueError("no gamma-ray curve found; GR is required (accepted names: " + ", ".join(ALIASES["GR"]) + ")")
    return out


def predictions_to_las(depth: np.ndarray, classes: np.ndarray, confidence: np.ndarray, well: str) -> str:
    """Build a LAS file with the predicted lithology code, class index and confidence."""
    las = lasio.LASFile()
    las.well["WELL"].value = well
    las.well["STRT"].value = float(np.min(depth))
    las.well["STOP"].value = float(np.max(depth))
    las.well["STRT"].unit = las.well["STOP"].unit = "M"
    las.append_curve("DEPT", np.asarray(depth, dtype=float), unit="M", descr="Measured depth")
    codes = np.array([CODES[int(i)] for i in classes], dtype=float)
    las.append_curve("LITH_CODE", codes, descr="Predicted FORCE lithology code")
    las.append_curve("LITH_CLASS", np.asarray(classes, dtype=float), descr="Class index 0-11")
    las.append_curve("LITH_CONF", np.asarray(confidence, dtype=float), unit="V/V", descr="Model confidence")
    las.other = "Class index: " + ", ".join(f"{i}={n}" for i, n in enumerate(NAMES))
    buffer = io.StringIO()
    las.write(buffer, version=2.0)
    return buffer.getvalue()
