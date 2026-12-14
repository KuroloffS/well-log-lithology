import io

import lasio
import numpy as np
import pytest

from lithology.las_io import predictions_to_las, read_las


def make_las(curves: dict[str, np.ndarray], depth_unit: str = "M", well: str = "TEST-1") -> str:
    las = lasio.LASFile()
    las.well["WELL"].value = well
    depth = np.arange(20) * 0.5 + 1000
    las.append_curve("DEPT", depth, unit=depth_unit)
    for name, values in curves.items():
        las.append_curve(name, values)
    buf = io.StringIO()
    las.write(buf, version=2.0)
    return buf.getvalue()


def test_vendor_mnemonics_are_mapped_to_force_names():
    n = 20
    text = make_las(
        {
            "GRC": np.full(n, 80.0),
            "RHOZ": np.full(n, 2.4),
            "TNPH": np.full(n, 0.3),
            "DT": np.full(n, 100.0),
            "ILD": np.full(n, 5.0),
        }
    )
    df = read_las(text)
    assert {"GR", "RHOB", "NPHI", "DTC", "RDEP"} <= set(df.columns)
    assert df.attrs["curve_mapping"]["RHOB"] == "RHOZ"
    assert df.WELL.iloc[0] == "TEST-1"
    assert df.DEPTH_MD.iloc[0] == pytest.approx(1000.0)


def test_depth_in_feet_is_converted_to_metres():
    df = read_las(make_las({"GR": np.full(20, 50.0)}, depth_unit="FT"))
    assert df.DEPTH_MD.iloc[0] == pytest.approx(1000 * 0.3048)


def test_null_values_become_nan():
    gr = np.full(20, 60.0)
    gr[3] = -999.25
    df = read_las(make_las({"GR": gr}).encode())
    assert np.isnan(df.GR.iloc[3])


def test_missing_gamma_ray_is_an_error():
    with pytest.raises(ValueError, match="gamma-ray"):
        read_las(make_las({"RHOB": np.full(20, 2.4)}))


def test_predictions_written_as_las():
    depth = np.array([1000.0, 1000.5, 1001.0])
    text = predictions_to_las(depth, np.array([2, 2, 0]), np.array([0.9, 0.8, 0.7]), "W-1")
    las = lasio.read(io.StringIO(text))
    assert las["LITH_CODE"].tolist() == [65000, 65000, 30000]
    assert las.well["WELL"].value == "W-1"


def test_location_curves_are_kept_and_first_curve_is_depth():
    df = read_las(make_las({"GR": np.full(20, 70.0), "x_loc": np.full(20, 433904.0), "DEPTH_MD": np.full(20, -999.25)}))
    assert df.X_LOC.iloc[0] == pytest.approx(433904.0)
    assert df.DEPTH_MD.notna().all()  # depth comes from the index curve, not a DEPTH_MD data column
