import io

import lasio
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as api
from lithology.data import load_blind_test


@pytest.fixture()
def client(models_root, monkeypatch):
    monkeypatch.setattr(api, "MODELS_DIR", models_root)
    with TestClient(api.app) as c:
        yield c


@pytest.fixture()
def well_payload(sample_dir):
    blind = load_blind_test(sample_dir)
    well = blind[blind.WELL == blind.WELL.iloc[0]].head(300)
    cols = ["DEPTH_MD", "GR", "RHOB", "NPHI", "DTC", "RDEP", "GROUP"]
    samples = well[cols].astype(object).where(well[cols].notna(), None).to_dict(orient="records")
    return {"well": "W-1", "samples": samples}


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "models_loaded": ["logs-only", "with-tops"]}
    info = client.get("/model").json()
    assert len(info["classes"]) == 12
    assert info["models"]["with-tops"]["n_features"] > info["models"]["logs-only"]["n_features"]


def test_predict_returns_one_row_per_sample(client, well_payload):
    response = client.post("/predict", json=well_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["n_samples"] == len(well_payload["samples"]) == len(body["predictions"])
    assert abs(sum(body["lithology_fractions"].values()) - 1) < 0.01
    first = body["predictions"][0]
    assert {"DEPTH_MD", "lithology", "code", "confidence"} <= set(first)
    assert "probabilities" not in first
    assert body["model_used"] == "with-tops"  # the payload has GROUP


def test_request_without_tops_uses_logs_only_model(client, well_payload):
    for sample in well_payload["samples"]:
        sample.pop("GROUP")
    assert client.post("/predict", json=well_payload).json()["model_used"] == "logs-only"


def test_predict_with_probabilities(client, well_payload):
    well_payload["include_probabilities"] = True
    body = client.post("/predict", json=well_payload).json()
    assert body["predictions"][0]["probabilities"]


def test_invalid_input_is_rejected(client):
    bad_gr = {"samples": [{"DEPTH_MD": 1000, "GR": -5}]}
    assert client.post("/predict", json=bad_gr).status_code == 422
    no_gr = {"samples": [{"DEPTH_MD": 1000}]}
    assert client.post("/predict", json=no_gr).status_code == 422
    duplicate = {"samples": [{"DEPTH_MD": 1000, "GR": 50}, {"DEPTH_MD": 1000, "GR": 60}]}
    assert client.post("/predict", json=duplicate).status_code == 422


def _las_bytes() -> bytes:
    las = lasio.LASFile()
    las.well["WELL"].value = "LAS-1"
    las.append_curve("DEPT", np.arange(100) * 0.152 + 1500, unit="M")
    las.append_curve("GR", np.r_[np.full(50, 110.0), np.full(50, 40.0)])
    las.append_curve("RHOZ", np.r_[np.full(50, 2.45), np.full(50, 2.25)])
    buf = io.StringIO()
    las.write(buf, version=2.0)
    return buf.getvalue().encode()


@pytest.mark.parametrize("output", ["json", "las", "csv"])
def test_predict_las_upload(client, output):
    files = {"file": ("well.las", _las_bytes(), "text/plain")}
    response = client.post(f"/predict/las?output={output}", files=files)
    assert response.status_code == 200
    if output == "json":
        body = response.json()
        assert body["well"] == "LAS-1" and body["n_samples"] == 100
        assert body["model_used"] == "logs-only"
        assert set(body["curves_used"]) == {"GR", "RHOB"}
    elif output == "las":
        assert "LITH_CODE" in response.text
    else:
        assert response.text.startswith("DEPTH_MD,lithology,confidence")


def test_bad_las_file(client):
    files = {"file": ("bad.las", b"this is not a las file", "text/plain")}
    assert client.post("/predict/las", files=files).status_code == 422


def test_no_model_gives_503(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODELS_DIR", tmp_path)
    with TestClient(api.app) as c:
        assert c.get("/health").json()["models_loaded"] == []
        assert c.post("/predict", json={"samples": [{"DEPTH_MD": 1, "GR": 50}]}).status_code == 503
