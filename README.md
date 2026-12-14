# Lithology Prediction from Well Logs

![CI](https://github.com/KuroloffS/well-log-lithology/actions/workflows/ci.yml/badge.svg)

Predicts the rock type (12 classes: sandstone, shale, limestone, chalk, halite, coal and more)
at every depth of a borehole from wireline logs such as gamma ray, density, neutron porosity,
resistivity and sonic. The model is trained on 98 North Sea wells from the FORCE 2020
competition and scored with the competition's geology-aware penalty matrix. It is served
through a FastAPI endpoint that accepts industry-standard LAS files, and a Streamlit viewer
draws the logs next to the predicted lithology column.

<!-- Live demo: add the URL here after deploying, as **Live demo:** <url> -->

**Stack:** Python, LightGBM, pandas, NumPy, lasio (LAS files), FastAPI, Pydantic, Streamlit, Matplotlib, pytest, Docker, GitHub Actions

![Blind well: logs, geologist interpretation and prediction](docs/images/blind_well_log.png)

## Results

All numbers are on wells the model never saw in training. Reproduce them with `make data train evaluate`.

| Model | Penalty score (0 = perfect) | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| **with-tops**, 10 blind test wells | **−0.528** | **79.4%** | **0.62** |
| with-tops, 10 validation wells (open test set) | −0.477 | 81.2% | 0.50 |
| **logs-only**, 10 blind test wells | **−0.712** | **74.7%** | 0.47 |
| with-tops model sent wells without tops (for comparison) | −0.942 | 69.0% | 0.27 |
| Baseline: always "Shale", blind wells | −1.308 | 58.7% | 0.07 |

- **Competition context:** 12 of the 13 finalist models scored between −0.469 (1st place) and −0.526 (12th) on the same blind wells. This is one LightGBM model with no ensembling, and it trains in about 4 minutes on a 2-core CPU.
- **Two models:** *with-tops* uses formation tops (GROUP / FORMATION) and well location. *logs-only* uses curves only, which is what a LAS file from the field usually contains. The API picks the model for each request (see "How it works", step 6).
- **Speed:** a full well (20,494 depth samples, a real LAS file) is predicted in about 0.5 s through the API.

Per lithology on the blind wells (with-tops):

| Lithology | Precision | Recall | F1 | Samples |
| --- | --- | --- | --- | --- |
| Shale | 0.85 | 0.94 | 0.89 | 71,827 |
| Halite | 1.00 | 0.70 | 0.82 | 6,498 |
| Sandstone | 0.78 | 0.80 | 0.79 | 14,045 |
| Anhydrite | 0.84 | 0.71 | 0.77 | 597 |
| Coal | 0.72 | 0.79 | 0.75 | 244 |
| Limestone | 0.68 | 0.70 | 0.69 | 8,374 |
| Tuff | 0.65 | 0.62 | 0.63 | 941 |
| Chalk | 0.87 | 0.49 | 0.63 | 2,905 |
| Sandstone/Shale | 0.53 | 0.32 | 0.40 | 12,283 |
| Marl | 0.33 | 0.31 | 0.32 | 4,396 |
| Dolomite | 0.43 | 0.09 | 0.15 | 287 |

<img src="docs/images/confusion_matrix.png" alt="Confusion matrix on the blind wells" width="560">

**Error analysis.** Most errors are between geologically similar rocks, which the penalty matrix
charges less for:
- Half of the mixed "Sandstone/Shale" intervals are called Shale.
- 37% of Chalk is called Limestone. Both are carbonates, and this mistake costs 1.375 instead of up to 4.
- Marl and Dolomite are the weakest classes: they are rare and have log responses that overlap with shale and limestone.
- Accuracy per blind well ranges from 65% to 92%.

### Experiments

All variants were trained on the same 98 wells, and the variant with the best **validation** score
was kept. The blind column is shown for transparency.

| Variant (with tops) | Validation | Blind |
| --- | --- | --- |
| **Chosen:** logs + engineered features + well location + tops | **−0.477** | −0.528 |
| Without the engineered features | −0.528 | −0.498 |
| Without well location (X, Y, Z) | −0.526 | −0.520 |
| With class weights (rare rocks weigh more, power 0.3) | −0.488 | −0.485 |

With only 10 wells in each set, the ranking of the variants changes between the two sets, so
differences under about 0.05 are within well-to-well noise. Choosing the variant with grouped
cross-validation over all 108 labelled wells would be more reliable (see next steps).

## Architecture

```mermaid
flowchart LR
    A[FORCE 2020 data<br/>98 train, 10 validation,<br/>10 blind wells] --> B[features.py<br/>per-well scaling, petrophysics,<br/>depth windows]
    B --> C[train.py<br/>LightGBM, early stopping<br/>on the penalty score]
    C --> D[(models/with-tops<br/>models/logs-only)]
    E[LAS file or JSON samples] --> F[FastAPI<br/>/predict, /predict/las]
    D --> F
    F --> G[Lithology per depth<br/>JSON, LAS or CSV]
    D --> H[Streamlit log viewer]
```

## Quickstart

The trained models are included in `models/`, so the API works right after installing.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -r requirements-demo.txt
make test            # 50 tests, about 5 seconds
make serve           # open http://localhost:8000/docs
make data            # FORCE 2020 data, about 160 MB, into data/raw
make demo            # log viewer at http://localhost:8501 (pick a blind well)
```

No `make` (Windows PowerShell)? Run the commands directly:

```powershell
$env:PYTHONPATH = "src;."
pytest -q
uvicorn app.main:app --port 8000
python scripts/download_data.py
streamlit run demo/streamlit_app.py
```

### Predict a LAS file

In Windows PowerShell, type `curl.exe` instead of `curl`.

```bash
curl -F "file=@my_well.las" http://localhost:8000/predict/las                       # JSON
curl -F "file=@my_well.las" "http://localhost:8000/predict/las?output=las" -o out.las # lithology as a LAS curve
```

Curve names from different service companies are mapped automatically (for example RHOZ → RHOB,
TNPH → NPHI, DT → DTC, ILD → RDEP), and depth in feet is converted to metres. Only DEPTH_MD and GR
are required; LightGBM handles missing curves.

### Predict from JSON

`POST /predict` with `{"well": "...", "samples": [{"DEPTH_MD": 1500.0, "GR": 110.2, "RHOB": 2.45, ...}]}`.
Add `GROUP` / `FORMATION` to use the with-tops model. The response includes `model_used`. Set
`"include_probabilities": true` to get class probabilities for each depth.

## Train and evaluate

```bash
make data        # download train.csv, open test and blind test files
make train       # both models (about 5 minutes on a laptop CPU)
make evaluate    # blind-well metrics and plots in reports/with-tops and reports/logs-only
```

The data split never puts the same well in two sets:

| Set | Wells | Samples | Used for |
| --- | --- | --- | --- |
| `train.csv` | 98 | 1,170,511 | training |
| Open test (`leaderboard_test_*.csv`) | 10 | 136,786 | early stopping, smoothing window, choosing the variant |
| Blind test (`hidden_test.csv`) | 10 | 122,397 | final score only |

No download needed for a quick check: `make sample train-sample evaluate-sample` trains on synthetic
FORCE-format wells into `models/sample/`, so the real models stay untouched. Synthetic scores only
show that the code runs; they say nothing about real accuracy.

## Project structure

```
src/lithology/
  labels.py      12 lithology classes, colours, FORCE penalty matrix
  data.py        loading FORCE CSVs, split by well
  features.py    feature engineering, shared by training and serving
  model.py       LightGBM training, early stopping on the penalty score, depth smoothing, save/load
  predictor.py   routes each well to the with-tops or logs-only model
  metrics.py     penalty score, per-class and per-well reports
  train.py       training command
  evaluate.py    blind-well evaluation, plots, CI quality gate
  las_io.py      LAS reading (curve aliases, units, null values) and LAS output
  plots.py       well-log plot and confusion matrix
  synthetic.py   synthetic FORCE-format wells for tests and CI
app/             FastAPI service: /health, /model, /predict, /predict/las
demo/            Streamlit log viewer
models/          trained models (LightGBM text format + JSON metadata)
tests/           50 tests: metrics, features, data split, model, LAS, routing, API
```

## How it works

Read the files in this order: `labels.py` → `features.py` → `model.py` → `train.py` → `predictor.py` → `app/main.py`.

1. **Split by well** (`data.py`). Samples are 15 cm apart, so neighbouring rows are almost identical. A random row split would put the same rock layer in train and test and inflate the score. The real use case is a new well, so every evaluation uses wells the model has never seen.
2. **Geology-aware metric** (`labels.py`, `metrics.py`). The FORCE penalty matrix charges 0 for a correct answer, about 1.4–2 for a close mistake (Chalk vs Limestone, Shale vs Marl) and up to 4 for a far one (Shale vs Anhydrite). The score is minus the mean penalty. Accuracy alone would hide which mistakes are dangerous.
3. **Features a petrophysicist would use** (`features.py`):
   - Gamma ray scaled within each well, because GR tools are calibrated differently from well to well.
   - Density porosity and neutron-density separation (large in shale, near zero in clean sand).
   - Log of resistivity.
   - Caliper minus bit size (washouts in soft rock).
   - Moving mean and standard deviation over about 0.8 m and 3.8 m windows, and depth gradients. A geologist reads the shape of the log, not single points.
4. **Missing curves are normal.** Some curves are missing in most samples (shear sonic in 85%, neutron porosity in 35%). LightGBM handles missing values natively, and `n_curves` tells the model how much information it has.
5. **Training** (`model.py`). LightGBM multiclass with large leaves (min 1,000 samples) and regularised category splits, so the model cannot memorise single wells. Early stopping watches the penalty score itself on the validation wells, not log-loss. Smoothing the probabilities along depth was tested (window chosen on validation): it helped the logs-only model slightly and the with-tops model not at all.
6. **Two models, automatic routing** (`predictor.py`). Formation tops are the strongest features, but LAS files from the field rarely carry them. Sending a well without tops to the with-tops model drops the blind score from −0.53 to −0.94, while the dedicated logs-only model gets −0.71. The API checks each request and uses the right model.
7. **Serving** (`app/`). The API uses the same `build_features` code as training, so there is no training/serving skew. Pydantic rejects impossible values (GR below 0, RHOB outside 1–3.5 g/cc), and the endpoint rejects duplicate depths. Models are saved as LightGBM text plus JSON, with no pickle files.
8. **CI** (`.github/workflows/ci.yml`). Every push runs lint and 50 tests, trains both models on synthetic wells, fails if the score is below a quality gate, checks that the released models load, and builds the Docker image.

## Limitations and next steps

- Choose model variants with grouped cross-validation over all 108 labelled wells instead of one 10-well validation set.
- Sequence models along depth (1D CNN or BiLSTM over a window of samples) to capture layer patterns better.
- Better rare classes (Marl, Dolomite): more wells, or a cost-sensitive objective built from the penalty matrix.
- Calibrated confidence (conformal prediction) so low-confidence intervals can be flagged for a geologist to review.
- The models are trained on the Norwegian North Sea only; another basin needs retraining or fine-tuning on local wells.

## Data

FORCE 2020 Machine Learning Competition, lithology prediction dataset
([GitHub](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition),
[Zenodo](https://doi.org/10.5281/zenodo.4351156)), licensed CC BY 4.0. The original well data is
from the Norwegian government under the Norwegian Licence for Open Government Data (NLOD 2.0).
Lithology labels were interpreted by geologists.

Bormann P., Aursand P., Dilib F., Dischington P., Manral S. (2020). *FORCE 2020 Well well log and lithofacies dataset for machine learning competition.* Zenodo. https://doi.org/10.5281/zenodo.4351156

## More projects

[Real-time Fraud Detection API](https://github.com/KuroloffS/fraud-detection-api) · [Document Q&A Assistant (RAG)](https://github.com/KuroloffS/rag-doc-assistant) · [AI Data-Analyst Agent (LangGraph + MCP)](https://github.com/KuroloffS/data-analyst-agent) · [Fine-tuned LLM for Ticket Extraction (QLoRA)](https://github.com/KuroloffS/ticket-extraction-llm) · [Visual Defect Detection on CPU (ONNX INT8)](https://github.com/KuroloffS/defect-detection-onnx)
