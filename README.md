# Uncertainty-Aware Anomaly Detection for Turbofan Engine Degradation

**Course:** Applied Machine Learning (SUB 675) — Group 14 Capstone  
**Dataset:** NASA C-MAPSS FD001 (turbofan engine run-to-failure simulation)

---

## What this is

A multi-layer anomaly detection pipeline for predicting turbofan engine failures before they happen. The system takes multivariate sensor time-series from the C-MAPSS dataset and outputs both a binary anomaly flag (healthy / near-failure) and an uncertainty estimate for each prediction.

The core idea: using a single model's output as a confidence score isn't reliable for safety-critical systems. This pipeline stacks three complementary methods — a BiLSTM for temporal trend capture, a Bayesian model for uncertainty quantification, and a Mahalanobis distance detector for distributional deviation — and fuses them into one ensemble score. A RAG diagnostic layer on top translates the raw scores into human-readable maintenance reports using Gemini.

---

## Pipeline overview

```
Raw sensor data (train_FD001.txt)
        │
        ▼
  EDA + Preprocessing
  (RobustScaler, sliding windows, RUL labels, anomaly flags)
        │
        ▼
  Step 2a — BiLSTM Baseline
  (2-layer bidirectional LSTM, weighted MSE loss, RUL regression)
        │
        ▼
  Step 2b — BiLSTM + Mahalanobis Ensemble
  (PCA on healthy windows, Mahalanobis distance, ensemble score fusion)
        │
        ▼
  Step 3 — Bayesian Uncertainty (NumPyro + JAX)
  (SVI with diagonal normal guide, per-window uncertainty intervals)
        │
        ▼
  Step 4 — SHAP Explainability
  (sensor-level attribution, top-K features, anomalous window analysis)
        │
        ▼
  Step 5 — RAG Diagnostic Layer
  (LangChain + FAISS + Gemini, trend-aware retrieval, maintenance report)
        │
        ▼
  Step 6 — Held-out Test Evaluation
  (test_FD001.txt + RUL_FD001.txt, no re-fitting, honest generalisation)
```

---

## Files

```
G14_CMAPSS_Final.ipynb    ← main notebook, run top to bottom
README.md                 ← this file
```

You also need these data files from the NASA C-MAPSS dataset (not included here):
```
train_FD001.txt           ← training trajectories
test_FD001.txt            ← test trajectories (truncated mid-life)
RUL_FD001.txt             ← true remaining life for each test engine
```

Download them from the [NASA Prognostics Data Repository](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6).

---

## Setup

This runs in **Google Colab**. You'll need a Gemini API key for the RAG layer (Step 5).

**Step 1** — Have the three data files ready to upload when the notebook prompts for them.

**Step 2** — Open the notebook in Colab. The first cell installs the non-default packages automatically:
```
numpyro  shap  faiss-cpu  sentence-transformers  google-generativeai  langchain
```

**Step 3** — Run all cells top to bottom. File upload prompts appear at Step 1 (training data) and Step 6 (test data).

**Step 4** — When you reach Step 5, paste your Gemini API key:
```python
GEMINI_API_KEY = "your-key-here"
```
Get one free at [aistudio.google.com](https://aistudio.google.com).

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | BiLSTM model training and inference |
| `jax` / `numpyro` | Bayesian SVI for uncertainty quantification |
| `scikit-learn` | PCA, RobustScaler, evaluation metrics |
| `shap` | Feature attribution on the LSTM |
| `faiss-cpu` | Vector similarity search for RAG retrieval |
| `sentence-transformers` | Text embeddings for the RAG knowledge base |
| `langchain` | RAG pipeline orchestration |
| `google-generativeai` | Gemini for diagnostic report generation |
| `matplotlib` / `seaborn` | Visualisations |
| `pandas` / `numpy` | Data handling |

---

## Key design decisions

**Anomaly label** — A window is labelled anomalous if its true RUL ≤ 30 cycles. This is the standard PHM threshold and corresponds to when maintenance becomes urgent.

**RUL cap at 125** — Early in an engine's life the exact RUL doesn't matter operationally. Capping at 125 cycles focuses the model on the degradation phase where predictions are actionable.

**Stratified train/val split** — The 80/20 split is stratified by engine lifetime quartile so the validation set isn't skewed toward short-lived or long-lived engines.

**Ensemble score** — BiLSTM score (1 − predicted_RUL / MAX_RUL) and Mahalanobis distance are combined with a weighted sum tuned on validation F1. The threshold is locked after validation and never touched again before test evaluation.

**Bayesian uncertainty** — NumPyro SVI fits a diagonal multivariate normal to PCA-projected healthy windows. Multiple posterior samples at inference give a distribution over anomaly scores rather than a point estimate, which is what drives the calibration and PICP metrics.

**RAG retrieval strategy** — Uses MMR (Maximal Marginal Relevance) instead of plain top-K similarity. This retrieves diagnostically diverse documents rather than several near-identical ones. Queries encode the direction of sensor drift (rising / falling / stable) over the last 10 cycles, not just which sensors are deviated.

---

## Results

Full numbers are printed by the notebook at the end of Step 3 (validation) and Step 6 (test). The validation → test comparison is printed as a side-by-side table to show the generalisation gap honestly.

---

## Limitations

- Trained and tested on FD001 only (single operating condition, single fault mode). Generalisation to FD002–FD004 is not evaluated.
- The Bayesian model adds latency per window due to posterior sampling. Not suitable for hard real-time constraints without further approximation.
- The RAG knowledge base is manually authored (25 documents). A production system would need a larger expert-verified corpus.
