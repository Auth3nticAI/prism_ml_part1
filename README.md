# PRISM — Predictive Reality & Intent-Sensitive Modeling Engine

<p align="center">
  <img src="outputs/prism_pipeline.png" alt="PRISM pipeline: scanpaths → priority map → adaptive rendering" width="900">
</p>

An AI system that predicts where users will look next and allocates rendering resources accordingly. Instead of rendering every pixel at full fidelity, PRISM concentrates detail where attention is predicted to land — reducing computation while preserving perceived visual quality.

**Application:** VR/AR adaptive rendering, real-time UI optimization, foveated rendering  
**Dataset:** [SALICON](http://salicon.net/) — 579K+ mouse-tracking fixation sequences from 10K images  
**Model:** Random Forest classifier (scikit-learn) trained on kinematic features

---

## How It Works

PRISM operates in three stages:

**Stage 1 → Capture.** Raw mouse-tracking fixation data from the SALICON dataset provides sequences of (x, y) coordinates representing where humans looked when viewing images. Each sequence is windowed into 20-step trajectories.

**Stage 2 → Classify.** Each trajectory is converted into 11 kinematic features (speed, acceleration, jerk, spatial range, straightness). A Random Forest classifier predicts whether the trajectory represents *focused attention* (high density, clustered fixations) or *skimming* (dispersed, exploratory scanning).

**Stage 3 → Render.** Attention predictions are aggregated into a spatial priority map. Regions with high predicted attention receive full-resolution rendering; low-attention regions are blurred, saving computational resources without perceptible quality loss.

---

## Pipeline

| Notebook | Stage | Description |
|----------|-------|-------------|
| `01_salicon_collection` | Data Ingestion | Load and validate 579K fixation records from SALICON JSON |
| `02_preprocessing` | Preprocessing | Extract 20-step windows, normalize coordinates, compute attention density scores, label as focused/skimming via median split |
| `03_feature_engineering` | Feature Engineering | Extract 11 kinematic features: speed, acceleration, jerk, spatial range, straightness |
| `04_train_test_split` | Split | 80/20 stratified split (8,000 train / 2,000 test) |
| `05_model_training` | Modeling | Train Logistic Regression baseline + Random Forest, evaluate, save best model |
| `06_priority_map` | Inference | Run model on trajectories, aggregate predictions into spatial heatmap |
| `07_adaptive_rendering` | Application | Blend sharp + blurred scene using priority map as alpha mask |

---

## Feature Engineering

Raw (x, y) coordinate sequences are transformed into physics-based kinematic features that capture *how* a user moves, not just *where*:

<p align="center">
  <img src="outputs/prism_features.png" alt="Feature importance ranking from Random Forest" width="650">
</p>

| Feature | What It Measures | Why It Matters |
|---------|-----------------|----------------|
| `mean_speed` | Average distance per step | Fast = scanning, slow = reading |
| `max_speed` | Peak velocity | Saccade detection |
| `std_speed` | Speed consistency | Steady = tracking, erratic = searching |
| `total_distance` | Cumulative path length | Overall movement magnitude |
| `mean_acc` | Average acceleration | Intent changes |
| `max_acc` | Peak acceleration | Sudden redirections |
| `mean_jerk` | Average jerk (Δ acceleration) | Smoothness of movement |
| `max_jerk` | Peak jerk | Movement irregularity |
| `x_range` | Horizontal spread | Spatial coverage width |
| `y_range` | Vertical spread | Spatial coverage height |
| `straightness` | Path length / endpoint distance | 1.0 = straight line, higher = squiggly |

**Leakage prevention:** During training, speed-based features (which directly correlate with the attention density label) are dropped. The model is evaluated on acceleration, jerk, spatial range, and straightness alone — forcing it to learn behavioral patterns rather than memorize the labeling heuristic.

---

## Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|:--------:|:---------:|:------:|:--:|
| Logistic Regression (baseline) | ~65% | — | — | — |
| **Random Forest (100 trees)** | **~72%** | **~0.72** | **~0.72** | **~0.72** |

**Top predictive features:** Jerk (movement smoothness) and straightness (path efficiency) were the strongest separators between focused and skimming behavior — not speed or distance, which is what most naive approaches would rely on.

---

## Perceptual Priority Map

<p align="center">
  <img src="outputs/prism_heatmap.png" alt="Perceptual priority map showing predicted attention hotspots" width="650">
</p>

The priority map aggregates per-trajectory attention predictions into a spatial density surface. Each trajectory's endpoint is weighted by the model's confidence (`predict_proba`), then smoothed with a Gaussian kernel (σ=15) to simulate the human foveal attention radius.

High-intensity regions (yellow) → predicted focus zones → rendered at full resolution  
Low-intensity regions (dark purple) → predicted peripheral zones → rendered at reduced quality

---

## Adaptive Rendering

The final application blends a high-fidelity and low-fidelity version of a scene using the priority map as an alpha mask:

```
Final = (Sharp × Mask) + (Blur × (1 - Mask))
```

This is the same principle behind foveated rendering in VR headsets — concentrate GPU resources where the eye is looking, blur everything else. PRISM provides the *prediction* layer that makes this possible without eye-tracking hardware.

---

## Project Structure

```
prism_ml_part1/
├── notebooks/
│   ├── 01_salicon_collection.ipynb     # Data loading & validation
│   ├── 02_preprocessing.ipynb          # Windowing, normalization, labeling
│   ├── 03_feature_engineering.ipynb    # Kinematic feature extraction
│   ├── 04_train_test_split.ipynb       # Stratified 80/20 split
│   ├── 05_model_training.ipynb         # LR baseline + Random Forest
│   ├── 06_priority_map.ipynb           # Spatial attention heatmap
│   └── 07_adaptive_rendering.ipynb     # Foveated rendering demo
├── outputs/
│   ├── prism_pipeline.png
│   ├── prism_features.png
│   └── prism_heatmap.png
├── models/                             # Saved model (not tracked)
│   └── prism_random_forest.pkl
├── data_raw/                           # SALICON dataset (not tracked)
└── data_processed/                     # Intermediate data (not tracked)
```

---

## Setup

```bash
git clone https://github.com/Auth3nticAI/prism_ml_part1.git
cd prism_ml_part1

pip install numpy pandas scikit-learn matplotlib seaborn scipy opencv-python tqdm jupyter

# Download SALICON fixations:
# http://salicon.net/challenge-2017/
# Place fixations_train2014.json in data_raw/salicon/annotations/

jupyter notebook notebooks/01_salicon_collection.ipynb
```

---

## Key Takeaways

1. **Kinematic features beat raw coordinates.** Physics-derived features (jerk, straightness) capture attention intent far better than position data alone.
2. **Leakage detection matters.** Removing speed features that correlated with the labeling heuristic forced the model to learn genuinely predictive behavioral signals.
3. **Classical ML is sufficient for structured features.** Random Forest on 11 engineered features outperformed logistic regression without requiring deep learning — the feature engineering did the heavy lifting.
4. **The priority map is the bridge to real-time.** Converting per-user predictions into a spatial density surface makes the output directly usable as a rendering mask.

---

## Future Work (Part 2)

- Replace Random Forest with an LSTM or Transformer for sequence-level prediction
- Integrate with a real rendering engine (Unity/Unreal) for live foveated rendering
- Add temporal dynamics — predict attention shifts *before* they happen
- Benchmark against eye-tracking ground truth to validate mouse-tracking as a proxy

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.x-8CAAE6?logo=scipy&logoColor=white)
