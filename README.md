# 🧠 Brain Activity Predictor

### Narrative-to-fMRI encoding pipeline with transcript embeddings, Schaefer parcels, HRF alignment, ridge baselines, and streaming neural predictors

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-supported-red.svg)](https://pytorch.org/)
[![Nilearn](https://img.shields.io/badge/Nilearn-fMRI%20analysis-green.svg)](https://nilearn.github.io/)
[![DataLad](https://img.shields.io/badge/DataLad-dataset%20management-purple.svg)](https://www.datalad.org/)
[![Optuna](https://img.shields.io/badge/Optuna-hyperparameter%20search-orange.svg)](https://optuna.org/)

<p align="center">
  <img src="assets/NN.png" alt="Temporal conditioning architecture sketch" width="720" />
</p>

> 🔬 A cleaned, scriptable research pipeline for predicting Schaefer-parcellated brain activity from narrative transcript embeddings and autoregressive fMRI context.

## 📌 Overview

**Brain Activity Predictor** is a neuroencoding workflow built around the
Narratives fMRI dataset. The public Narratives release is described in
[Scientific Data](https://www.nature.com/articles/s41597-021-01033-3) [1] and
hosted as [OpenNeuro ds002345](https://openneuro.org/datasets/ds002345/versions/1.1.4) [2].
It takes story transcripts, extracts contextual word-level GPT-2 embeddings [5],
aligns them to fMRI repetition-time bins, estimates run-specific hemodynamic lag
profiles, and trains/evaluates models that predict 400 Schaefer cortical parcel
activations [3][4].

This repository started as a single exploratory notebook:

```text
notebooks/legacy/FinalNeuroAFNISmoothData.ipynb
```

It has now been refactored into a cleaner project structure:

- reusable package code under `src/brain_activity_predictor`
- small scripts under `scripts`
- saved figures under `outputs/figures`
- generated data under `outputs/data`
- trained/search artifacts under `outputs/models`

The project deliberately avoids interactive plotting in the maintained code.
When the pipeline creates a photo, plot, heatmap, contact sheet, Optuna chart,
or training curve, it saves it to disk.

## 🔬 What This Project Does

The pipeline is designed to answer a focused modeling question:

> Given the recent semantic content of a heard story and recent brain state,
> how well can we predict the next 400-parcel fMRI activity vector?

The current implementation supports:

- DataLad-based Narratives dataset retrieval
- Schaefer 2018 400-ROI cortical parcellation, following the
  [Schaefer et al. 2018 atlas paper](https://academic.oup.com/cercor/article/28/9/3095/3978804) [3]
  and [Nilearn atlas documentation](https://nilearn.github.io/dev/modules/description/schaefer_2018.html) [4]
- transcript JSON to CSV conversion
- word-level contextual GPT-2 embedding extraction, following the GPT-2
  architecture introduced in
  [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) [5]
- empirical FIR HRF lag estimation per run
- TR-level feature/target dataset construction
- dataset integrity checks and saved similarity heatmaps
- leave-one-story-out RidgeCV baseline
- leave-one-story-out kernel ridge baseline
- Temporal U-Net style neural predictor
- bottleneck MLP/brain-history neural model
- Optuna search over streaming Temporal U-Net training settings

## ⚠️ Honest Status

This is a cleaned research pipeline, not a packaged clinical or production
system. The legacy notebook produced encouraging modeling metrics, and those
numbers are preserved below. The refactor makes the work reproducible and much
easier to run, but the full dataset/training pipeline was not rerun in this
environment after the cleanup because the large dataset artifacts and some
runtime dependencies were not available locally.

The results should be read as **promising notebook-era experimental results**,
not final claims about general neuroscience performance.

## 📊 Results Snapshot From The Legacy Notebook

The following metrics were extracted from
`notebooks/legacy/FinalNeuroAFNISmoothData.ipynb`. They are real outputs from
the notebook, reported here with careful wording.

### ✅ Data Integrity

| Metric | Reported Value | Interpretation |
|--------|----------------|----------------|
| TR-level samples | `10,726` rows | A useful working dataset size for fast experiments |
| Combined feature dimension | `5,440` | 5 GPT-2 text lags plus 4 brain-history lags |
| Brain target dimension | `400` | One value per Schaefer parcel |
| Brain NaNs | `0` | Clean target matrix in the notebook run |
| Text NaNs | `0` | Clean feature matrix in the notebook run |
| Mean brain variance | `0.9371` | Targets retained meaningful run-level variation |
| Mean text variance | `6.4785` | Text features were not collapsed or degenerate |

The `5,440` dimensional feature vector in the notebook combined:

```text
5 text lags x 768 GPT-2 hidden dimensions = 3,840 semantic features
4 brain-history lags x 400 parcels        = 1,600 autoregressive features
Total                                      = 5,440 features
```

That is a strong practical signal for the data-preparation phase: the resulting
dataset had no missing values, matched the expected 400-ROI target space, and
preserved enough variance to support downstream modeling.

### 🧩 Schaefer Parcellation Check

The notebook loaded the Schaefer 2018 atlas with 400 parcels plus background:

```text
Total ROI/parcellation labels loaded: 401
Sample parcellated fMRI matrix shape: (300, 400)
```

The `401` label count is expected from Nilearn when the background label is
included. The pipeline removes the background label where needed so the atlas
metadata aligns with the 400 model targets.

### 🗺️ Network Coverage

The notebook confirmed that the ROI network metadata matched the 400-column
brain target matrix:

| Schaefer/Yeo Network | ROI Count |
|----------------------|-----------|
| `Cont` | `52` |
| `Default` | `91` |
| `DorsAttn` | `46` |
| `Limbic` | `26` |
| `SalVentAttn` | `47` |
| `SomMot` | `77` |
| `Vis` | `61` |
| **Total** | **400** |

This gives the project a useful interpretability layer: ROI-wise correlations
can be grouped into recognized large-scale cortical networks.

### 📈 Baseline Held-Out Story Evaluation

The notebook ran a direct held-out-story encoding sanity check using a ridge
model with `alpha=1000.0`, holding out the story `pieman`.

| Metric | Reported Value |
|--------|----------------|
| Held-out story | `pieman` |
| Grand mean correlation | `r = 0.32713` |
| Max ROI correlation | `r = 0.53346` |
| ROIs with positive correlation | `400 / 400` |

This is a very encouraging sanity-check result: every ROI had positive
correlation in that held-out split, with a mean correlation high enough to
justify the more structured LOSO experiments. It is still one partition, so the
LOSO results below are the stronger reference.

### 🧪 Leave-One-Story-Out RidgeCV

The notebook evaluated a multi-output RidgeCV pipeline across three unique
tasks/stories: `lucy`, `pieman`, and `tunnel`.

| Held-Out Story | Selected Alpha | Fold Mean r |
|----------------|----------------|-------------|
| `lucy` | `10000.0` | `0.4394` |
| `pieman` | `10000.0` | `0.4084` |
| `tunnel` | `10000.0` | `0.4309` |

Final notebook summary:

| Metric | Reported Value |
|--------|----------------|
| Grand mean correlation | `r = 0.42625` |
| Max ROI correlation | `r = 0.66314` |
| ROIs above notebook threshold `r > 0.05` | `400 / 400` |

The original notebook labeled the `r > 0.05` count as "significantly modeled
ROIs." This README keeps the number but states the threshold explicitly: it is a
useful modeling threshold from the notebook, not a replacement for a corrected
statistical significance test.

### 🧪 Leave-One-Story-Out Kernel Ridge

The notebook also evaluated a nonlinear RBF kernel ridge model with inner-story
hyperparameter tuning.

| Held-Out Story | Best Alpha | Best Gamma | Fold Mean r |
|----------------|------------|------------|-------------|
| `lucy` | `1.00` | `0.0001` | `0.4431` |
| `pieman` | `1.00` | `0.0001` | `0.4100` |
| `tunnel` | `1.00` | `0.0001` | `0.4306` |

Final notebook summary:

| Metric | Reported Value |
|--------|----------------|
| Grand mean correlation | `r = 0.42788` |
| Max ROI correlation | `r = 0.65641` |
| ROIs above notebook threshold `r > 0.05` | `400 / 400` |

The kernel model edged the linear RidgeCV result on grand mean correlation
(`0.42788` vs `0.42625`), but the improvement is small. The honest read is that
the feature construction is already carrying substantial predictive signal, and
the nonlinear model did not radically change the outcome in this notebook run.

### 🔎 Temporal U-Net Shape Verification

The notebook verified the neural predictor output shape:

```text
Input brain history: (100, 4, 400)
Input text lags:     (100, 5, 768)
Output shape:        torch.Size([100, 400])
```

That confirms the Temporal U-Net maps each sample to the expected 400-parcel
brain target vector.

### 🎯 Optuna Streaming Neural Search

The notebook ran a 50-trial Optuna search over the streaming Temporal U-Net
training schedule.

Best reported trial:

| Field | Value |
|-------|-------|
| Trial | `45` |
| Best validation correlation score | `0.5533366799354553` |
| Epochs | `5` |
| Warmup batches | `30` |
| Batches per streaming step | `5` |
| Max learning rate | `9.748823069338257e-05` |

The search steadily moved from low initial scores into the `0.54-0.55` band,
with the best notebook score reaching roughly `0.5533`. This is a strong
experimental signal for the streaming neural setup, though it should be
revalidated after dependency pinning and end-to-end reruns.

### 🌐 External Reference Point: Encling Tutorial

The main notebook in the
[`snastase/encling-tutorial`](https://github.com/snastase/encling-tutorial) [6]
repository is a useful reference point because it uses a standard naturalistic
language encoding setup with word2vec/GPT-2 embeddings, delayed predictors, and
ridge or banded ridge regression. The raw notebook describes the framework as
mapping linguistic embeddings onto human brain activity and estimating encoding
models with banded ridge regression for left-out prediction.

In that tutorial notebook, the fMRI ridge example reports:

| Tutorial Section | Mean Encoding r | Maximum Parcel r |
|------------------|-----------------|------------------|
| GPT-2 ridge regression | `0.098` | `0.412` |
| Joint word2vec + GPT-2 banded ridge | `0.098` | `0.408` |

So when we say that tutorial reaches "about `0.4 r`," the precise statement is:
its best parcels reach about `0.4` correlation, while the mean parcel-wise
encoding score is closer to `0.10`. Against that reference, this project's
legacy notebook numbers are competitive: the LOSO classical baselines reported
grand mean correlations around `0.426-0.428`, and the best Optuna neural run
reported `0.5533`. These are not a perfectly apples-to-apples benchmark because
the datasets, splits, feature construction, and model inputs differ, but the
comparison is useful context: this project is operating in a range that is
meaningful relative to a well-known encoding tutorial, not merely producing
tiny correlations on an easy internal check.

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Data
        DL["DataLad Narratives dataset"]
        NII["AFNI clean BOLD NIfTI"]
        EVT["BIDS events.tsv/json"]
        TXT["Transcript JSON/CSV"]
    end

    subgraph Features
        ATLAS["Schaefer 2018 atlas"]
        PARCEL["NiftiLabelsMasker"]
        GPT2["GPT-2 contextual embeddings"]
        HRF["FIR HRF lag estimation"]
    end

    subgraph Dataset
        ALIGN["TR alignment"]
        LAGS["Lagged text + brain history"]
        FRAME["final_word_dataset.pkl"]
    end

    subgraph Models
        RIDGE["LOSO RidgeCV"]
        KRIDGE["LOSO Kernel Ridge"]
        UNET["Temporal U-Net"]
        OPTUNA["Optuna search"]
    end

    subgraph Outputs
        FIGS["Saved figures"]
        METRICS["Metrics + correlations"]
        STATES["Model/search artifacts"]
    end

    DL --> NII
    DL --> EVT
    TXT --> GPT2
    NII --> PARCEL
    ATLAS --> PARCEL
    EVT --> HRF
    PARCEL --> HRF
    GPT2 --> ALIGN
    HRF --> ALIGN
    ALIGN --> LAGS
    LAGS --> FRAME
    FRAME --> RIDGE
    FRAME --> KRIDGE
    FRAME --> UNET
    UNET --> OPTUNA
    RIDGE --> METRICS
    KRIDGE --> METRICS
    OPTUNA --> STATES
    HRF --> FIGS
    FRAME --> FIGS
```

## 🔄 Data Flow

```mermaid
flowchart TD
    A["Download or mount Narratives data"] --> B["Match clean BOLD runs to event files"]
    B --> C["Fetch Schaefer 400 ROI atlas"]
    C --> D["Parcellate fMRI into TR x 400 matrices"]
    A --> E["Convert transcript JSON to CSV"]
    E --> F["Extract GPT-2 word embeddings"]
    B --> G["Estimate run-level FIR HRF delays"]
    D --> H["Standardize brain time-series per run"]
    F --> I["Bin word embeddings into TR bins"]
    G --> I
    H --> J["Build lagged text and brain-history features"]
    I --> J
    J --> K["Save final_word_dataset.pkl"]
    K --> L["Sanity checks and heatmaps"]
    K --> M["LOSO RidgeCV / Kernel Ridge"]
    K --> N["Temporal U-Net / Optuna"]
```

## 🤖 Modeling Strategy

### 🧱 Feature Construction

Each TR-level sample contains:

- current target: one 400-dimensional Schaefer parcel activation vector
- text context: multiple recent GPT-2 embedding vectors
- brain context: recent parcel activation vectors, excluding the current target
- metadata: subject, task/story, run, TR index

The code keeps target leakage in mind: brain-history lags use previous TRs and
do not include the current target vector.

### 📏 Linear Baseline

The RidgeCV baseline is intentionally strong and simple:

- multi-output regression over all 400 parcels
- leave-one-story-out validation
- strict feature/target scaling inside each fold
- vectorized ROI-wise Pearson correlation

This is the best first-line check because it tells us whether the aligned
features carry broad predictive signal before adding neural-network complexity.

### 🌀 Kernel Baseline

The RBF kernel ridge baseline tests whether a nonlinear feature interaction adds
much over RidgeCV. In the notebook run it produced a slightly higher grand mean
correlation, but the difference was small.

### 🧠 Neural Predictor

The Temporal U-Net combines:

- temporal convolution over recent brain states
- an embedding MLP for text conditioning
- skip connections over the parcel axis
- a 400-dimensional output head

The Optuna search tunes streaming-training settings such as warmup size,
streaming chunk size, epochs, and learning rate.

### 🧬 Temporal U-Net Shape

The neural model is U-Net-shaped over the 400-parcel axis. The recent brain
states are treated as temporal channels, compressed through an encoder, fused
with text-derived conditioning vectors, and then decoded back to one prediction
per parcel.

```mermaid
flowchart TD
    Brain["Brain history<br/>B x 4 x 400"] --> EncTop["Encoder top<br/>Conv1dBlock<br/>4 -> 64 channels<br/>length 400"]
    EncTop --> Pool1["MaxPool1d<br/>length 400 -> 200"]
    Pool1 --> EncMid["Encoder mid<br/>Conv1dBlock<br/>64 -> 128 channels<br/>length 200"]
    EncMid --> Pool2["MaxPool1d<br/>length 200 -> 100"]
    Pool2 --> Bottleneck["Bottleneck<br/>Conv1dBlock<br/>128 -> 256 channels<br/>length 100"]

    Text["Text lags<br/>B x 5 x 768"] --> Flat["Flatten<br/>B x 3840"]
    Flat --> TextMLP["EmbeddingMLP<br/>text conditioning"]
    TextMLP --> CZ["c_z<br/>256 channels"]
    TextMLP --> CD1["c_dec1<br/>256 channels"]
    TextMLP --> CD2["c_dec2<br/>128 channels"]
    TextMLP --> CTOP["c_top<br/>64 channels"]

    CZ --> AddZ["Add text condition"]
    Bottleneck --> AddZ
    CD1 --> AddDec1["Add decoder condition"]
    AddZ --> AddDec1
    AddDec1 --> Up1["ConvTranspose1d<br/>256 -> 128<br/>length 100 -> 200"]
    EncMid --> Skip1["Skip connection"]
    Up1 --> Cat1["Concat with mid skip"]
    Skip1 --> Cat1
    Cat1 --> DecMid["Decoder mid<br/>Conv1dBlock<br/>256 -> 128"]
    CD2 --> AddDec2["Add text condition"]
    DecMid --> AddDec2

    AddDec2 --> Up2["ConvTranspose1d<br/>128 -> 64<br/>length 200 -> 400"]
    EncTop --> Skip2["Skip connection"]
    Up2 --> Cat2["Concat with top skip"]
    Skip2 --> Cat2
    Cat2 --> DecTop["Decoder top<br/>Conv1dBlock<br/>128 -> 64"]
    CTOP --> AddTop["Add text condition"]
    DecTop --> AddTop
    AddTop --> Head["Final Conv1d<br/>64 -> 1"]
    Head --> Out["Predicted brain activity<br/>B x 400"]
```

### 🚀 Why The Neural Network Is Promising

The neural model is not automatically better just because it is deeper. It is
promising here because it matches the structure of the problem more closely
than a flat linear regressor:

- It can combine **semantic text context** and **autoregressive brain state** in
  one model instead of treating them as a single static design matrix.
- The encoder/decoder path lets the model learn interactions across nearby
  parcel positions in the chosen parcel ordering while skip connections preserve
  high-resolution parcel information.
- Text conditioning is injected at multiple depths, so language context can
  affect both coarse latent dynamics and parcel-level reconstruction.
- The bottleneck forces a compressed representation before decoding, which can
  regularize the model and reduce pure memorization pressure.
- The notebook's Optuna search reported a best neural validation score of
  `0.5533`, higher than the notebook's LOSO RidgeCV (`0.42625`) and kernel
  ridge (`0.42788`) summaries.

The careful caveat: the neural number came from the streaming Optuna setup,
while the ridge numbers came from LOSO classical evaluations. That makes the
neural result a strong signal worth pursuing, not a final proof that the neural
model dominates under every validation protocol. The next clean experiment
should evaluate the neural model under the same story-level and subject-level
splits as the ridge baselines.

## 📦 Project Structure

```text
BrainActivityPredictor/
|-- README.md
|-- readme.example
|-- requirements.txt
|-- pyproject.toml
|-- scripts/
|   |-- build_dataset.py
|   |-- download_narratives.py
|   |-- evaluate_ridge.py
|   |-- extract_embeddings.py
|   |-- optimize_streaming_unet.py
|   |-- sanity_check_dataset.py
|   |-- schaefer_sanity_check.py
|   |-- train_streaming_unet.py
|   `-- transcripts_to_csv.py
|-- src/
|   `-- brain_activity_predictor/
|       |-- __init__.py
|       |-- config.py
|       |-- download.py
|       |-- evaluation.py
|       |-- features.py
|       |-- io_utils.py
|       |-- lag.py
|       |-- models.py
|       |-- optimization.py
|       |-- paths.py
|       |-- preprocessing.py
|       |-- training.py
|       |-- transcripts.py
|       `-- visualization.py
|-- notebooks/
|   `-- legacy/
|       |-- FinalNeuroAFNISmoothData.ipynb
|       `-- README.md
`-- outputs/
    |-- data/
    |-- figures/
    `-- models/
```

## 🧭 Module Guide

| Module | Purpose |
|--------|---------|
| `config.py` | Shared path configuration helpers |
| `download.py` | DataLad clone/install/get helpers |
| `transcripts.py` | Transcript JSON conversion and GPT-2 embedding extraction |
| `paths.py` | BIDS-style matching between clean BOLD files, events, metadata, and transcript names |
| `features.py` | Schaefer parcellation sanity check |
| `lag.py` | FIR-based HRF delay estimation and HRF plot saving |
| `preprocessing.py` | Story bounds, TR alignment, lagged dataset creation |
| `evaluation.py` | Dataset sanity checks, network labels, RidgeCV, kernel ridge |
| `models.py` | Temporal U-Net and bottleneck fMRI encoder |
| `training.py` | Dataset class, streaming training loop, metrics |
| `optimization.py` | Optuna search and artifact saving |
| `visualization.py` | Centralized save-only plotting utilities |
| `io_utils.py` | Pickle and directory helpers |

## ⚙️ Setup

Install system dependency for DataLad large-file handling:

```bash
sudo apt-get update
sudo apt-get install -y git-annex
```

Create and activate an environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install Python dependencies:

```bash
pip install -e .
pip install -r requirements.txt
```

For GPU training, install a PyTorch build that matches your CUDA runtime if the
default package resolver does not choose the right one.

## 🚀 Quick Start

### 1. 📥 Download Narratives AFNI Data

```bash
python scripts/download_narratives.py \
  --output-dir narratives \
  --max-subjects 25
```

This clones the Narratives dataset and installs/fetches the
`derivatives/afni-nosmooth` subdataset for the first 25 subjects.

### 2. 📝 Convert Transcripts

```bash
python scripts/transcripts_to_csv.py \
  --transcripts-dir /path/to/transcript_jsons \
  --output-dir outputs/data/transcript_csvs
```

This produces clean word-level CSV files and inserts `<eos>` rows for
sentence/segment boundaries.

### 3. 🧠 Extract GPT-2 Embeddings

```bash
python scripts/extract_embeddings.py \
  --transcripts-dir outputs/data/transcript_csvs \
  --output outputs/data/narrative_features.pkl \
  --model-name gpt2 \
  --target-layer 8
```

The embedding extractor uses a sliding-window pass to keep long transcripts
workable while producing one contextual vector per transcript word.

### 4. 🧩 Save A Schaefer Sanity Figure

```bash
python scripts/schaefer_sanity_check.py \
  --derivatives-dir narratives/derivatives/afni-nosmooth \
  --output outputs/figures/schaefer_sanity_check.png
```

This checks that a sample NIfTI file can be parcellated into a TR-by-ROI matrix
and saves the atlas/time-series diagnostic plot.

### 5. 🏗️ Build The TR-Level Dataset

```bash
python scripts/build_dataset.py \
  --derivatives-dir narratives/derivatives/afni-nosmooth \
  --raw-dataset-base narratives \
  --audio-features outputs/data/narrative_features.pkl \
  --output-dataset outputs/data/final_word_dataset.pkl \
  --output-quads outputs/data/quads.pkl \
  --output-lags outputs/data/lags.pkl \
  --hrf-plots-dir outputs/figures/hrf_plots \
  --hrf-contact-sheet outputs/figures/hrf_contact_sheet.png
```

This step:

- matches runs to events and transcript names
- estimates empirical HRF lag curves
- saves per-run HRF figures
- builds the final TR-level modeling dataframe
- saves a contact sheet of HRF figures

### 6. ✅ Run Dataset Sanity Checks

```bash
python scripts/sanity_check_dataset.py \
  --dataset outputs/data/final_word_dataset.pkl \
  --figure outputs/figures/dataset_similarity_matrices.png \
  --summary-output outputs/data/sanity_summary.pkl
```

This reports feature/target dimensions, NaN counts, variance checks, and a
simple held-out-story ridge sanity score. The text/brain similarity matrices are
saved as a PNG.

### 7. 📊 Run Ridge Baselines

Linear RidgeCV:

```bash
python scripts/evaluate_ridge.py \
  --dataset outputs/data/final_word_dataset.pkl \
  --output outputs/data/roi_correlations_ridge.npy
```

Kernel ridge:

```bash
python scripts/evaluate_ridge.py \
  --dataset outputs/data/final_word_dataset.pkl \
  --kernel \
  --output outputs/data/roi_correlations_kernel_ridge.npy
```

### 8. 🤖 Train The Streaming Temporal U-Net

```bash
python scripts/train_streaming_unet.py \
  --dataset outputs/data/final_word_dataset.pkl \
  --epochs 20 \
  --batch-size 64 \
  --batches-warmup 58 \
  --batches-per-step 20 \
  --max-lr 1e-5 \
  --history-figure outputs/figures/training_history.png \
  --history-output outputs/models/train_history.pkl \
  --model-output outputs/models/temporal_unet_state.pt
```

### 9. 🎯 Run Optuna Search

```bash
python scripts/optimize_streaming_unet.py \
  --dataset outputs/data/final_word_dataset.pkl \
  --n-trials 50 \
  --models-dir outputs/models \
  --figures-dir outputs/figures
```

This saves:

- `outputs/models/study.pkl`
- `outputs/models/best_history.pkl`
- `outputs/models/best_model_state.pkl`
- `outputs/figures/optuna_optimization_history.png`
- `outputs/figures/best_trial_history.png`

## 🖼️ Figure Policy

The maintained package uses a save-only plotting policy:

```text
No plt.show()
No display(...)
No interactive notebook-only figure assumptions
```

All figures are routed through `brain_activity_predictor.visualization` and
written under `outputs/figures` by default.

Expected generated figures include:

- `schaefer_sanity_check.png`
- `dataset_similarity_matrices.png`
- `training_history.png`
- `optuna_optimization_history.png`
- `best_trial_history.png`
- `hrf_plots/hrf_<subject>_<task>_<run>.png`
- `hrf_contact_sheet.png`

The legacy notebook was also rewritten so its previous interactive plot calls
save files under `outputs/figures` if the notebook is rerun.

## 🔁 Reproducibility Notes

The original notebook was developed in a Colab-like environment and includes
some expected notebook-era artifacts:

- Google Drive paths such as `/content/drive/MyDrive/NeuroProject/...`
- notebook package-install cells
- environment-specific DataLad setup attempts
- large downloaded data files outside this repository

The refactor moves those assumptions into scripts and explicit CLI arguments.
For best reproducibility, keep generated artifacts under `outputs/` and avoid
hard-coding personal Drive paths in new code.

## 🧠 Interpretation Guide

The reported numbers are attractive because they show broad, consistent
predictive structure across all 400 parcels in the notebook dataset. The
strongest classical baseline reached:

```text
LOSO RidgeCV grand mean r:        0.42625
LOSO Kernel Ridge grand mean r:   0.42788
Best Optuna neural score:         0.55334
Encling tutorial max parcel r:    about 0.4
```

The right interpretation is:

- the alignment and feature construction are working well enough to produce
  meaningful predictive signal
- text embeddings plus autoregressive brain history are a strong modeling
  combination for these processed runs
- the neural streaming setup is promising and worth rerunning cleanly
- the neural result is especially interesting because it rises above both the
  notebook's classical baselines and the `~0.4` maximum-parcel reference point
  from the Encling tutorial, while still needing matched-protocol validation
- further work should add stricter statistical testing, locked dependency
  versions, subject-level split analysis, and more robust artifact tracking

The wrong interpretation would be:

- claiming clinical utility
- claiming a fully general brain decoder
- treating the notebook `r > 0.05` ROI count as corrected statistical
  significance
- assuming the refactored code has reproduced every notebook score without a
  fresh end-to-end run

## Development Workflow

Basic syntax check:

```bash
python -m compileall src scripts
```

Package import check:

```bash
PYTHONPATH=src python -c "import brain_activity_predictor; print('ok')"
```

Find accidental interactive plotting:

```bash
rg "plt\\.show|display\\(|\\.show\\(" src scripts notebooks
```

The README currently expects no maintained-code matches for interactive display
calls.

## Troubleshooting

### `datalad: command not found`

Install DataLad and `git-annex`:

```bash
sudo apt-get install -y git-annex
pip install datalad
```

### PyTorch or CUDA is missing

Install the PyTorch build appropriate for your CUDA driver. The scripts can fall
back to CPU in some places, but the embedding extraction and neural training are
much more practical on a GPU.

### Nilearn downloads the atlas again

Nilearn caches datasets under its configured data directory. Repeated atlas
fetching is usually harmless, but you can set a stable Nilearn cache location if
needed.

### Shapes do not match

Expected core shapes:

```text
Text lags:      (n_samples, 5, 768)
Brain history:  (n_samples, 4, 400)
Target y:       (n_samples, 400)
```

If these differ, inspect the lag list, transcript embedding dimension, and
whether the Schaefer background label was removed before network labeling.

### Notebook paths do not work outside Colab

Use the script arguments instead of editing code:

```bash
--audio-features outputs/data/narrative_features.pkl
--raw-dataset-base narratives
--derivatives-dir narratives/derivatives/afni-nosmooth
```

## Roadmap

High-value next steps:

- add locked dependency versions after a clean full rerun
- add tests for transcript conversion and TR alignment
- save metrics as JSON/CSV alongside figures
- add subject-level and story-level split reports
- add permutation/null-model baselines for ROI correlations
- add corrected statistical testing for ROI/network summaries
- store Optuna studies in SQLite for resumable searches
- add model cards for trained neural checkpoints
- add a small synthetic fixture dataset for CI

## License

No explicit license file is currently included. Add one before publishing or
redistributing the project.

## 📚 Citation And Data Credit

This project uses the Narratives dataset through DataLad and relies on the
Schaefer 2018 cortical parcellation. If you build on this code or report its
results, cite the upstream dataset, atlas, GPT-2 paper, and tutorial reference:

- [1] Nastase et al., *The “Narratives” fMRI dataset for evaluating models of naturalistic language comprehension*, Scientific Data (2021)
- [2] OpenNeuro ds002345, Narratives release
- [3] Schaefer et al., *Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI*, Cerebral Cortex (2018)
- [4] Nilearn Schaefer 2018 atlas documentation
- [5] Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2)
- [6] `snastase/encling-tutorial`

## 🎯 Bottom Line

This refactor turns a productive exploratory notebook into a maintainable
research codebase. The legacy metrics are genuinely encouraging: clean
10,726-row TR-level data, consistent 400-parcel coverage, LOSO correlations in
the low-to-mid `0.4` range for classical baselines, and a best notebook neural
search score around `0.5533`. The next step is a clean end-to-end rerun with
frozen dependencies and saved metric artifacts so these results can move from
promising notebook evidence to reproducible experiment records.

## 🔗 Source Links

- [1] https://www.nature.com/articles/s41597-021-01033-3
- [2] https://openneuro.org/datasets/ds002345/versions/1.1.4
- [3] https://academic.oup.com/cercor/article/28/9/3095/3978804
- [4] https://nilearn.github.io/dev/modules/description/schaefer_2018.html
- [5] https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- [6] https://github.com/snastase/encling-tutorial
