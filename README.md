# Cross-Tokenizer Transfer: Four-Method Comparison

A reproducible research project for the direct comparison of four methods for inserting new multi-token representations into a GPT-2-family recipient model using representations from a Qwen2.5-family teacher model.

The project is based on the supplied research notebook. The original experimental sequence and method definitions are retained; the repository adds a command-line runner, dependency manifest, run instructions, and a clean place for outputs.

> **Important:** this is a compute-intensive experiment. The notebook's default scale is φ = 5 (Qwen2.5-14B → GPT-2-XL), intended for a high-memory GPU. Start with a lower scale to validate the environment.

## Methods compared

| Method | Role in the experiment | Core construction described in the notebook |
|---|---|---|
| `random` | Isotropic random baseline | Random direction in the recipient embedding space, centered at `MU` and scaled to the reference norm (`C_REF`; `C_REF_PT` in Experiment 5). |
| `combined` | Restricted method (Method A) | Uses a fraction of the scientific anchor set, centered cosine similarity and paired ranking, with the norm fixed to the reference scale. |
| `param_wip` | Unrestricted PARAM method (Method B) | Uses shared source/target vocabulary support, PARAM prototypes, Dual-Ridge and Adam-based WIP refinement, with a learned norm factor. |
| `proc_focus_wip` | Unrestricted method without PARAM (Method C-1) | Uses an analytical Procrustes/Ridge WIP bridge, multi-layer `FOCUS Sparsemax` fusion, and local norm matching. |

## Experiments

1. **Train/test anchor separation:** measures out-of-sample generalization and paired differences among the four methods.
2. **Seed stability:** compares varying-seed and fixed-split conditions, including stability of top-*K* neighbours.
3. **New contexts and functional use:** evaluates held-out contexts, definition negative log-likelihood, token identification, and the new token's probability/rank in the recipient vocabulary.
4. **MLP layer sweep:** compares the layer-wise behavior of `combined`, `param_wip`, and `proc_focus_wip`, with `random` as a reference.
5. **Cross-lingual PT→EN transfer:** evaluates the insertion of Portuguese words into GPT-2 using the restricted method, the PARAM shift, and the SALT-WIP local alignment path.

The experimental pools, prompts, calibration pairs, metrics, bootstrap procedures, and implementation details remain in the notebook and executable pipeline.

## Repository layout

```text
cross-tokenizer-transfer-four-models/
├── README.md
├── requirements.txt
├── run_experiment.py
├── notebooks/
│   └── comparison_4_models.ipynb
├── docs/
│   └── experimental_protocol.md
└── results_4modelos/
    └── .gitkeep
```

- `notebooks/comparison_4_models.ipynb` is the original notebook, including its recorded cell outputs.
- `run_experiment.py` is a command-line version of the same sequential pipeline. It preserves the notebook's computation order because later stages share models, embeddings, bridge calibrations, and result dataframes.
- `results_4modelos/` is the default output directory. CSV/JSON outputs and non-interactive Matplotlib figures are written here when the runner is used.

## Requirements

- Python 3.10 or newer (Python 3.11 is a good default).
- PyTorch 2.2 or newer.
- A compatible CUDA installation and NVIDIA GPU are strongly recommended for larger scales. The `auto` scale selector estimates the largest model tier using available GPU memory; it is a heuristic, not a guarantee of fit.
- Hugging Face model downloads require an internet connection on the first run. The models used by the default scale are `Qwen/Qwen2.5-14B` and `openai-community/gpt2-xl`.

### 1. Create an environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch for your hardware

Install the PyTorch build that matches your operating system and CUDA version, following the official selector at <https://pytorch.org/get-started/locally/>. Then install the remaining project dependencies:

```bash
python -m pip install -r requirements.txt
```

### 3. Run a small configuration first

```bash
python run_experiment.py --scale 0
```

This uses the smallest teacher/recipient pair in the configured scale ladder. It is a pipeline check, not a substitute for the full-scale experiment.

### 4. Run a selected scale

```bash
# φ = 3
python run_experiment.py --scale 3

# Automatically choose a scale based on estimated GPU memory
python run_experiment.py --scale auto

# Override selected experiment dimensions
python run_experiment.py --scale 2 --overrides '{"n_seeds": 2, "n_targets": 4}'

# Write outputs to a custom folder
python run_experiment.py --scale 3 --output-dir outputs/run_phi3
```

The default is `--scale 5`, matching the notebook's original `MODEL_SCALE = 5` setting. Use `--help` to see all runner options.

## Outputs

The runner exports the result tables produced by the notebook, including:

- `exp123_trials.csv`
- `exp4_layers_trials.csv`
- `exp3b_functional.csv`
- `exp5_pt_en_translation.csv` (when Experiment 5 is executed)
- `exp1_summary.csv`
- `exp4_summary.csv`
- `config.json`
- `figures/figure_*.png`

The precise set of columns and summary statistics is defined by the experiment code. Existing result files are not included in this repository; run the pipeline to generate them.

## Run the notebook

From the repository root:

```bash
jupyter lab
```

Open `notebooks/comparison_4_models.ipynb`. The notebook's first setup cell contains its original package-install command; for a managed environment, prefer the `requirements.txt` installation instructions above. Set `MODEL_SCALE` in the notebook's scale-configuration cell before executing the remaining cells.

## Reproducibility notes

- The teacher and recipient model weights are loaded from Hugging Face with `transformers`; they are not stored in Git.
- The experiment's target words, scientific anchors, prompt templates, and Portuguese–English calibration/test pairs are defined in the notebook/pipeline, not in external data files.
- The default bootstrap count and the scale-dependent sample sizes are defined in the code. `--overrides` can modify supported `ScaleConfig` fields, while the notebook remains the authoritative reference for the experimental design.
- Runs may differ with hardware, library versions, CUDA kernels, and model revisions. For publication-grade reproducibility, record the output `config.json`, Python/PyTorch/CUDA versions, GPU model, and the Hugging Face model revisions used for each run.
- The exported CSV/JSON results are generated artifacts. Review them before committing; avoid committing large transient files or model caches.

## Scope and caveats

This repository reorganizes the supplied notebook for sharing and command-line execution. It does not independently validate the scientific claims or guarantee that a full run fits every GPU. The default pipeline is intentionally preserved rather than refactored into independent functions, because its phases rely on shared in-memory state. A deeper module split should be treated as a separate refactor and regression-tested against the notebook outputs.
