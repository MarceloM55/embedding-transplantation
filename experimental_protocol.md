# Experimental protocol

This document is a concise guide to the experimental design described in `notebooks/comparison_4_models.ipynb`. The notebook and `run_experiment.py` contain the full implementation, data pools, prompts, metrics, and statistical calculations.

## Model direction

- **Teacher:** a Qwen2.5 model selected by scale φ.
- **Recipient/student:** a GPT-2-family model selected by scale φ.
- **Task:** add new multi-token words to the recipient vocabulary and compare the quality of the inserted representations.
- **Model weights:** frozen; the experiment optimizes new token vectors rather than fine-tuning the teacher or recipient model parameters.

## Compared methods

- **`random`:** isotropic random vector baseline, centered and norm-scaled.
- **`combined`:** restricted scientific-anchor regime, using a fraction of the anchor pool and a selected semantic layer.
- **`param_wip`:** unrestricted shared-vocabulary regime with PARAM prototypes, Dual-Ridge initialization and WIP optimization.
- **`proc_focus_wip`:** unrestricted regime without PARAM, using Procrustes/Ridge WIP, multi-layer FOCUS Sparsemax, and local norm matching.

## Evaluation sequence

| Experiment | Main question | Main elements noted in the notebook |
|---|---|---|
| 1 | Does the method generalize beyond training anchors? | Train/test split; Recall@K, nDCG, Spearman, mean rank, and neighbour probability. |
| 2 | Are results stable across random seeds? | `all_vary` and `split_fixed`; paired comparisons and top-*K* neighbour Jaccard stability. |
| 3 | Do inserted representations work in unseen contexts? | Held-out contexts, functional definition/QA probes, NLL, Acc@1, MRR, probability and rank metrics. |
| 4 | Which teacher MLP layer is most useful? | Layer sweep based on `Spearman_gold`, comparing the three non-random methods against the random reference. |
| 5 | Does the procedure transfer Portuguese words into an English GPT-2 recipient? | 20 PT→EN test pairs; restricted anchor method, PARAM shift from 40 pairs, and SALT-WIP alignment using 120 calibration pairs. |

## Data leakage controls described in the notebook

The notebook explicitly excludes target words, scientific anchor words, Portuguese–English test pairs, and Portuguese–English calibration pairs from the shared-vocabulary pool used for the unrestricted methods. The precise filtering logic and set definitions are implemented in the setup cells and should be inspected before modifying any pools.

## Scale ladder

The notebook defines six scale levels, φ = 0…5, pairing increasingly large Qwen2.5 teacher models with GPT-2 recipient models. φ = 5 selects Qwen2.5-14B → GPT-2-XL and is the original default. The `auto` setting estimates a scale from available GPU memory using a fixed headroom heuristic.

## Statistical reporting

The experiment uses a two-level bootstrap over seeds and targets to report 95% confidence intervals for paired comparisons. The bootstrap count and all aggregation details are part of the executable source; do not infer them from summary tables alone.
