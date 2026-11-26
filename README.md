# [2026 NeurIPS Evaluations & Datasets] AVENUE: Audio-Video Editing Understanding and Evaluation

Evaluation scripts for the AVENUE benchmark using Qwen3-Omni as an automated judge.

## Setup

```bash
pip install transformers qwen-omni-utils pyyaml torch
```

Update the configuration paths (`MODEL_PATH`, `BENCH_JSON`, `CONFIG_YAML`, etc.) at the top of each script before running.

## Evaluation Metrics

| Script | Metric | Categories | What it measures |
|--------|--------|------------|------------------|
| `eval_edit_accuracy.py` | Edit Accuracy | A, B, C | Whether intended edits were correctly applied while preserving unrelated elements (1-5) |
| `eval_modality_selectivity.py` | Modality Selectivity | A, B | Whether the non-edited modality remains intact after editing (0-6, yes/no checklist) |
| `eval_perceptual_quality.py` | Perceptual Quality | A, B, C | Standalone perceptual quality of the edited output, without source comparison (1-5) |
| `eval_AV_consistency.py` | AV Consistency | C | Whether audio and visual tracks in the edited video are coherent and synchronized (1-5) |

## Run

```bash
# Edit Accuracy (Categories A, B, C)
python eval_edit_accuracy.py --worker-id 0 --total-workers 4

# Modality Selectivity (Categories A, B)
python eval_modality_selectivity.py --worker-id 0 --total-workers 4

# Perceptual Quality (Categories A, B, C)
python eval_perceptual_quality.py --worker-id 0 --total-workers 4

# AV Consistency (Category C only)
python eval_AV_consistency.py --worker-id 0 --total-workers 4
```

Use `--worker-id` and `--total-workers` for multi-GPU parallelism.
Each worker writes to `results/<metric>/worker_<id>.jsonl`.
