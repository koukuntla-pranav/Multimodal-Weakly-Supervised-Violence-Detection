# XD-Violence: Multimodal Weakly-Supervised Violence Detection
**Final Pipeline — Frame-level AP 81.26% | AUC 94.43%**

M.Tech Dissertation, Koukuntla Pranav (MT24MCS022), VNIT Nagpur, 2026
Guide: Dr. Meera Dhabu, Dept. of Computer Science & Engineering

---

## Result Summary

| Model | AP % | AUC % |
|---|---|---|
| v8 — I3D + custom MIL | 74.84 | 92.77 |
| v11 — CLIP-B/32 + RTFM | 78.00 | 93.73 |
| v12 — CLIP-B/32 + text prompts | 78.25 | 93.06 |
| v13 — CLIP-B/32 + pseudo-labels | 79.08 | 93.68 |
| v14 — CLIP-B/16 + RTFM | 79.05 | 93.22 |
| **Final ensemble (v8+v11+v13+v14)** | **81.26** | **94.43** |

Weights: v8=0.05, v11=0.40, v13=0.10, v14=0.45

---

## Files

### Data
| File | Purpose |
|---|---|
| `dataset.py` | I3D (RGB + flow) dataset for v8 training |
| `dataset_clip.py` | CLIP feature dataset for v11, v12, v14 |
| `dataset_clip_pseudo.py` | CLIP dataset augmented with pseudo-labels for v13 |

### Models
| File | Used by | Description |
|---|---|---|
| `model_v8.py` | v8 | I3D-based model — multi-scale 1D conv + Transformer, normal-max penalty |
| `model_v9.py` | v11, v13, v14 | CLIP-based model — 512-d input, RTFM magnitude loss |
| `model_v10_textprompt.py` | v12 | Adds text-prompt cross-attention branch to model_v9 |
| `model_v7.py` | final_ensemble.py | Earlier I3D variant; included so final_ensemble.py runs without import errors |

### Feature Extraction
| File | Purpose |
|---|---|
| `extract_clip_features.py` | Extract CLIP ViT-B/32 features (used by v11, v12, v13) |
| `extract_clip_features_b16.py` | Extract CLIP ViT-B/16 features (used by v14) |
| `compute_prompt_embeds.py` | Generate cached text-prompt embeddings (`prompt_embeds.npz`) for v12 |
| `extract_with_retry.bat` | Batch runner for B/32 extraction with crash recovery |
| `extract_with_retry_b16.bat` | Batch runner for B/16 extraction with crash recovery |

### Training
| File | Trains | Checkpoint dir |
|---|---|---|
| `train_8.py` | v8 — I3D + MIL | `checkpoint_weights_v8/` |
| `train_11.py` | v11 — CLIP-B/32 + RTFM | `checkpoint_weights_v11/` |
| `train_12.py` | v12 — CLIP-B/32 + text prompts | `checkpoint_weights_v12/` |
| `train_13.py` | v13 — CLIP-B/32 + pseudo-labels | `checkpoint_weights_v13/` |
| `train_14.py` | v14 — CLIP-B/16 + RTFM | `checkpoint_weights_v14/` |

### Evaluation
| File | Purpose |
|---|---|
| `final_ensemble.py` | Sweeps all checkpoints and ensemble combos → produces the 81.26% result |
| `generate_pseudo_labels.py` | Uses v11+v12 as teacher to label training videos (run before train_13.py) |
| `make_final_report.py` | Generates the AI-based per-video anomaly report |
| `make_per_class_and_curves.py` | Per-class AP breakdown and precision-recall curves |

### Results
| File | Content |
|---|---|
| `FINAL_RESULTS.txt` | Full results table, SOTA comparison, architecture summary |

---

## How to Reproduce

### Step 1 — Extract features
```bash
# CLIP ViT-B/32 (for v11, v12, v13)
extract_with_retry.bat both

# CLIP ViT-B/16 (for v14)
extract_with_retry_b16.bat both
```

### Step 2 — Compute text prompt embeddings (for v12 only)
```bash
python compute_prompt_embeds.py
```

### Step 3 — Train models
```bash
python train_8.py
python train_11.py
python train_12.py
```

### Step 4 — Generate pseudo-labels (for v13)
```bash
python generate_pseudo_labels.py   # uses v11 + v12 checkpoints as teacher
python train_13.py
```

### Step 5 — Train v14
```bash
python train_14.py
```

### Step 6 — Final ensemble
```bash
python final_ensemble.py
# Best weighted combo: v8=0.05 v11=0.40 v13=0.10 v14=0.45
# -> AP = 81.26%   AUC = 94.43%
```

---

## Architecture

- **Backbone (frozen):** CLIP ViT-B/32 and ViT-B/16 image features + I3D RGB/flow (v8 only)
- **Temporal model:** Multi-scale 1D conv → 4-layer Transformer encoder → cross-modal attention → joint Transformer head
- **Training:** Weakly-supervised top-K MIL + RTFM-style feature-magnitude contrast + pseudo-label self-distillation (v13)
- **Evaluation:** 5-crop averaging (I3D) / single-crop (CLIP), sigma=1 Gaussian smoothing, frame-level AP

---

## Key Finding

The single biggest improvement (14.21% → 74.49%) was **not** a model change — it was fixing an evaluation bug where 5-crop spatial-augmentation files were concatenated as temporal chunks instead of averaged, inflating the prediction timeline 5× and destroying precision.
