# Pneumonia Detection — Capsule Network with Dynamic Routing Attention (PyTorch)

Executed PyTorch research notebook accompanying my **IEEE 2025** paper (*Advanced Pneumonia Detection in Chest X-Rays via Capsule Networks Integrated with Transformer Architectures and Dynamic Routing Attention Mechanisms*).

> **Transparency note:** This repository preserves the original executed Kaggle notebook (`capsule-network-with-dra.ipynb`) and its exact outputs/plots without alteration. Model weights were not saved in that original run (`torch.save` was not called); see [Limitations & Next Steps](#limitations--next-steps) below.

---

## Architecture

- **Input:** Grayscale chest X-ray (`L`), resized to `64 × 64`, flattened to a `4096`-dim vector
- **Capsule projection:** `Linear(4096 → 128)` → `Linear(128 → 128)`, reshaped to `8` capsules × `16` dims
- **DynamicRoutingAttention (`dim=16`, `heads=4`, `dropout=0.1`, `routing_iters=3`):** Multi-head self-attention block over the capsule tokens
- **Classifier head:** Flatten (`128`) → `Linear(128 → 1)` logit

## Dataset & Training Setup

| Item | Detail |
|---|---|
| Dataset | Kaggle `labeled-chest-xray-images` (`chest_xray/train` & `chest_xray/test`) |
| Classes | Binary: `NORMAL` (`0`) vs. `PNEUMONIA` (`1`) |
| Test Set | `624` images (`234` Normal, `390` Pneumonia) |
| Hardware | Kaggle NVIDIA Tesla T4 GPU |
| Loss & Optimizer | `BCEWithLogitsLoss`, `Adam(lr=0.001)` |
| Schedule | Batch size `32`, `100` epochs (train loss: `0.3662` → `0.0679`) |
| Evaluation | Held-out test set at batch size `1`, probability threshold `0.5` |

---

## Results (Held-Out Test Set, `n = 624`, Threshold `0.5`)

| Metric | Value | Notes |
|---|---|---|
| **ROC-AUC** | **0.95** | From ROC curve plot |
| **Accuracy** | **82.69%** | `516 / 624` |
| **Recall (Sensitivity)** | **0.9897** | `386 / 390` (only `4` false negatives) |
| **Precision** | **0.7878** | `386 / 490` |
| **F1 Score** | **0.8773** | Derived from confusion matrix |
| **Specificity** | **55.56%** | `130 / 234` (`104` false positives) |

### Confusion Matrix
`TN = 130`, `FP = 104`, `FN = 4`, `TP = 386`

![Confusion Matrix](docs/confusion_matrix.png)

### ROC Curve

![ROC Curve](docs/roc_curve.png)

---

## Limitations & Next Steps

1. **Threshold calibration:** Strong ranking (`0.95` ROC-AUC) and very low false negatives (`4 / 390`) come with low specificity (`55.56%`) at `threshold = 0.5`. Adding a dedicated validation split and tuning the threshold via PR curve / Youden's J (plus class weighting or focal loss) would meaningfully reduce false positives.
2. **Routing update rule:** In the original `DynamicRoutingAttention` module, the `routing_iters=3` loop repeats `softmax(scores)` on static attention logits rather than iteratively updating coupling coefficients by agreement (as in Sabour et al.). Replacing it with proper iterative routing-by-agreement and residual LayerNorm is the first architectural fix.
3. **Spatial feature extractor & baselines:** Feeding raw flattened `64 × 64` pixels into `nn.Linear` throws away 2D locality before capsule projection. A future iteration should add a convolutional stem (or patch tokenizer), higher resolution (`224 × 224`), augmentation, saved `.pt` checkpoints, and a direct CNN/ResNet baseline comparison.

## Files

- `capsule-network-with-dra.ipynb` — Original executed PyTorch notebook (outputs and plots embedded)
- `docs/confusion_matrix.png` — Confusion matrix extracted directly from notebook cell 8 output
- `docs/roc_curve.png` — ROC curve extracted directly from notebook cell 9 output
