# Deep Learning Sem 6 Project — CNN Optimization Study

A hands-on deep learning project that builds custom CNN architectures from scratch (no pretrained models) and explores how different optimization and regularization techniques affect training dynamics, accuracy, and model size on **CIFAR-10**.

The project is structured as **sequential trial-and-error experiments** — run one experiment, analyze the result, then decide what to try next. This is real learning, not batch processing.

---

## Goals

1. Build a custom CNN object detection / classification model **without using pre-trained architectures**.
2. Start with a large random architecture and detect:
   - Dead neurons (via forward hooks on activations)
   - Overfitting (large train/val loss gap)
   - Underfitting (high loss on both)
3. Iteratively tweak architecture and training hyperparameters.
4. Log every finding for reproducibility.
5. Compare 12 configurations side-by-side.

---

## Project Structure

```
dl_sem6_project/
├── src/
│   ├── data_loader.py          # CIFAR-10 / MNIST loaders + augmentation
│   ├── optimized_model.py      # ImageClassifier + LightweightClassifier
│   ├── train_real_data.py      # Training loop with mixed precision, schedulers
│   ├── analysis.py             # Dead neuron + fit-status detection
│   ├── logger.py               # JSON logging (no timestamps)
│   └── visualize_results.py    # Plots & summary report generation
├── sequential_experiments.py   # Interactive menu / CLI runner for 12 experiments
├── logs/                       # Per-experiment results
│   └── expN_<name>/
│       ├── architecture.json
│       ├── metrics.json
│       ├── findings.json
│       └── findings_log.txt
├── reports/                    # Generated visualizations
├── MONITOR_PROGRESS.ps1        # Live progress monitor (PowerShell)
└── README.md
```

---

## The 12 Experiments

| # | Name | Technique Tested |
|---|------|-------------------|
| 1 | Baseline | Plain CNN, no regularization (control) |
| 2 | Dropout | Dropout(0.3) only |
| 3 | Batch Norm | BatchNorm only |
| 4 | BN + Dropout | Combined regularization |
| 5 | L2 Regularization | Weight decay via AdamW |
| 6 | Larger Network | Channels [64,128,256] + dense [512,256] |
| 7 | Smaller Network | Channels [16,32,64] + dense [128,64] |
| 8 | Separable Conv | MobileNet-style depthwise separable |
| 9 | Large Batch (128) | GPU efficiency test |
| 10 | Small Batch (8) | Gradient noise / generalization test |
| 11 | Lightweight | width_mult = 0.5 (mobile-ready) |
| 12 | Ultra-Lightweight | width_mult = 0.25 (embedded) |

All experiments train for **15 epochs** on CIFAR-10 on a CUDA GPU.

---

## How To Run

### Interactive Menu
```powershell
cd "E:\New folder (2)\dl_sem6_project"
python sequential_experiments.py
```
Pick a number 1–12 to run an experiment, 13 to view rankings, 14 to generate plots, 15 to exit.

### Run A Specific Experiment Directly
```powershell
python sequential_experiments.py 4
```

### Monitor Progress Live
```powershell
.\MONITOR_PROGRESS.ps1
```

### View Ranked Results
```powershell
python sequential_experiments.py 13
```

---

## Results Format

After each experiment:

```
RESULTS:
Best Train Loss:     0.6308
Best Val Loss:       0.6626
Final Train Loss:    0.6308
Final Val Loss:      0.7213
Gap (Val - Train):   0.0906
Status: ✓ BALANCED - Good generalization
```

**Interpretation:**
- **Gap < 0.1** → Balanced
- **Gap 0.1–0.3** → Slight overfitting
- **Gap > 0.3** → Strong overfitting
- **Both losses high & flat** → Underfitting

All metrics are saved to `logs/expN_*/metrics.json` for later comparison.

---

## Findings So Far (8/12 complete)

| Rank | Experiment | Val Loss | Val Acc |
|------|------------|----------|---------|
| 1 | exp5_l2_regularization | 0.6576 | **77.5%** |
| 2 | exp3_batch_norm | 0.7213 | 74.8% |
| 3 | exp1_baseline | 0.7472 | 74.4% |
| 4 | exp6_larger_network | 0.8082 | 71.4% |
| 5 | exp4_batch_norm_dropout | 1.0684 | 61.2% |
| 6 | exp2_add_dropout | 1.1291 | 58.8% |
| 7 | exp11_lightweight | 1.5509 | 43.0% |
| 8 | exp12_ultra_lightweight | 1.6217 | 40.5% |

**Key takeaways:**
- **L2 regularization (weight decay) is the current winner** at 77.5% val accuracy.
- **Batch norm alone speeds training ~3×** (13 min vs 40 min) with similar accuracy.
- **Dropout(0.3) hurt** in this setup — the model is small enough that it didn't need it.
- **Lightweight models** lose ~30% accuracy in exchange for 4–16× parameter savings.

---

## Tech Stack

- **PyTorch** (CUDA, mixed precision via `torch.cuda.amp`)
- **torchvision** for CIFAR-10
- **NumPy / JSON** for logging
- **Matplotlib** for visualization
- Python 3.13, Windows 11

---

## Key Design Choices

1. **No pre-trained weights** — every model trains from scratch.
2. **No timestamps in logs** — clean JSON for diffing and aggregation.
3. **Forward hooks for dead neuron detection** — captures activations during real forward passes, not synthetic inputs.
4. **Adaptive average pooling** before dense layers — works for any input size.
5. **Sequential, not parallel** — each experiment informs the next.

---

## Choosing The Final Model

| Use case | Pick |
|----------|------|
| Max accuracy | exp5 (L2 regularization) |
| Fastest training | exp3 (Batch Norm) |
| Mobile deployment | exp11 (Lightweight) |
| Embedded / microcontroller | exp12 (Ultra-Lightweight) |
| Balanced default | exp5 |
