# Deep Learning Sem 6 Project — CNN Optimization Study

A hands-on deep learning project that builds custom CNN architectures from scratch (no pretrained models) and explores how different optimization and regularization techniques affect training dynamics, accuracy, and model size on **CIFAR-10**.

The project is structured as **sequential trial-and-error experiments** — run one experiment, analyze the result, then decide what to try next. It also ships an **inference pipeline** (classify your own images) and **Azure GPU job scripts** (run all experiments on a cloud VM).

---

## Goals

1. Build custom CNN classification models **without pre-trained architectures**.
2. Start from a baseline and detect:
   - Dead neurons (via forward hooks on activations)
   - Overfitting (large train/val loss gap)
   - Underfitting (high loss on both)
3. Iteratively tweak architecture and training hyperparameters.
4. Log every finding for reproducibility.
5. Compare 12 configurations side-by-side.

---

## Getting Started

### 1. Clone the repo
```powershell
git clone https://github.com/Ritesh4371/dl-project.git
cd dl-project
```

### 2. Create a virtual environment and install dependencies

**Option A — automated (Windows / PowerShell):**
```powershell
.\setup.ps1
```
This creates `venv\`, activates it, and installs `requirements.txt`.

**Option B — manual:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1        # PowerShell
# source venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

### 3. (Recommended) Install the CUDA build of PyTorch for GPU training
`requirements.txt` pins a CPU-compatible torch. For GPU training, reinstall the CUDA wheel
matching your driver (CUDA 12.1 shown):
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Verify the GPU is visible
```powershell
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

### 5. Run your first experiment
The CIFAR-10 dataset (~340 MB) downloads automatically into `data/` on first run.
```powershell
python run_experiment.py exp5_l2_regularization
```

---

## Command Cheat-Sheet

| Goal | Command |
|------|---------|
| Setup (Windows) | `.\setup.ps1` |
| Install CUDA torch | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` |
| List experiment names | `python run_experiment.py --list` |
| Run one experiment (end-to-end) | `python run_experiment.py exp5_l2_regularization` |
| Run all 12 experiments | `python run_experiment.py --all` |
| Rebuild reports/visuals only | `python run_experiment.py --report-only` |
| Interactive menu | `python sequential_experiments.py` |
| Run experiment N from menu | `python sequential_experiments.py 4` |
| View ranked results | `python sequential_experiments.py 13` |
| Live progress monitor | `.\MONITOR_PROGRESS.ps1` |
| Classify your own images | `python inference.py` |
| Inference with a specific model | `python inference.py --model exp5_l2_regularization` |
| List trained checkpoints | `python inference.py --list-models` |
| Provision Azure GPU VM | `.\azure\01_provision.ps1` |
| Run jobs on Azure | `.\azure\run_remote_jobs.ps1` |
| Pull Azure results back | `.\azure\sync_down.ps1` |
| Tear down Azure (stop billing) | `.\azure\teardown.ps1` |

---

## Project Structure

```
dl_sem6_project/
├── src/
│   ├── data_loader.py          # CIFAR-10 / MNIST loaders + augmentation
│   ├── optimized_model.py      # ImageClassifier + LightweightClassifier
│   ├── train_real_data.py      # Training loop, mixed precision, checkpoint saving
│   ├── analysis.py             # Dead neuron + fit-status detection
│   ├── logger.py               # JSON logging (no timestamps)
│   └── visualize_results.py    # Plots & summary report generation
├── sequential_experiments.py   # Interactive menu / CLI runner for 12 experiments
├── run_experiment.py           # End-to-end CLI: train -> logs -> reports -> visuals
├── inference.py                # Classify images from inputs/ -> annotated outputs/
├── inputs/                     # Drop your own images here for inference
├── outputs/                    # Annotated predictions + predictions.json
├── models/                     # Trained checkpoints (<exp>.pt)  [gitignored]
├── logs/                       # Per-experiment results (metrics, findings)
├── reports/                    # Generated visualizations + summary
├── azure/                      # Run experiments as jobs on an Azure GPU VM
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

### Single experiment, end-to-end (recommended)
Trains, aggregates results, and regenerates reports/visuals in one shot:
```powershell
python run_experiment.py exp5_l2_regularization
python run_experiment.py --all          # run all 12, then report
python run_experiment.py --list         # list experiment names
python run_experiment.py --report-only  # rebuild reports/visuals without training
```

### Interactive menu
```powershell
python sequential_experiments.py
```
Pick 1–12 to run an experiment, 13 to view rankings, 14 to generate plots, 15 to exit.

### Monitor progress live
```powershell
.\MONITOR_PROGRESS.ps1
```

---

## Inference On Your Own Images

CIFAR-10 is a **classification** task, so inference annotates each image with the predicted
class and top-3 confidence bars (no bounding boxes).

```powershell
# 1. Drop .jpg / .png images into inputs/
# 2. Run inference (uses the best checkpoint by val accuracy)
python inference.py

# Options:
python inference.py --model exp5_l2_regularization   # pick a specific checkpoint
python inference.py --list-models                    # show available checkpoints
python inference.py --input some\dir --output out\dir
```

Annotated images land in `outputs/<name>_pred.png` plus an `outputs/predictions.json`
summary. Checkpoints are produced automatically by training (`models/<exp>.pt`).

> Note: the model is trained on 32×32 CIFAR-10 across 10 classes (airplane, automobile,
> bird, cat, deer, dog, frog, horse, ship, truck). Unrelated photos may classify poorly —
> that's a property of the dataset, not a bug.

---

## Running On Azure (GPU VM jobs)

The `azure/` folder provisions one Ubuntu GPU VM, runs each experiment as a named **job**,
and pulls results back. See `azure/README.md` for full details. Quick version:

```powershell
.\azure\01_provision.ps1        # create GPU VM + NVIDIA driver
.\azure\sync_up.ps1             # upload code
# ssh in once: bash ~/dl_sem6_project/azure/02_setup_vm.sh
.\azure\run_remote_jobs.ps1     # run all 12 jobs (or pass specific names)
.\azure\sync_down.ps1           # pull logs/models/reports back
.\azure\teardown.ps1            # delete resources (stops billing)
```

Each job logs to `azure/job_logs/<exp>.log` with a `manifest.tsv` status table. Defaults to
a spot NVIDIA T4 (~\$0.2–0.5/hr); **always tear down when done.**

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
Status: [BALANCED] - Good generalization
```

**Interpretation:**
- **Gap < 0.1** → Balanced
- **Gap 0.1–0.3** → Slight overfitting
- **Gap > 0.3** → Strong overfitting
- **Both losses high & flat** → Underfitting

All metrics are saved to `logs/expN_*/metrics.json` and aggregated into
`logs/all_results.json`.

---

## Final Results (12/12 complete)

Ranked by best validation accuracy:

| Rank | Experiment | Val Acc | Final Val Loss |
|------|------------|---------|----------------|
| 1 | exp5_l2_regularization | **77.7%** | 0.658 |
| 2 | exp3_batch_norm | 77.1% | 0.721 |
| 3 | exp1_baseline | 74.4% | 0.747 |
| 4 | exp6_larger_network | 71.4% | 0.808 |
| 5 | exp4_batch_norm_dropout | 61.3% | 1.068 |
| 6 | exp7_smaller_network | 60.1% | 1.134 |
| 7 | exp2_add_dropout | 58.8% | 1.129 |
| 8 | exp9_large_batch_size | 53.6% | 1.262 |
| 9 | exp10_small_batch_size | 48.7% | 1.447 |
| 10 | exp11_lightweight | 43.1% | 1.551 |
| 11 | exp8_separable_conv | 40.7% | 1.612 |
| 12 | exp12_ultra_lightweight | 40.6% | 1.622 |

**Key takeaways:**
- **L2 regularization (weight decay via AdamW) is the winner** at 77.7% val accuracy.
- **Batch norm alone** nearly matches it (77.1%) and converges much faster than the baseline.
- **Dropout(0.3) hurt** here — the model is small enough that it under-fit with dropout on.
- **Larger batch (128) and tiny batch (8)** both underperformed the default 32 in 15 epochs.
- **Lightweight / separable models** trade ~30–37% accuracy for 4–16× fewer parameters —
  the expected mobile/embedded tradeoff.

---

## Tech Stack

- **PyTorch** (CUDA, mixed precision via `torch.cuda.amp`)
- **torchvision** for CIFAR-10
- **Pillow** for inference annotation
- **NumPy / JSON** for logging
- **Matplotlib** for visualization
- Python 3.x, Windows 11 (Azure scripts target Ubuntu 22.04)

---

## Key Design Choices

1. **No pre-trained weights** — every model trains from scratch.
2. **No timestamps in logs** — clean JSON for diffing and aggregation.
3. **Forward hooks for dead neuron detection** — captures real activations, not synthetic inputs.
4. **Adaptive average pooling** before dense layers — works for any input size.
5. **Sequential, not parallel** — each experiment informs the next.
6. **Checkpoints saved per experiment** — training writes `models/<exp>.pt` for reuse in inference.

---

## Choosing The Final Model

| Use case | Pick |
|----------|------|
| Max accuracy | exp5 (L2 regularization) |
| Fastest training | exp3 (Batch Norm) |
| Mobile deployment | exp11 (Lightweight) |
| Embedded / microcontroller | exp12 (Ultra-Lightweight) |
| Balanced default | exp5 |
