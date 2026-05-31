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

> **Important — Azure free accounts do NOT include GPU compute.** GPU VM families
> (NC/ND/NV series) are blocked on free/trial subscriptions and require a paid plan plus a
> manually approved **vCPU quota increase**. So the `azure/` scripts here are provided for
> **learning and demonstration of a cloud job workflow only**. The actual experiment
> results in this repo were produced on **local compute** (an NVIDIA RTX 4060 Laptop GPU),
> not on Azure. If you have a paid subscription with GPU quota, the steps below will run the
> full batch in the cloud; otherwise just run everything locally with `run_experiment.py`.

The `azure/` folder treats each experiment as a named **job**. It provisions one Ubuntu GPU
VM, syncs the repo up, runs the jobs, and pulls results back. Full detail lives in
`azure/README.md`; here is the end-to-end guide.

### Prerequisites
- [Azure CLI](https://aka.ms/installazurecli) installed, then `az login`
- A **paid** subscription with GPU quota for the chosen VM size (request a quota increase in
  the portal under *Subscriptions → Usage + quotas* if `vm create` fails with a quota error)
- An SSH client (`ssh`/`scp` ship with Windows 10/11; `rsync` optional but faster)

### Step 1 — Configure
Edit `azure/config.env` to set your resource group, region, and VM size:
```ini
RESOURCE_GROUP=dl-sem6-rg
LOCATION=eastus
VM_NAME=dl-sem6-gpu
VM_SIZE=Standard_NC4as_T4_v3   # NVIDIA T4; change to your quota
USE_SPOT=true                  # spot pricing ~60-90% cheaper (can be evicted)
JOBS=exp1_baseline exp2_add_dropout ...   # default jobs (all 12)
```

### Step 2 — Provision the VM
```powershell
.\azure\01_provision.ps1
```
Creates the resource group, the GPU VM (Ubuntu 22.04), opens SSH port 22, installs the
NVIDIA driver extension, and prints the **public IP**.

### Step 3 — Upload the code
```powershell
.\azure\sync_up.ps1
```
Copies the repo to the VM (excludes `data/`, `logs/`, `models/`, `.venv` — those are
regenerated on the VM).

### Step 4 — Set up the Python env on the VM (one time)
```powershell
ssh azureuser@<PUBLIC_IP>
bash ~/dl_sem6_project/azure/02_setup_vm.sh
exit
```
Creates a venv, installs CUDA PyTorch + `requirements.txt`, and verifies
`torch.cuda.is_available()`.

### Step 5 — Run the jobs
```powershell
.\azure\run_remote_jobs.ps1                              # all 12 (the default JOBS)
.\azure\run_remote_jobs.ps1 exp5_l2_regularization exp3_batch_norm   # a subset
```
On the VM the runner (`azure/03_run_jobs.sh`) executes one experiment per job, writing:
- `azure/job_logs/<exp>.log` — full stdout/stderr per job
- `azure/job_logs/manifest.tsv` — `job  status  seconds  started` table
- `logs/`, `models/<exp>.pt`, `reports/` — the same artifacts as a local run

Jobs run **sequentially** and the runner continues even if one fails, so a single bad job
doesn't abort the batch.

### Step 6 — Pull results back
```powershell
.\azure\sync_down.ps1
```
Downloads `logs/`, `models/`, `reports/`, `outputs/`, and `azure/job_logs/` to your machine.
You can then view charts in `reports/` or run local inference:
```powershell
python inference.py --list-models
```

### Step 7 — Tear down (stop billing)
```powershell
.\azure\teardown.ps1
```
Deletes the resource group and everything in it. **Always do this when finished** — an
allocated GPU VM keeps billing even when idle. Spot T4 runs roughly \$0.2–0.5/hr; all 12
jobs typically finish in well under an hour.

---

## Understanding The Experiments

Each experiment is one CNN configuration defined in `sequential_experiments.py`
(`experiments_library`). A "run" does the full loop:

1. **Load data** — CIFAR-10 train/val/test via `src/data_loader.py` (auto-downloaded).
2. **Build model** — `ImageClassifier` (standard) or `LightweightClassifier` (mobile) from
   `src/optimized_model.py`, configured by that experiment's `config`.
3. **Train** — 15 epochs in `src/train_real_data.py`, logging per-epoch train/val loss and
   accuracy, checking for **dead neurons** (forward hooks) and **over/underfitting** (the
   train–val gap).
4. **Save** — metrics + findings to `logs/<exp>/`, and a checkpoint to `models/<exp>.pt`.
5. **Aggregate & visualize** — `run_experiment.py` then rebuilds `logs/all_results.json`,
   the `reports/*.png` charts, and `reports/RESULTS_SUMMARY.txt`.

**Reading the output:** the experiment prints per-epoch lines and a final fit-status tag —
`[BALANCED]`, `[OVERFITTING]`, or `[UNDERFITTING]` — based on the val−train loss gap (see
*Results Format* below). Compare experiments with `python sequential_experiments.py 13` or by
opening the charts in `reports/`.

**Changing an experiment:** edit its entry in `sequential_experiments.py` — e.g. adjust
`conv_channels`, `dropout_rate`, `l2_reg`, `batch_size`, `optimizer`, or `epochs` — then
re-run `python run_experiment.py <name>`.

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
