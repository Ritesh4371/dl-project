# Quick Start Guide

Get up and running in 5 minutes.

## 1. Setup Environment

```powershell
# From project root directory
.\setup.ps1
```

This creates a virtual environment and installs all dependencies.

## 2. Run First Experiment

```powershell
# Make sure virtual environment is activated
python src/train.py
```

This trains a large baseline model and logs all findings to `logs/baseline_large/`.

## 3. View Results

```powershell
# Check the generated logs
Get-Content logs/baseline_large/findings.json | ConvertFrom-Json | ConvertTo-Json

# Or open in your editor for formatted viewing
code logs/baseline_large/
```

## 4. Analyze Findings

The logs include:
- **architecture.json**: Model configuration used
- **metrics.json**: Training/validation loss and accuracy per epoch
- **findings.json**: Dead neurons, overfitting/underfitting detection
- **findings_log.txt**: Real-time findings log

Look for:
- Which layers have dead neurons? (% > 10% is worth investigating)
- Is val loss increasing while train loss decreases? (overfitting)
- Are both losses stuck high? (underfitting)

## 5. Make Architecture Changes

Edit the `baseline_config` in `src/train.py`:

```python
baseline_config = {
    "backbone": [256, 512],    # Reduced from [512, 1024, 2048]
    "neck": [256],              # Reduced from [1024, 512]
    "head": [128],              # Reduced from [256, 128]
}
```

Then run again with a new experiment name:

```python
model, logger, monitor = train_model(
    exp_name="exp2_smaller",    # New name!
    architecture_config=baseline_config,
    num_epochs=5,
)
```

## 6. Compare Experiments

Review logs from different experiments:

```powershell
ls logs/         # See all experiments
```

Compare metrics and findings between runs to see what worked.

## 7. Document Your Work

After each meaningful experiment, update:
- `reports/EXPERIMENT_TRACKER.md` with observations and decisions

## Key Files to Edit

| File | Purpose |
|------|---------|
| `src/train.py` | Change architecture, epochs, batch size |
| `src/model.py` | Modify model structure if needed |
| `reports/EXPERIMENT_TRACKER.md` | Log findings and decisions |
| `notebooks/exploration.ipynb` | Interactive exploration |

## Common Commands

```powershell
# Activate environment
.\venv\Scripts\Activate.ps1

# Run training
python src/train.py

# Run with Jupyter
pip install jupyter
jupyter notebook notebooks/exploration.ipynb

# View logs
Get-Content logs/[exp_name]/findings.json

# Check model parameters
python -c "from src.model import CustomObjectDetectionModel; m = CustomObjectDetectionModel(); print(sum(p.numel() for p in m.parameters()))"
```

## Troubleshooting

**ModuleNotFoundError**: Make sure virtual environment is activated
```powershell
.\venv\Scripts\Activate.ps1
```

**CUDA errors**: Using CPU instead (slower but works)
```python
# In train.py, force CPU:
device = torch.device("cpu")
```

**Out of memory**: Reduce batch size or layer sizes in config

## What's Next?

1. **Run baseline** → Get baseline metrics
2. **Analyze findings** → Identify issues (dead neurons, overfitting, etc.)
3. **Tweak architecture** → Make targeted changes based on findings
4. **Compare** → See if changes improved performance
5. **Iterate** → Repeat steps 2-4 until satisfied
6. **Document** → Update EXPERIMENT_TRACKER.md with final decisions

Happy experimenting! 🧠
