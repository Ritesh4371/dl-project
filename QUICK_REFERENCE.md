# Quick Reference: Commands & Tips

## Essential Commands

### Run All 12 Real Data Experiments
```bash
cd E:\New folder (2)\dl_sem6_project
python run_real_experiments.py
# Runtime: 2-3 hours on GPU, 12+ hours on CPU
```

### Generate Visualizations After Experiments
```bash
python src/visualize_results.py
# Creates: loss_comparison.png, technique_analysis.png, RESULTS_SUMMARY.txt
```

### Check Experiment Progress
```bash
# View completed experiments
ls -l logs/

# View best result so far
cat logs/all_results.json | python -m json.tool | head -50

# Monitor in real-time
watch -n 5 "ls -1 logs/exp*/metrics.json && tail -n 1 logs/all_results.json"
```

### View Specific Experiment Results
```bash
# EXP4 (best balanced results expected)
cat logs/exp4_batch_norm_dropout/metrics.json

# View findings (dead neurons, overfitting)
cat logs/exp4_batch_norm_dropout/findings.json
```

### Train a Single Experiment (Quick Test)
```python
python -c "
from src.train_real_data import train_model
model, logger, monitor = train_model(
    exp_name='quick_test',
    dataset_name='cifar10',
    num_epochs=3,
    batch_size=64,
)
print(monitor.get_summary())
"
```

---

## File Locations

### Main Scripts
```
run_real_experiments.py          Run all 12 experiments
src/train_real_data.py          Training pipeline
src/optimized_model.py          Model classes
src/data_loader.py              CIFAR-10/MNIST loaders
src/visualize_results.py        Generate charts
```

### Documentation
```
QUICK_REFERENCE.md              This file
TECHNIQUES_GUIDE.md             Explain all 12 techniques
SETUP_AND_EXPERIMENTS.md        Setup guide
INTEGRATION_GUIDE.md            Architecture progression
ARCHITECTURE_FLOW.md            Phase 1 results
VISUAL_COMPARISON.txt           Phase 1 charts
```

### Results
```
logs/exp1_baseline/
logs/exp2_add_dropout/
logs/exp3_batch_norm/
logs/exp4_batch_norm_dropout/
logs/exp5_l2_regularization/
logs/exp6_larger_network/
logs/exp7_smaller_network/
logs/exp8_separable_conv/
logs/exp9_large_batch_size/
logs/exp10_small_batch_size/
logs/exp11_lightweight/
logs/exp12_ultra_lightweight/
logs/all_results.json

reports/
  loss_comparison.png
  technique_analysis.png
  RESULTS_SUMMARY.txt
```

---

## Understanding Results

### Loss Values
```
Excellent:   < 0.2  (very good convergence)
Good:        0.2-0.5
Okay:        0.5-1.0
Poor:        > 1.0
```

### Accuracy (CIFAR-10)
```
Excellent:   > 85%
Good:        78-85%
Okay:        70-78%
Poor:        < 70%
```

### Training/Validation Gap
```
Good:        Gap < 0.1  (balanced)
Warning:     Gap 0.1-0.5 (slight overfitting)
Bad:         Gap > 0.5  (severe overfitting)
Underfitting: Similar losses, both high
```

---

## Model Selection Guide

### Maximum Accuracy
```python
# Choose: EXP4 or EXP6
config = {
    'conv_channels': [64, 128, 256],
    'dense_layers': [512, 256],
    'dropout_rate': 0.3,
    'use_batch_norm': True,
    'use_separable': False,
}
# Expected: 80-85% accuracy
# Size: 5-10MB
# Speed: 20-30ms
```

### Mobile Deployment
```python
# Choose: EXP11 (Lightweight width=0.5)
config = {'width_mult': 0.5, 'dropout_rate': 0.2}
# Expected: 75-78% accuracy
# Size: <2MB
# Speed: <5ms on mobile
```

### Embedded Systems
```python
# Choose: EXP12 (Ultra-Lightweight width=0.25)
config = {'width_mult': 0.25, 'dropout_rate': 0.1}
# Expected: 65-70% accuracy
# Size: <500KB
# Speed: <1ms
```

### Fastest Training
```python
# Choose: EXP9 or EXP7
# Large batch or small network
batch_size = 128  # or 256
# Expected: 3-5x faster per epoch
# Trade-off: Slightly lower accuracy
```

---

## Debugging & Troubleshooting

### Check GPU Availability
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
```

### Check Memory Usage
```bash
# During training (GPU)
nvidia-smi

# During training (CPU)
watch -n 1 "free -h | grep Mem"
```

### Out of Memory Error
```python
# Reduce batch size
batch_size = 16  # (from 32 or 64)

# Or use smaller model
model_type = "lightweight"
width_mult = 0.5
```

### Training Loss Not Decreasing
```python
# Try higher learning rate
learning_rate = 0.01

# Or add learning rate scheduler
scheduler_type = "cosine"

# Or check data is loading correctly
for batch, labels in dataloader:
    print(batch.shape, labels.shape)
    break
```

### CIFAR-10 Download Issues
```bash
# Manual download
python -c "import torchvision; torchvision.datasets.CIFAR10('data/cifar10', download=True)"

# Or use different dataset
dataset_name = "mnist"  # Smaller, faster
```

---

## Performance Tips

### Faster Training
1. Use GPU: `torch.cuda.is_available()` ✓
2. Large batch size: `batch_size = 128`
3. Smaller model: `'conv_channels': [16, 32, 64]`
4. Fewer epochs: `num_epochs = 10` (for testing)
5. Mixed precision: `use_mixed_precision=True`

### Better Accuracy
1. More epochs: `num_epochs = 50`
2. Smaller batch: `batch_size = 8`
3. Batch normalization: `use_batch_norm=True`
4. Dropout: `dropout_rate=0.3`
5. L2 regularization: `l2_reg=0.0001`
6. Larger model: `'conv_channels': [64, 128, 256]`

### Smaller Model
1. Reduce channels: `[16, 32, 64]` → `[8, 16, 32]`
2. Separable conv: `use_separable=True`
3. Lightweight: `model_type='lightweight'`
4. Width mult: `width_mult=0.25`

---

## Quick Experiments

### Test New Technique in 5 Minutes
```python
from src.train_real_data import train_model

model, logger, monitor = train_model(
    exp_name="quick_test",
    dataset_name="cifar10",
    num_epochs=2,           # Quick!
    batch_size=128,         # Fast batches
    model_type="lightweight" # Small model
)
print(monitor.get_summary())
```

### Compare Two Configs
```python
from src.train_real_data import train_model

configs = [
    {"conv_channels": [32, 64, 128], "dropout_rate": 0.0},
    {"conv_channels": [32, 64, 128], "dropout_rate": 0.3},
]

for i, config in enumerate(configs):
    model, logger, monitor = train_model(
        exp_name=f"comparison_{i}",
        model_config=config,
        num_epochs=5,
    )
    print(f"Config {i}: {monitor.get_summary()['best_val_loss']:.4f}")
```

---

## Monitoring During Training

### Terminal 1: Start Experiments
```bash
python run_real_experiments.py
```

### Terminal 2: Monitor Progress (Linux/Mac)
```bash
# Watch experiments in real-time
watch -n 5 "
  echo '=== CIFAR-10 Real Data Experiments ===';
  ls logs/exp*/metrics.json 2>/dev/null | wc -l;
  echo 'experiments completed';
  echo '';
  echo '=== Best Results So Far ===';
  for f in logs/exp*/metrics.json; do
    exp=\$(dirname \$f);
    val_loss=\$(python -c \"
      import json
      with open('\$f') as fh:
        data = json.load(fh)
        print(data['metrics'][-1]['val_loss'])
    \");
    echo \"\$exp: \$val_loss\";
  done | sort -t: -k2 -n | head -3
"
```

### Terminal 2: Monitor Progress (Windows PowerShell)
```powershell
while($true) {
    Clear-Host
    Write-Host "=== CIFAR-10 Experiments Progress ===" -ForegroundColor Cyan
    $completed = (Get-ChildItem logs/exp*/metrics.json -ErrorAction SilentlyContinue).Count
    Write-Host "Completed: $completed/12" -ForegroundColor Yellow
    
    Write-Host "`n=== Latest Results ===" -ForegroundColor Cyan
    Get-ChildItem logs/exp*/metrics.json -ErrorAction SilentlyContinue | ForEach-Object {
        $json = Get-Content $_.FullName | ConvertFrom-Json
        $valLoss = $json.metrics[-1].val_loss
        Write-Host "$(Split-Path -Parent $_): $([Math]::Round($valLoss, 4))"
    } | Sort-Object -Property {[double]($_ -split ': ')[1]}
    
    Start-Sleep -Seconds 10
}
```

---

## Key Insights to Remember

### Regularization Works
- Dropout + Batch Norm: 20-25% better generalization
- L2 Regularization: Prevents weight explosion
- Benefit: Better accuracy on unseen data

### Batch Size Matters
- Large (128): Fast training, 30% fewer updates
- Small (8): Slow training, better final accuracy
- Pick: Based on your GPU memory and time budget

### Mobile Matters
- Depthwise Separable: 8x smaller, same accuracy
- Lightweight: Real-time on phones
- Trade-off: 5-10% accuracy loss = 5MB→2MB saved

### No One-Size-Fits-All
- Research: Maximize accuracy
- Production: Balance accuracy/speed/size
- Mobile: Minimize size/power

---

## After Experiments Complete

### 1. Analyze
```bash
python src/visualize_results.py
```

### 2. Review
```bash
cat reports/RESULTS_SUMMARY.txt
```

### 3. Compare
```bash
python -c "
import json
with open('logs/all_results.json') as f:
    results = json.load(f)
    for r in sorted(results, key=lambda x: x['final_val_loss'])[:3]:
        print(f\"{r['name']}: {r['final_val_loss']:.4f}\")
"
```

### 4. Select Best
Based on your constraint (accuracy, speed, size)

### 5. Deploy
Fine-tune winner and export for production

---

## One-Liners

```bash
# Count completed experiments
ls logs/exp*/metrics.json 2>/dev/null | wc -l

# Get best validation loss
python -c "import json; print(min(json.load(open('logs/all_results.json')), key=lambda x: x['final_val_loss'])['name'])"

# Extract all accuracies
python -c "import json; data=json.load(open('logs/all_results.json')); [print(f\"{r['name']}: {r.get('best_val_acc', 'N/A')}%\") for r in data]"

# Compare techniques
python src/visualize_results.py && open reports/RESULTS_SUMMARY.txt
```

---

## Most Important Files

### For Understanding
1. **INTEGRATION_GUIDE.md** - Why 3 phases?
2. **TECHNIQUES_GUIDE.md** - What do techniques do?
3. **SETUP_AND_EXPERIMENTS.md** - How to run?

### For Implementing
1. **run_real_experiments.py** - Run everything
2. **src/train_real_data.py** - Core training
3. **src/optimized_model.py** - Models

### For Analyzing
1. **src/visualize_results.py** - Generate charts
2. **reports/RESULTS_SUMMARY.txt** - Best results
3. **logs/all_results.json** - Raw data

---

**Happy experimenting! You've got this! 🚀**
