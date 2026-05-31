# Real Data Training Setup & 12 Experiments Guide

## Project Overview

This enhanced project implements **12 comprehensive machine learning experiments** on **real image data (CIFAR-10)** with various optimization techniques.

### What's New
- ✅ Real dataset from torchvision (CIFAR-10)
- ✅ Batch training with proper data loaders
- ✅ 12 experiments with different techniques
- ✅ Comprehensive metrics logging (loss, accuracy)
- ✅ Dead neuron analysis
- ✅ Visualization and comparison tools

---

## Quick Start

### 1. Run All 12 Experiments

```bash
cd E:\New folder (2)\dl_sem6_project
python run_real_experiments.py
```

**Runtime**: ~2-3 hours for all 12 experiments  
**GPU**: Strongly recommended (10x speedup)

### 2. View Results

```bash
# After experiments complete:
python src/visualize_results.py
```

This generates:
- `reports/loss_comparison.png` - Loss curves and comparisons
- `reports/technique_analysis.png` - Technique effectiveness
- `reports/RESULTS_SUMMARY.txt` - Detailed text summary

### 3. Analyze Logs

```bash
# View best experiment logs
cat logs/exp4_batch_norm_dropout/metrics.json
cat logs/exp4_batch_norm_dropout/findings.json
```

---

## 12 Experiments Explained

### Experiment 1: **BASELINE**
- Standard CNN, no regularization
- **Purpose**: Control group
- **Expected**: Good training, poor validation (overfitting)

### Experiment 2: **DROPOUT (0.3)**
- Adds dropout layers (30% neuron drop)
- **Purpose**: Prevent overfitting through regularization
- **Expected**: Slower training, better generalization

### Experiment 3: **BATCH NORMALIZATION**
- Normalizes layer inputs
- **Purpose**: Faster convergence, stabilize training
- **Expected**: Much faster convergence

### Experiment 4: **BATCH NORM + DROPOUT** ⭐
- Combines both techniques
- **Purpose**: Best of both worlds
- **Expected**: Fastest convergence + best generalization

### Experiment 5: **L2 REGULARIZATION**
- Weight decay in optimizer
- **Purpose**: Penalize large weights
- **Expected**: Smoother training, better generalization

### Experiment 6: **LARGER NETWORK**
- More channels: [64,128,256] vs [32,64,128]
- **Purpose**: Increase capacity for complex patterns
- **Expected**: Better accuracy, slower, overfitting risk

### Experiment 7: **SMALLER NETWORK**
- Fewer channels: [16,32,64]
- **Purpose**: Reduce parameters, improve inference speed
- **Expected**: Faster training, lower accuracy

### Experiment 8: **SEPARABLE CONVOLUTION** (MobileNet-style)
- Depthwise + Pointwise convolution
- **Purpose**: 8x parameter reduction
- **Expected**: Similar accuracy, much smaller model

### Experiment 9: **LARGE BATCH SIZE (128)**
- Batch size tuning for GPU efficiency
- **Purpose**: Faster wall-clock training
- **Expected**: 2-3x faster training, stable gradients

### Experiment 10: **SMALL BATCH SIZE (8)**
- Small batch for better generalization
- **Purpose**: Noisier gradients = better exploration
- **Expected**: Better final accuracy, slower training

### Experiment 11: **LIGHTWEIGHT MODEL (width=0.5)**
- Mobile-optimized architecture
- **Purpose**: Deployable on mobile phones
- **Expected**: 1/4 parameters, fast inference, good accuracy

### Experiment 12: **ULTRA-LIGHTWEIGHT (width=0.25)**
- Extreme compression for microcontrollers
- **Purpose**: Embedded systems
- **Expected**: 1/16 parameters, real-time on microcontroller

---

## File Structure

```
dl_sem6_project/
├── data/
│   ├── cifar10/           ← Auto-downloaded CIFAR-10
│   ├── mnist/             ← Optional MNIST
│   └── fashion_mnist/     ← Optional Fashion-MNIST
│
├── src/
│   ├── data_loader.py     ← Load CIFAR-10, MNIST, Fashion-MNIST
│   ├── optimized_model.py ← CNN, Separable Conv, Lightweight models
│   ├── train_real_data.py ← Training pipeline with batch support
│   ├── visualize_results.py ← Create charts and summaries
│   └── [previous files...]
│
├── logs/
│   ├── exp1_baseline/
│   │   ├── architecture.json
│   │   ├── metrics.json         ← Loss, accuracy per epoch
│   │   ├── findings.json        ← Dead neurons, overfitting
│   │   └── findings_log.txt
│   ├── exp2_add_dropout/
│   ├── exp3_batch_norm/
│   ├── ...exp12_ultra_lightweight/
│   └── all_results.json        ← Aggregated results
│
├── reports/
│   ├── loss_comparison.png      ← Generated chart
│   ├── technique_analysis.png   ← Generated chart
│   └── RESULTS_SUMMARY.txt      ← Generated summary
│
└── run_real_experiments.py      ← Run all 12 experiments
```

---

## Dataset Information

### CIFAR-10
- **Size**: 60K images (50K train, 10K test)
- **Resolution**: 32×32 pixels, RGB (3 channels)
- **Classes**: 10 (airplane, automobile, bird, cat, ...)
- **Download**: Automatic (first run)
- **Space**: ~170MB

### MNIST (Optional)
- **Size**: 70K images (60K train, 10K test)
- **Resolution**: 28×28 pixels, Grayscale (1 channel)
- **Classes**: 10 (digits 0-9)

### Fashion-MNIST (Optional)
- **Size**: 70K images
- **Resolution**: 28×28 pixels, Grayscale
- **Classes**: 10 (clothing items)

---

## Hardware & Runtime

### GPU Recommended (NVIDIA CUDA)
```bash
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"
```

### Expected Runtime
| GPU | CPU |
|-----|-----|
| RTX 3070: ~2 hours | CPU only: ~12 hours |
| RTX 4080: ~1 hour | M1/M2 Mac: ~8 hours |
| A100: ~30 min | - |

### Memory Requirements
| GPU VRAM | CPU RAM |
|----------|---------|
| 6GB minimum | 16GB minimum |
| 8GB recommended | 32GB recommended |
| 12GB+ ideal | 64GB ideal |

---

## Monitoring Progress

### Real-time Monitoring (while running)

```bash
# Terminal 1: Start experiments
python run_real_experiments.py

# Terminal 2: Monitor logs
watch -n 5 "ls -lh logs/ && tail logs/*/findings_log.txt"
```

### Check Specific Experiment

```bash
# View current metrics
tail -f logs/exp4_batch_norm_dropout/metrics.json

# View dead neuron detections
grep "dead_neurons" logs/exp4_batch_norm_dropout/findings.json
```

### Progress Indicators
- Look for increasing accuracy per epoch
- Training loss should decrease
- Validation loss should stabilize
- Check GPU utilization: `nvidia-smi` (every 5s)

---

## Running Individual Experiments

### Test Single Experiment (5 epochs)
```python
from src.train_real_data import train_model

model, logger, monitor = train_model(
    exp_name="test_exp",
    dataset_name="cifar10",
    model_config={
        'conv_channels': [32, 64, 128],
        'dense_layers': [256, 128],
        'dropout_rate': 0.3,
        'use_batch_norm': True,
    },
    num_epochs=5,  # Quick test
    batch_size=64,
    optimizer_type="adam",
)
```

### Using Different Datasets
```python
# MNIST instead of CIFAR-10
train_model(..., dataset_name="mnist", ...)

# Fashion-MNIST
train_model(..., dataset_name="fashion_mnist", ...)
```

---

## Understanding the Logs

### metrics.json Structure
```json
{
  "metrics": [
    {
      "epoch": 0,
      "train_loss": 2.3041,
      "val_loss": 2.2846,
      "train_acc": 10.02,
      "val_acc": 10.15
    },
    ...
  ]
}
```

### findings.json Structure
```json
{
  "findings": [
    {
      "type": "dead_neurons",
      "layer": "features.0",
      "dead_count": 0,
      "percentage": 0.0
    },
    {
      "type": "overfitting_detected",
      "epoch": 5,
      "gap": 0.234
    }
  ]
}
```

---

## Interpreting Results

### Good Indicators
- ✅ Validation loss decreasing steadily
- ✅ No dead neurons (0%)
- ✅ Training/validation gap < 0.1
- ✅ Accuracy >80% on CIFAR-10

### Warning Signs
- ⚠️ Validation loss plateaus early
- ⚠️ >10% dead neurons
- ⚠️ Large train/val gap (overfitting)
- ⚠️ Accuracy <50% (underfitting)

### Overfitting vs Underfitting

```
UNDERFITTING (too simple):
Train Loss: 2.5 | Val Loss: 2.4 | Acc: 20%
→ Increase capacity, train longer, check data

BALANCED (good):
Train Loss: 0.3 | Val Loss: 0.4 | Acc: 95%
→ Ready to deploy

OVERFITTING (too complex):
Train Loss: 0.1 | Val Loss: 1.5 | Acc: 98% train, 60% val
→ Add dropout, L2 regularization, more data
```

---

## Comparing Experiments

### Generate Comparison Report

After all 12 experiments complete:

```bash
python src/visualize_results.py
```

This creates:
1. **loss_comparison.png**
   - Final losses bar chart
   - Best 3 training curves
   - Train/val gap visualization
   - Final accuracy comparison

2. **technique_analysis.png**
   - Technique effectiveness ranking
   - Best vs average performance
   - Experiment count per technique

3. **RESULTS_SUMMARY.txt**
   - Ranked results
   - Key findings
   - Recommendations

---

## Advanced: Custom Experiments

### Add New Technique

Edit `run_real_experiments.py`:

```python
experiments.append({
    "name": "exp13_custom",
    "description": "My custom technique",
    "config": {
        'conv_channels': [64, 128, 256],
        'dense_layers': [512, 256],
        'dropout_rate': 0.4,
        'use_batch_norm': True,
        'use_separable': True,
        'l2_reg': 0.00005,
    },
    "batch_size": 48,
    "optimizer": "adamw",
    "scheduler": "cosine",
    "model_type": "standard",
    "epochs": 20,
})
```

Then run:
```bash
python run_real_experiments.py
```

### Custom Architecture

```python
from src.optimized_model import ImageClassifier

custom_model = ImageClassifier(
    input_channels=3,
    num_classes=10,
    architecture={
        'conv_channels': [128, 256, 512],  # Custom depths
        'dense_layers': [1024, 512, 256],  # Custom widths
    },
    dropout_rate=0.5,
    use_batch_norm=True,
    use_separable=False,
    l2_reg=0.0001,
)
```

---

## Troubleshooting

### Out of Memory
```python
# Reduce batch size
batch_size=32  # Instead of 128
```

### Slow Training
```python
# Use lighter model
model_type="lightweight"
# Or reduce epochs
num_epochs=10
```

### CIFAR-10 Won't Download
```python
# Manual download
import torchvision
torchvision.datasets.CIFAR10(root='data', train=True, download=True)
```

### GPU Not Detected
```bash
# Check PyTorch installation
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall with GPU support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Next Steps After Experiments

### 1. Analyze Results
```bash
python src/visualize_results.py
```

### 2. Select Best Model
- Check `logs/all_results.json` for rankings
- Review technique effectiveness
- Choose based on your constraints (speed/accuracy/size)

### 3. Fine-tune Winner
- Use best experiment's config
- Train longer (50+ epochs)
- Adjust learning rate
- Use data augmentation

### 4. Deploy
- Save best model: `torch.save(model.state_dict(), 'best.pth')`
- Optimize for inference
- Test on real data

---

## Expected Results on CIFAR-10

### Typical Accuracy by Technique

| Technique | Accuracy |
|-----------|----------|
| Baseline | 60-65% |
| + Dropout | 70-75% |
| + Batch Norm | 75-80% |
| + BN + Dropout | 78-85% |
| + L2 Reg | 75-82% |
| Larger Network | 80-88% |
| Smaller Network | 50-60% |
| Separable Conv | 75-82% |
| Large Batch | 70-76% |
| Small Batch | 75-85% |
| Lightweight(0.5) | 70-78% |
| Ultra-Light(0.25) | 50-65% |

*Note: Exact values depend on initialization, random seed, learning rate*

---

## Documentation Files

- **TECHNIQUES_GUIDE.md** - Detailed explanation of all 12 techniques
- **ARCHITECTURE_FLOW.md** - Previous synthetic data experiments
- **DATA_EXPLANATION.md** - How to use real vs synthetic data
- **This file** - Setup and experiment guide

---

## Questions & Tips

### Q: Why 12 experiments?
A: Covers all major techniques:
- 1 Baseline (control)
- 4 Regularization variants (dropout, batch norm, L2)
- 2 Capacity variants (larger, smaller)
- 1 Optimization technique (separable conv)
- 2 Batch size variants
- 2 Mobile optimizations

### Q: Can I run just a few?
A: Yes, edit `run_real_experiments.py` to run subset:
```python
experiments = experiments[0:3]  # Only run first 3
```

### Q: Should I use GPU?
A: Strongly recommended!
- GPU: 2 hours
- CPU: 12 hours
- 6x speedup

### Q: Can I stop and resume?
A: Each experiment saves independently in `logs/`, so you can safely stop and restart.

---

Good luck with your 12 real-world experiments! 🚀
