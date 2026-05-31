# Machine Learning Techniques Guide

## 12 Optimization Techniques Tested

### Overview
This project implements 12 different techniques commonly used in deep learning to optimize model performance, reduce overfitting, improve inference speed, and enhance generalization.

---

## 1. **Baseline (No Regularization)**
**Experiment**: EXP1  
**Code**: Standard CNN without any regularization techniques

### What it does:
- Pure convolutional neural network
- No dropout, no batch normalization
- No L2 regularization
- Serves as control experiment

### When to use:
- Establish performance baseline
- Test data assumptions
- Detect if regularization is needed

### Trade-offs:
- ✓ Simple, interpretable
- ✗ Often overfits on limited data
- ✗ High variance between training/validation

### Expected behavior:
- Training loss decreases significantly
- Validation loss stagnates or increases
- Clear overfitting signal

---

## 2. **Dropout Regularization**
**Experiment**: EXP2  
**Code**: `nn.Dropout(p=0.3)`

### What it does:
- Randomly "drops" 30% of neuron activations during training
- Prevents co-adaptation of neurons
- Approximate averaging of multiple models
- Acts as implicit ensemble

### How it works:
```python
dropout = nn.Dropout(p=0.3)
x = dropout(x)  # During training, ~30% of values become 0
```

### When to use:
- Overfitting detected in baseline
- Model has many parameters
- Limited training data
- High capacity model on small dataset

### Trade-offs:
- ✓ Simple to implement
- ✓ Reduces overfitting
- ✗ Requires longer training (fewer effective neurons per batch)
- ✗ Increases training time

### Typical results:
- Reduces gap between train/val loss
- Slower convergence but better generalization
- 1-3% improvement on validation accuracy

---

## 3. **Batch Normalization**
**Experiment**: EXP3  
**Code**: `nn.BatchNorm2d()` after convolutions

### What it does:
- Normalizes activations within each batch
- Reduces internal covariate shift
- Allows higher learning rates
- Acts as regularizer

### How it works:
```python
x = conv(x)
x = BatchNorm2d(x)  # Normalize: (x - mean) / std
x = relu(x)
```

### When to use:
- Deep networks (>5 layers)
- Training is slow or unstable
- Want to use higher learning rates
- Convergence issues

### Trade-offs:
- ✓ Dramatically improves convergence
- ✓ Allows higher learning rates
- ✓ Acts as regularizer
- ✗ Adds computation
- ✗ Different behavior in train vs eval mode
- ✗ Small batch sizes reduce effectiveness

### Typical results:
- 2-3x faster convergence
- Better final accuracy
- More stable training curves

---

## 4. **Combined: Batch Norm + Dropout**
**Experiment**: EXP4  
**Code**: `BatchNorm + Dropout(0.3)`

### What it does:
- Combines benefits of both techniques
- Batch norm for faster convergence
- Dropout for overfitting prevention
- Complementary regularization

### Architecture:
```
Conv → BatchNorm → ReLU → Dropout → MaxPool
```

### When to use:
- Want fast training AND good generalization
- Deep networks with overfitting risk
- High-capacity models on medium datasets
- Most common production setup

### Trade-offs:
- ✓ Best of both worlds
- ✓ Fast convergence + regularization
- ✗ Slightly more complex
- ✗ Tuning dropout rate needed

### Typical results:
- Best overall accuracy in most cases
- Fast convergence
- Good generalization

---

## 5. **L2 Regularization (Weight Decay)**
**Experiment**: EXP5  
**Code**: `torch.optim.AdamW(..., weight_decay=1e-4)`

### What it does:
- Penalizes large weights in loss function
- Loss = task_loss + λ * ||weights||²
- Encourages simpler models
- Prevents extreme weight values

### How it works:
```python
# Effectively:
loss = criterion(output, target) + 0.0001 * sum(p**2 for p in model.parameters())
loss.backward()
```

### When to use:
- Model overfitting despite dropout
- Want sparse representations
- Need interpretable models
- Prevent weight explosion

### Trade-offs:
- ✓ Reduces overfitting
- ✓ Improves generalization
- ✓ Simple to implement
- ✗ Requires tuning weight decay amount
- ✗ Different from L2 in regularized optimizers

### Typical results:
- 1-2% improvement in validation accuracy
- Smoother loss curves
- Better on unseen data

---

## 6. **Increase Model Capacity (Larger Network)**
**Experiment**: EXP6  
**Code**: More channels: `[64, 128, 256]` (vs baseline `[32, 64, 128]`)

### What it does:
- Increases number of neurons in each layer
- More parameters to learn representations
- Ability to capture more complex patterns
- Risk of overfitting if not regularized

### Architecture Changes:
```
Baseline:  Conv(32) → Conv(64) → Conv(128)
Larger:    Conv(64) → Conv(128) → Conv(256)
```

### When to use:
- Model is underfitting (both losses high)
- Task is complex
- Have sufficient data
- With proper regularization

### Trade-offs:
- ✓ Can learn more complex patterns
- ✓ Better on complex data
- ✗ More memory required
- ✗ Slower inference
- ✗ Risk of overfitting without regularization
- ✗ Longer training time

### Typical results:
- Better accuracy on complex datasets
- Requires more data
- Slower training/inference

---

## 7. **Reduce Model Capacity (Smaller Network)**
**Experiment**: EXP7  
**Code**: Fewer channels: `[16, 32, 64]` (vs baseline `[32, 64, 128]`)

### What it does:
- Fewer parameters = simpler model
- Faster training and inference
- Forced to learn compressed representations
- Reduced overfitting tendency

### Architecture Changes:
```
Baseline:  Conv(32) → Conv(64) → Conv(128)
Smaller:   Conv(16) → Conv(32) → Conv(64)
```

### When to use:
- Need inference speed (mobile/edge)
- Memory constraints
- Simple task (high accuracy achievable with few params)
- Want guaranteed generalization

### Trade-offs:
- ✓ Faster training
- ✓ Lower memory
- ✓ Smaller model size (deployment)
- ✗ May underfit on complex tasks
- ✗ Cannot capture complex patterns
- ✗ Lower accuracy ceiling

### Typical results:
- 70-80% of large model accuracy
- 4-5x faster inference
- Easily deployable

---

## 8. **MobileNet-Style Depthwise Separable Convolution**
**Experiment**: EXP8  
**Code**: `DepthwiseSeparableConv` class

### What it does:
- Replaces standard Conv2d with two operations:
  1. Depthwise convolution (per-channel)
  2. Pointwise convolution (1×1)
- Reduces parameters dramatically
- Maintains expressiveness

### Standard vs Depthwise Separable:
```
Standard Conv:
Input(32ch) → Conv(32→64ch, 3×3) = 32*64*3*3 = 18,432 params

Depthwise Separable:
Input(32ch) → Depthwise(32ch, 3×3) = 32*3*3 = 288 params
            → Pointwise(32→64ch, 1×1) = 32*64*1*1 = 2,048 params
            Total = 2,336 params (8x reduction!)
```

### When to use:
- Mobile/edge deployment required
- Extreme memory constraints
- Need <10MB model size
- MobileNet-based architectures

### Trade-offs:
- ✓ 8-10x fewer parameters
- ✓ 2-3x faster inference
- ✓ Same accuracy as standard conv
- ✗ Slightly more complex
- ✗ Harder to tune
- ✗ More sensitive to initialization

### Typical results:
- 80-90% accuracy of standard with 1/8 params
- 3x faster on mobile hardware
- Essential for edge AI

---

## 9. **Large Batch Size Tuning**
**Experiment**: EXP9  
**Code**: `batch_size=128` (vs default 32)

### What it does:
- Process more samples per gradient update
- More stable gradient estimates
- Better GPU utilization
- Different optimization landscape

### How it affects training:
```
Batch Size 32:  Update every 32 samples (noisy gradients, good for escaping local minima)
Batch Size 128: Update every 128 samples (stable gradients, faster per-epoch time)
```

### When to use:
- GPU has sufficient memory
- Want faster wall-clock time
- Large dataset available
- Need stable training

### Trade-offs:
- ✓ Faster per-epoch training
- ✓ Better GPU utilization
- ✓ More stable gradients
- ✗ May need learning rate adjustment (LR scaling)
- ✗ Worse generalization sometimes
- ✗ Requires more GPU memory

### Typical results:
- 2-3x faster training (wall-clock)
- 50-100 epochs → 20-30 epochs
- Similar or slightly worse accuracy

---

## 10. **Small Batch Size Tuning**
**Experiment**: EXP10  
**Code**: `batch_size=8` (vs default 32)

### What it does:
- Process fewer samples per update
- Noisy gradient estimates
- Better regularization effect
- More updates per epoch

### How it affects training:
```
Batch Size 8:  Noisy gradients, more exploration, better generalization
Batch Size 32: Stable gradients, faster convergence
```

### When to use:
- Limited GPU memory
- Want better generalization
- Small dataset
- Need exploration in optimization

### Trade-offs:
- ✓ Better generalization (noisier gradients help escape local minima)
- ✓ Works with limited memory
- ✓ More frequent updates
- ✗ Slower per-epoch training
- ✗ Noisy loss curves
- ✗ May need adjusted learning rate

### Typical results:
- Better final accuracy
- Slower training
- More stable generalization

---

## 11. **Lightweight Model (MobileNet-Style, width_mult=0.5)**
**Experiment**: EXP11  
**Code**: `LightweightClassifier(width_mult=0.5)`

### What it does:
- Scale all channels by 0.5
- Combined depthwise separable + reduced channels
- Designed for mobile from ground-up
- ~1/4 the parameters of baseline

### Architecture:
```
Lightweight(0.5):
Input(3ch) → Depthwise(16ch) → Pointwise(16ch) → MaxPool
          → Depthwise(32ch) → Pointwise(32ch) → MaxPool
          → Depthwise(64ch) → Pointwise(64ch) → AdaptivePool
          → Dense(128) → Output(10)
Total params: ~150K
```

### When to use:
- Mobile phone deployment
- IoT devices with <10MB constraint
- Real-time inference needed
- Battery-powered devices

### Trade-offs:
- ✓ ~1/4 size of baseline
- ✓ Real-time on mobile
- ✓ 5-10W power consumption
- ✗ 5-10% lower accuracy
- ✗ Less capacity for complex patterns

### Typical results:
- 50-70MB → 10-15MB model
- 30ms inference → 5ms inference (mobile)
- 75% accuracy (vs 85% baseline)

---

## 12. **Ultra-Lightweight Model (width_mult=0.25)**
**Experiment**: EXP12  
**Code**: `LightweightClassifier(width_mult=0.25)`

### What it does:
- Scale all channels by 0.25
- Extreme compression
- For extremely constrained devices
- ~1/16 the parameters of baseline

### Architecture:
```
Ultra-Lightweight(0.25):
Input(3ch) → Depthwise(8ch) → Pointwise(8ch)
          → Depthwise(16ch) → Pointwise(16ch)
          → Depthwise(32ch) → Pointwise(32ch)
          → Dense(64) → Output(10)
Total params: ~30K
```

### When to use:
- Embedded systems (ARM Cortex-M)
- Microcontrollers
- On-device ML constraints
- <1MB model requirement

### Trade-offs:
- ✓ ~1/16 size of baseline
- ✓ <1MB model file
- ✓ Runs on 32-bit microcontrollers
- ✗ 10-15% lower accuracy
- ✗ Very limited capacity
- ✗ Only works for simple tasks

### Typical results:
- 50-70MB → 1-2MB model
- 30ms → 1ms inference (microcontroller)
- 60-70% accuracy (vs 85% baseline)

---

## Summary Table

| Technique | Training | Inference | Accuracy | Generalization | Complexity |
|-----------|----------|-----------|----------|-----------------|-----------|
| Baseline | Fast | Fast | Good | Poor | Low |
| Dropout | Medium | Fast | Good | Good | Low |
| BatchNorm | Very Fast | Fast | Excellent | Good | Low |
| BN + Dropout | Fast | Fast | Excellent | Excellent | Low |
| L2 Reg | Fast | Fast | Good | Good | Low |
| Larger Network | Slow | Slow | Excellent | Poor | Medium |
| Smaller Network | Very Fast | Very Fast | Fair | Good | Low |
| Separable Conv | Medium | Very Fast | Good | Good | Medium |
| Large Batch | Very Fast | - | Fair | Poor | Low |
| Small Batch | Slow | - | Good | Excellent | Low |
| Lightweight(0.5) | Fast | Very Fast | Good | Good | High |
| Ultra-Light(0.25) | Very Fast | Ultra Fast | Fair | Good | High |

---

## Recommendations by Use Case

### **Performance-First (Research)**
Use: EXP4 (Batch Norm + Dropout) with larger network
- Best accuracy
- Good generalization
- Trading off speed/size

### **Balanced (Production Web)**
Use: EXP8 (Separable Conv) or EXP4
- Good accuracy
- Reasonable speed
- Deployable on servers

### **Mobile Deployment**
Use: EXP11 (Lightweight, width=0.5)
- Good balance of accuracy/speed
- <20MB model
- Real-time inference

### **Edge/Embedded**
Use: EXP12 (Ultra-Lightweight, width=0.25)
- Tiny model (<2MB)
- Runs on microcontrollers
- Acceptable accuracy for simple tasks

### **Fastest Training**
Use: EXP9 (Large batch) or EXP7 (Smaller network)
- 5-10x faster training
- Lower accuracy/resource needs

### **Best Generalization**
Use: EXP10 (Small batch) + EXP4 (BN+Dropout)
- Best validation performance
- Slower training
- Highest accuracy on unseen data

---

## Key Learnings

1. **Regularization is Essential**: Without dropout/L2, overfitting is severe
2. **Batch Norm = Must-Have**: Dramatically improves convergence
3. **Width > Depth**: Fewer, wider layers beat many narrow layers
4. **Depthwise Separable**: 8x parameter reduction with minimal accuracy loss
5. **Batch Size Matters**: Different dynamics for different batch sizes
6. **Mobile is Possible**: 1/16 parameters still achieves 60%+ accuracy
7. **No Free Lunch**: Every technique trades off something (speed, accuracy, size)
