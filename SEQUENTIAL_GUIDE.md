# Sequential Trial-and-Error Experiments Guide

## What This Does

Instead of running all 12 experiments at once, this lets you:
1. **Run one experiment**
2. **See results immediately**
3. **Analyze what you learned**
4. **Decide next experiment based on findings**
5. **Repeat iteratively**

This is **real learning** - you're doing trial-and-error, not just batch processing.

---

## Quick Start

### Start Sequential Experiments
```bash
cd E:\New folder (2)\dl_sem6_project
python sequential_experiments.py
```

You'll see a menu:
```
1.  EXP1: BASELINE (Control)
2.  EXP2: ADD DROPOUT
3.  EXP3: BATCH NORMALIZATION
... (and 9 more)
13. View Results (all completed experiments)
14. Generate Visualizations
15. Exit
```

### Run Your First Experiment
1. Enter `1` to run **Baseline** (control group)
2. Wait for it to complete (~10-15 minutes per experiment)
3. See results printed immediately
4. Analyze what happened

---

## The Learning Cycle

### Cycle 1: Baseline (EXP1)
```
Run EXP1: BASELINE
  ↓
See Results: ~60% accuracy, overfitting detected
  ↓
Learn: Model is too large or learning rate is high
  ↓
Decide: Try regularization next
```

### Cycle 2: Try Dropout (EXP2)
```
Run EXP2: ADD DROPOUT
  ↓
See Results: 72% accuracy, better generalization
  ↓
Learn: Dropout helps! Overfitting reduced.
  ↓
Decide: Should we add batch norm too?
```

### Cycle 3: Try Both (EXP4)
```
Run EXP4: BATCH NORM + DROPOUT
  ↓
See Results: 82% accuracy, stable training
  ↓
Learn: Combined techniques work best
  ↓
Decide: Now test capacity/batch size variations
```

---

## Reading Experiment Results

After each experiment, you'll see:

```
================================================================================
RESULTS:
================================================================================
Best Train Loss:     0.3421
Best Val Loss:       0.4125
Final Train Loss:    0.3850
Final Val Loss:      0.4200
Gap (Val - Train):   0.0350

Status: ✓ BALANCED - Good generalization
================================================================================
```

### What To Look For

| Metric | Good | Warning | Bad |
|--------|------|---------|-----|
| **Val Loss** | < 0.5 | 0.5-1.0 | > 1.0 |
| **Accuracy** | > 75% | 60-75% | < 60% |
| **Gap** | < 0.1 | 0.1-0.3 | > 0.3 |
| **Status** | BALANCED | - | OVERFITTING |

### Interpretation Guide

```
Status: ⚠️  OVERFITTING
→ Val loss much higher than train loss
→ Next: Try more dropout or regularization
→ Or: More data, smaller model

Status: ⚠️  UNDERFITTING  
→ Both losses high and similar
→ Next: Larger model, more epochs
→ Or: Check if data is correct

Status: ✓ BALANCED
→ Train and val loss close, both decreasing
→ Next: Fine-tune parameters or try variations
```

---

## Suggested Experiment Sequence for Learning

### Phase 1: Understand Baseline (1-2 hours)
```
1. Run EXP1: BASELINE
   → Establish behavior with no regularization
   
2. Run EXP2: ADD DROPOUT
   → See if dropout helps
   
3. Run EXP3: BATCH NORM
   → See if batch norm speeds convergence
   
4. Run EXP4: BATCH NORM + DROPOUT
   → Combine both
```

**Decision Point**: Which regularization works best?

### Phase 2: Explore Capacity (1-2 hours)
```
5. Run EXP6: LARGER NETWORK (if underfitting)
   OR EXP7: SMALLER NETWORK (if memory limited)
   
→ Compare capacity trade-offs
```

### Phase 3: Optimize for Deployment (1 hour)
```
6. Run EXP8: SEPARABLE CONV (if size matters)
   OR EXP9/10: BATCH SIZE (if speed matters)
   
7. Run EXP11: LIGHTWEIGHT (if mobile target)
   OR EXP12: ULTRA-LIGHTWEIGHT (if embedded)
```

---

## Using the "View Results" Option

After running a few experiments, you can check progress:

```
13. View Results (all completed experiments)
```

Shows:
```
================================================================================
COMPLETED EXPERIMENTS (Sorted by Validation Loss)
================================================================================

Rank  Experiment                    Val Loss      Train Acc     Val Acc
────────────────────────────────────────────────────────────────────────
1     exp4_batch_norm_dropout      0.4125        82.3%         81.8%  ⭐ BEST
2     exp3_batch_norm              0.4456        79.1%         78.5%
3     exp5_l2_regularization       0.4521        80.2%         79.8%
4     exp2_add_dropout             0.4623        71.5%         70.8%
5     exp1_baseline                0.5234        65.3%         60.1%

Total Completed: 5/12

📊 Best So Far: exp4_batch_norm_dropout
   Val Loss: 0.4125 | Train Acc: 82.3% | Val Acc: 81.8%
```

---

## Questions to Ask After Each Experiment

After running an experiment, ask yourself:

1. **Did this help?**
   - Is validation loss lower than previous?
   - Is accuracy higher?

2. **What changed?**
   - Is overfitting better/worse?
   - Did training speed improve?

3. **What's the trade-off?**
   - More accuracy but slower training?
   - Fewer parameters but less accuracy?

4. **What should I try next?**
   - Double down on what worked?
   - Try something different?
   - Combine multiple techniques?

---

## Example: Real Trial-and-Error Session

```
USER INPUT: 1
→ Run EXP1: BASELINE

Results:
  Val Loss: 0.6234
  Accuracy: 65%
  Status: ⚠️  UNDERFITTING (high loss) + ⚠️  OVERFITTING (gap > 0.3)

Analysis: Model is struggling. Need regularization + maybe larger capacity.

---

USER INPUT: 2
→ Run EXP2: ADD DROPOUT

Results:
  Val Loss: 0.5123
  Accuracy: 71%
  Status: ✓ BALANCED

Analysis: Dropout helped! Gap reduced, accuracy up 6%.

---

USER INPUT: 3
→ Run EXP3: BATCH NORM

Results:
  Val Loss: 0.4856
  Accuracy: 78%
  Status: ✓ BALANCED

Analysis: Batch norm even better! Training is now stable.

---

USER INPUT: 4
→ Run EXP4: BATCH NORM + DROPOUT

Results:
  Val Loss: 0.4125
  Accuracy: 82%
  Status: ✓ BALANCED

Analysis: WINNER! Combined regularization is best so far.

---

USER INPUT: 13
→ View Results

Shows EXP4 is best.

Conclusion: For this dataset, batch norm + dropout is optimal.
Next: Could try bigger model or different batch sizes.
```

---

## Menu Commands

```
1-12:  Run specific experiment
13:    View all completed results (ranked by validation loss)
14:    Generate visualization charts
15:    Exit
```

---

## How Long Each Takes

| Experiment | Type | Time |
|-----------|------|------|
| EXP1-7 | Standard CNN | ~10-15 min each |
| EXP8 | Separable Conv | ~8-12 min |
| EXP9 | Large Batch | ~5-8 min |
| EXP10 | Small Batch | ~15-20 min |
| EXP11-12 | Lightweight | ~5-8 min each |

**Total for all 12**: ~2-3 hours (running sequentially, one at a time)

---

## Tips for Trial-and-Error Learning

1. **Be methodical**: Change ONE thing at a time
2. **Take notes**: Write down what you learn from each
3. **Look for patterns**: Do similar changes always help?
4. **Don't skip**: Even failed experiments teach you something
5. **Use results**: Let findings guide your next choice
6. **Think like scientist**: Hypothesis → Test → Analyze → Next hypothesis

---

## After All Experiments

```
USER INPUT: 14
→ Generate Visualizations
```

Creates:
- `reports/loss_comparison.png` - All experiments compared
- `reports/technique_analysis.png` - Technique effectiveness
- `reports/RESULTS_SUMMARY.txt` - Full ranking and findings

---

## What You're Actually Doing

This is **real deep learning practice**:
- ✅ Understanding regularization techniques
- ✅ Analyzing training dynamics
- ✅ Making informed decisions
- ✅ Learning from experiments
- ✅ Building intuition about trade-offs

This beats running all 12 at once because you're **learning**, not just collecting data.

---

## Example Insights You'll Gain

After sequential experiments, you'll understand:

- "Dropout alone helps, but batch norm is more important"
- "Combined regularization is better than either alone"
- "Small batch size helps generalization but is slower"
- "Larger networks aren't always better"
- "For mobile, separable conv gives 8x compression"
- "Batch norm makes training 2-3x faster"

These insights are **YOUR insights**, not just statistics.

---

## Start Now

```bash
python sequential_experiments.py
```

Pick experiment 1 and see what happens!

Good luck with your trial-and-error learning! 🚀
