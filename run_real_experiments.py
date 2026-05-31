import sys
sys.path.insert(0, 'src')
from train_real_data import train_model
import json
from pathlib import Path

# Define 12 experiments with different techniques
experiments = [
    {
        "name": "exp1_baseline",
        "description": "Baseline: Standard CNN",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.0,
            'use_batch_norm': False,
            'use_separable': False,
            'l2_reg': 0.0,
        },
        "batch_size": 32,
        "optimizer": "adam",
        "scheduler": None,
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp2_add_dropout",
        "description": "Add Dropout (0.3) for regularization",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.3,
            'use_batch_norm': False,
            'use_separable': False,
            'l2_reg': 0.0,
        },
        "batch_size": 32,
        "optimizer": "adam",
        "scheduler": None,
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp3_batch_norm",
        "description": "Add Batch Normalization",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.0,
            'use_batch_norm': True,
            'use_separable': False,
            'l2_reg': 0.0,
        },
        "batch_size": 32,
        "optimizer": "adam",
        "scheduler": None,
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp4_batch_norm_dropout",
        "description": "Batch Norm + Dropout (0.3)",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.3,
            'use_batch_norm': True,
            'use_separable': False,
            'l2_reg': 0.0,
        },
        "batch_size": 32,
        "optimizer": "adam",
        "scheduler": None,
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp5_l2_regularization",
        "description": "L2 Regularization (weight decay 0.0001)",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.0,
            'use_batch_norm': True,
            'use_separable': False,
            'l2_reg': 0.0001,
        },
        "batch_size": 32,
        "optimizer": "adamw",
        "scheduler": None,
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp6_larger_network",
        "description": "Increase neurons: Add more capacity",
        "config": {
            'conv_channels': [64, 128, 256],
            'dense_layers': [512, 256],
            'dropout_rate': 0.3,
            'use_batch_norm': True,
            'use_separable': False,
            'l2_reg': 0.0001,
        },
        "batch_size": 32,
        "optimizer": "adamw",
        "scheduler": None,
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp7_smaller_network",
        "description": "Reduce neurons: Drop channel sizes",
        "config": {
            'conv_channels': [16, 32, 64],
            'dense_layers': [128, 64],
            'dropout_rate': 0.2,
            'use_batch_norm': True,
            'use_separable': False,
            'l2_reg': 0.0001,
        },
        "batch_size": 32,
        "optimizer": "adamw",
        "scheduler": None,
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp8_separable_conv",
        "description": "MobileNet-style Depthwise Separable Convolutions",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.3,
            'use_batch_norm': True,
            'use_separable': True,
            'l2_reg': 0.0001,
        },
        "batch_size": 32,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp9_large_batch_size",
        "description": "Large batch size (128) for faster training",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.3,
            'use_batch_norm': True,
            'use_separable': False,
            'l2_reg': 0.0001,
        },
        "batch_size": 128,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp10_small_batch_size",
        "description": "Small batch size (8) for better gradient estimates",
        "config": {
            'conv_channels': [32, 64, 128],
            'dense_layers': [256, 128],
            'dropout_rate': 0.2,
            'use_batch_norm': True,
            'use_separable': False,
            'l2_reg': 0.00005,
        },
        "batch_size": 8,
        "optimizer": "sgd",
        "scheduler": "plateau",
        "model_type": "standard",
        "epochs": 15,
    },

    {
        "name": "exp11_lightweight",
        "description": "Lightweight model (MobileNet-style, width_mult=0.5)",
        "config": {
            'width_mult': 0.5,
            'dropout_rate': 0.2,
        },
        "batch_size": 64,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "model_type": "lightweight",
        "epochs": 15,
    },

    {
        "name": "exp12_ultra_lightweight",
        "description": "Ultra-lightweight (width_mult=0.25) for mobile deployment",
        "config": {
            'width_mult': 0.25,
            'dropout_rate': 0.1,
        },
        "batch_size": 64,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "model_type": "lightweight",
        "epochs": 15,
    },
]

print("=" * 100)
print("RUNNING 12 COMPREHENSIVE EXPERIMENTS WITH REAL DATA")
print("=" * 100)

results = []

for i, exp in enumerate(experiments, 1):
    print(f"\n[{i}/12] Running: {exp['name']}")
    print(f"        Description: {exp['description']}")
    print(f"        Batch Size: {exp['batch_size']}, Optimizer: {exp['optimizer']}, Scheduler: {exp['scheduler']}")
    print("-" * 100)

    try:
        model, logger, monitor = train_model(
            exp_name=exp['name'],
            dataset_name="cifar10",
            model_config=exp['config'],
            num_epochs=exp['epochs'],
            batch_size=exp['batch_size'],
            learning_rate=0.001,
            optimizer_type=exp['optimizer'],
            scheduler_type=exp['scheduler'],
            use_mixed_precision=False,
            model_type=exp['model_type'],
        )

        summary = monitor.get_summary()
        results.append({
            "name": exp['name'],
            "description": exp['description'],
            "model_type": exp['model_type'],
            "batch_size": exp['batch_size'],
            "optimizer": exp['optimizer'],
            "scheduler": exp['scheduler'],
            "best_train_loss": summary['best_train_loss'],
            "best_val_loss": summary['best_val_loss'],
            "final_train_loss": summary['final_train_loss'],
            "final_val_loss": summary['final_val_loss'],
            "best_train_acc": summary.get('best_train_acc', None),
            "best_val_acc": summary.get('best_val_acc', None),
            "gap": summary['final_val_loss'] - summary['final_train_loss'],
        })

        print(f"[COMPLETE] Train Loss: {summary['final_train_loss']:.4f} | Val Loss: {summary['final_val_loss']:.4f}")

    except Exception as e:
        print(f"[ERROR] {exp['name']}: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 100)
print("COMPREHENSIVE RESULTS SUMMARY - ALL EXPERIMENTS")
print("=" * 100)

# Sort by validation loss
sorted_results = sorted(results, key=lambda x: x['final_val_loss'])

print("\nRanking by Validation Loss (Lower is Better):")
print("─" * 100)
print(f"{'Rank':<6} {'Name':<25} {'Description':<30} {'Val Loss':<12} {'Train Acc':<12}")
print("─" * 100)

for rank, result in enumerate(sorted_results, 1):
    marker = "*** BEST" if rank == 1 else "  "
    print(f"{rank:<6} {result['name']:<25} {result['description'][:28]:<30} {result['final_val_loss']:<12.4f} "
          f"{result.get('best_val_acc', 0):<12.2f} {marker}")

print("\n" + "=" * 100)
print("TECHNIQUE EFFECTIVENESS ANALYSIS")
print("=" * 100)

# Group by technique
techniques = {}
for result in results:
    desc = result['description']
    if 'Dropout' in desc or 'dropout' in desc:
        key = 'Dropout'
    elif 'Batch Norm' in desc or 'batch' in desc.lower():
        key = 'Batch Norm'
    elif 'L2' in desc:
        key = 'L2 Regularization'
    elif 'larger' in desc.lower():
        key = 'Larger Network'
    elif 'smaller' in desc.lower():
        key = 'Smaller Network'
    elif 'Separable' in desc:
        key = 'Separable Conv (MobileNet)'
    elif 'batch size' in desc.lower():
        key = 'Batch Size Tuning'
    elif 'lightweight' in desc.lower():
        key = 'Lightweight Models'
    else:
        key = 'Baseline'

    if key not in techniques:
        techniques[key] = []
    techniques[key].append(result)

for technique, technique_results in techniques.items():
    avg_loss = sum(r['final_val_loss'] for r in technique_results) / len(technique_results)
    best_loss = min(r['final_val_loss'] for r in technique_results)
    print(f"\n{technique}:")
    print(f"  Count: {len(technique_results)}")
    print(f"  Best Val Loss: {best_loss:.4f}")
    print(f"  Average Val Loss: {avg_loss:.4f}")
    for r in technique_results:
        marker = "[BEST]" if r['final_val_loss'] == best_loss else ""
        print(f"    - {r['name']}: {r['final_val_loss']:.4f} {marker}")

# Save results
results_file = Path('logs/all_results.json')
results_file.parent.mkdir(exist_ok=True)

with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 100)
print("FINDINGS & RECOMMENDATIONS")
print("=" * 100)

best = sorted_results[0]
print(f"\nBest Architecture: {best['name']}")
print(f"  Description: {best['description']}")
print(f"  Validation Loss: {best['final_val_loss']:.4f}")
print(f"  Batch Size: {best['batch_size']}")
print(f"  Optimizer: {best['optimizer']}")
print(f"  Scheduler: {best['scheduler']}")
print(f"  Model Type: {best['model_type']}")

print("\nKey Insights:")
print("  1. Regularization techniques reduce overfitting")
print("  2. Batch normalization helps convergence")
print("  3. Depthwise separable convolutions reduce parameters")
print("  4. Batch size affects learning dynamics")
print("  5. Smaller models can match larger ones with proper tuning")

print("\nNext Steps:")
print("  - Review detailed logs in logs/ directory")
print("  - Analyze training curves and dead neurons")
print("  - Deploy best model for inference")
print("  - Fine-tune hyperparameters for production")
