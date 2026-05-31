import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from train import train_model

experiments = [
    {
        "name": "exp1_baseline_large",
        "config": {
            "backbone": [512, 1024, 2048],
            "neck": [1024, 512],
            "head": [256, 128],
        },
        "reason": "Start huge - baseline with many neurons",
        "epochs": 5,
    },
    {
        "name": "exp2_reduce_capacity",
        "config": {
            "backbone": [256, 512],
            "neck": [256],
            "head": [128],
        },
        "reason": "Reduce capacity by 75% (underfitting detected in baseline)",
        "epochs": 5,
    },
    {
        "name": "exp3_add_depth",
        "config": {
            "backbone": [128, 256, 512, 256],
            "neck": [256],
            "head": [128],
        },
        "reason": "Keep similar capacity but add more layers (depth over width)",
        "epochs": 5,
    },
    {
        "name": "exp4_wider_fewer_layers",
        "config": {
            "backbone": [1024, 1024],
            "neck": [512],
            "head": [256],
        },
        "reason": "Fewer layers but wider (2 layers instead of 3)",
        "epochs": 5,
    },
    {
        "name": "exp5_balanced",
        "config": {
            "backbone": [256, 512, 1024],
            "neck": [512],
            "head": [128],
        },
        "reason": "Balanced architecture - moderate capacity with depth",
        "epochs": 5,
    },
]

print("=" * 80)
print("RUNNING EXPERIMENT SERIES")
print("=" * 80)

results = []

for i, exp in enumerate(experiments, 1):
    print(f"\n[{i}/{len(experiments)}] Running: {exp['name']}")
    print(f"    Reason: {exp['reason']}")
    print(f"    Config: B{exp['config']['backbone']} | N{exp['config']['neck']} | H{exp['config']['head']}")
    print("-" * 80)

    try:
        model, logger, monitor = train_model(
            exp_name=exp["name"],
            architecture_config=exp["config"],
            num_epochs=exp["epochs"],
            batch_size=32,
        )

        summary = monitor.get_summary()
        results.append({
            "name": exp["name"],
            "config": exp["config"],
            "reason": exp["reason"],
            "best_train_loss": summary["best_train_loss"],
            "best_val_loss": summary["best_val_loss"],
            "final_train_loss": summary["final_train_loss"],
            "final_val_loss": summary["final_val_loss"],
            "gap": summary["final_val_loss"] - summary["final_train_loss"],
        })

        print(f"[COMPLETE] Train: {summary['final_train_loss']:.4f} | Val: {summary['final_val_loss']:.4f}")

    except Exception as e:
        print(f"[ERROR] {exp['name']}: {e}")

print("\n" + "=" * 80)
print("EXPERIMENT RESULTS SUMMARY")
print("=" * 80)

for result in results:
    print(f"\n{result['name']}:")
    print(f"  Config: B{result['config']['backbone']} | N{result['config']['neck']} | H{result['config']['head']}")
    print(f"  Final Loss: Train={result['final_train_loss']:.4f} Val={result['final_val_loss']:.4f} (Gap={result['gap']:.4f})")

# Find best
if results:
    best = min(results, key=lambda x: x["final_val_loss"])
    print(f"\nBEST ARCHITECTURE: {best['name']}")
    print(f"  Val Loss: {best['final_val_loss']:.4f}")
    print(f"  Config: {best['config']}")
