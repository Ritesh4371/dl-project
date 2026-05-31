import sys
import json
from pathlib import Path
sys.path.insert(0, 'src')

from train_real_data import train_model

# Define experiments with detailed descriptions
experiments_library = {
    "exp1_baseline": {
        "name": "EXP1: BASELINE (Control)",
        "description": "Standard CNN with NO regularization - establishes baseline behavior",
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
        "rationale": "Control group to understand baseline overfitting/underfitting behavior"
    },

    "exp2_add_dropout": {
        "name": "EXP2: ADD DROPOUT",
        "description": "Add Dropout(0.3) to prevent overfitting",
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
        "rationale": "Test if dropout regularization reduces overfitting from baseline"
    },

    "exp3_batch_norm": {
        "name": "EXP3: BATCH NORMALIZATION",
        "description": "Add Batch Normalization for faster convergence",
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
        "rationale": "Test batch norm's impact on convergence speed and stability"
    },

    "exp4_batch_norm_dropout": {
        "name": "EXP4: BATCH NORM + DROPOUT",
        "description": "Combine both regularization techniques",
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
        "rationale": "Test combined regularization - likely to be best so far"
    },

    "exp5_l2_regularization": {
        "name": "EXP5: L2 REGULARIZATION",
        "description": "Add weight decay (L2) regularization",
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
        "rationale": "Test L2 regularization's effect on weight magnitudes and generalization"
    },

    "exp6_larger_network": {
        "name": "EXP6: LARGER NETWORK",
        "description": "Increase capacity: [64,128,256] + [512,256]",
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
        "rationale": "Test if increased capacity improves accuracy (if baseline underfits)"
    },

    "exp7_smaller_network": {
        "name": "EXP7: SMALLER NETWORK",
        "description": "Reduce capacity: [16,32,64] + [128,64]",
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
        "rationale": "Test smaller models for speed vs accuracy trade-off"
    },

    "exp8_separable_conv": {
        "name": "EXP8: SEPARABLE CONVOLUTION",
        "description": "MobileNet-style depthwise separable convolutions",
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
        "rationale": "Test parameter-efficient separable convolutions (8x smaller)"
    },

    "exp9_large_batch_size": {
        "name": "EXP9: LARGE BATCH SIZE",
        "description": "Batch size 128 for GPU efficiency",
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
        "rationale": "Test large batch effects on convergence speed and stability"
    },

    "exp10_small_batch_size": {
        "name": "EXP10: SMALL BATCH SIZE",
        "description": "Batch size 8 for better generalization",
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
        "use_mixed_precision": True,
        "rationale": "Test small batch's effect on gradient noise and final accuracy"
    },

    "exp11_lightweight": {
        "name": "EXP11: LIGHTWEIGHT MODEL",
        "description": "Mobile-optimized (width_mult=0.5)",
        "config": {
            'width_mult': 0.5,
            'dropout_rate': 0.2,
        },
        "batch_size": 64,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "model_type": "lightweight",
        "epochs": 15,
        "rationale": "Test 1/4 parameter mobile architecture"
    },

    "exp12_ultra_lightweight": {
        "name": "EXP12: ULTRA-LIGHTWEIGHT",
        "description": "Extreme compression (width_mult=0.25)",
        "config": {
            'width_mult': 0.25,
            'dropout_rate': 0.1,
        },
        "batch_size": 64,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "model_type": "lightweight",
        "epochs": 15,
        "rationale": "Test 1/16 parameter embedded architecture"
    },
}

def show_menu():
    """Display all available experiments"""
    print("\n" + "="*80)
    print("SEQUENTIAL TRIAL-AND-ERROR EXPERIMENTS")
    print("="*80)
    print("\nAvailable Experiments:\n")

    exp_names = list(experiments_library.keys())
    for i, exp_key in enumerate(exp_names, 1):
        exp = experiments_library[exp_key]
        print(f"{i:2d}. {exp['name']}")
        print(f"    {exp['description']}")
        print(f"    Why: {exp['rationale']}\n")

    print(f"{len(exp_names)+1}. View Results (all completed experiments)")
    print(f"{len(exp_names)+2}. Generate Visualizations")
    print(f"{len(exp_names)+3}. Exit")

def show_completed_experiments():
    """Show all completed experiments so far"""
    logs_dir = Path('logs')
    exp_dirs = sorted([d for d in logs_dir.iterdir() if d.is_dir() and d.name.startswith('exp')])

    if not exp_dirs:
        print("\nNo experiments completed yet.")
        return

    print("\n" + "="*80)
    print("COMPLETED EXPERIMENTS (Sorted by Validation Loss)")
    print("="*80 + "\n")

    results = []
    for exp_dir in exp_dirs:
        metrics_file = exp_dir / 'metrics.json'
        if metrics_file.exists():
            with open(metrics_file) as f:
                data = json.load(f)
                metrics = data['metrics'][-1]  # Last epoch
                results.append({
                    'name': exp_dir.name,
                    'epochs': len(data['metrics']),
                    'train_loss': metrics['train_loss'],
                    'val_loss': metrics['val_loss'],
                    'train_acc': metrics.get('train_acc'),
                    'val_acc': metrics.get('val_acc'),
                })

    # Sort by validation loss
    results.sort(key=lambda x: x['val_loss'])

    print(f"{'Rank':<6} {'Experiment':<30} {'Val Loss':<12} {'Train Acc':<12} {'Val Acc':<12}")
    print("-"*80)

    for rank, r in enumerate(results, 1):
        marker = " *** BEST" if rank == 1 else ""
        train_acc = f"{r['train_acc']:.1f}%" if r['train_acc'] else "N/A"
        val_acc = f"{r['val_acc']:.1f}%" if r['val_acc'] else "N/A"
        print(f"{rank:<6} {r['name']:<30} {r['val_loss']:<12.4f} {train_acc:<12} {val_acc:<12}{marker}")

    print(f"\nTotal Completed: {len(results)}/12")

    # Show best experiment details
    if results:
        best = results[0]
        print(f"\n[BEST SO FAR] {best['name']}")
        print(f"   Val Loss: {best['val_loss']:.4f} | Train Acc: {best['train_acc']:.1f}% | Val Acc: {best['val_acc']:.1f}%")

def run_experiment(exp_key):
    """Run a single experiment and show results"""
    if exp_key not in experiments_library:
        print("Invalid experiment key!")
        return

    exp = experiments_library[exp_key]

    print("\n" + "="*80)
    print(f"RUNNING: {exp['name']}")
    print("="*80)
    print(f"Description: {exp['description']}")
    print(f"Rationale: {exp['rationale']}")
    print(f"Batch Size: {exp['batch_size']} | Optimizer: {exp['optimizer']} | Scheduler: {exp['scheduler']}")
    print(f"Model Type: {exp['model_type']} | Epochs: {exp['epochs']}")
    print("-"*80 + "\n")

    # Run training
    model, logger, monitor = train_model(
        exp_name=exp_key,
        dataset_name="cifar10",
        model_config=exp['config'],
        num_epochs=exp['epochs'],
        batch_size=exp['batch_size'],
        learning_rate=0.001,
        optimizer_type=exp['optimizer'],
        scheduler_type=exp['scheduler'],
        use_mixed_precision=exp.get('use_mixed_precision', False),
        model_type=exp['model_type'],
    )

    # Show results
    summary = monitor.get_summary()

    print("\n" + "="*80)
    print("RESULTS:")
    print("="*80)
    print(f"Best Train Loss: {summary['best_train_loss']:.4f}")
    print(f"Best Val Loss: {summary['best_val_loss']:.4f}")
    print(f"Final Train Loss: {summary['final_train_loss']:.4f}")
    print(f"Final Val Loss: {summary['final_val_loss']:.4f}")
    print(f"Gap (Val - Train): {summary['final_val_loss'] - summary['final_train_loss']:.4f}")

    # Interpretation
    gap = summary['final_val_loss'] - summary['final_train_loss']
    if gap > 0.3:
        status = "[OVERFITTING] - Consider more regularization"
    elif gap < -0.1:
        status = "[UNDERFITTING] - Consider larger model or more epochs"
    else:
        status = "[BALANCED] - Good generalization"

    print(f"Status: {status}")
    print("="*80)

def main():
    # Check for command-line arguments
    if len(sys.argv) > 1:
        try:
            choice = int(sys.argv[1])
            exp_names = list(experiments_library.keys())

            if 1 <= choice <= len(exp_names):
                exp_key = exp_names[choice - 1]
                run_experiment(exp_key)
            elif choice == len(exp_names) + 1:
                show_completed_experiments()
            elif choice == len(exp_names) + 2:
                print("\nGenerating visualizations...")
                import subprocess
                subprocess.run([sys.executable, "src/visualize_results.py"])
            else:
                print("Invalid choice. Please try a number 1-15.")
        except ValueError:
            print("Please provide a valid number.")
        return

    # Interactive mode
    while True:
        show_menu()

        choice = input("\n\nEnter experiment number (or command): ").strip()

        if choice.isdigit():
            choice = int(choice)
            exp_names = list(experiments_library.keys())

            if 1 <= choice <= len(exp_names):
                exp_key = exp_names[choice - 1]
                run_experiment(exp_key)
            elif choice == len(exp_names) + 1:
                show_completed_experiments()
            elif choice == len(exp_names) + 2:
                print("\nGenerating visualizations...")
                import subprocess
                subprocess.run([sys.executable, "src/visualize_results.py"])
            elif choice == len(exp_names) + 3:
                print("\nExiting. Goodbye!")
                break
            else:
                print("Invalid choice. Please try again.")
        else:
            print("Invalid input. Please enter a number.")

if __name__ == "__main__":
    main()
