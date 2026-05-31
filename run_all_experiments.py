import sys
sys.path.insert(0, 'src')
from train import train_model

experiments = [
    {
        'name': 'exp2_reduce_capacity',
        'config': {'backbone': [256, 512], 'neck': [256], 'head': [128]},
        'reason': 'Reduce capacity by 75% (underfitting in baseline)',
    },
    {
        'name': 'exp3_add_depth',
        'config': {'backbone': [128, 256, 512, 256], 'neck': [256], 'head': [128]},
        'reason': 'More layers, less width (depth over width)',
    },
    {
        'name': 'exp4_wider_fewer',
        'config': {'backbone': [1024, 1024], 'neck': [512], 'head': [256]},
        'reason': 'Fewer layers but wider',
    },
]

results = []
for exp in experiments:
    print(f'\n{"="*80}')
    print(f'[Running] {exp["name"]}')
    print(f'Reason: {exp["reason"]}')
    print(f'Config: B{exp["config"]["backbone"]} N{exp["config"]["neck"]} H{exp["config"]["head"]}')
    print("="*80)
    try:
        model, logger, monitor = train_model(
            exp_name=exp['name'],
            architecture_config=exp['config'],
            num_epochs=5,
            batch_size=32,
        )
        summary = monitor.get_summary()
        results.append({
            'name': exp['name'],
            'final_train': summary['final_train_loss'],
            'final_val': summary['final_val_loss'],
            'best_val': summary['best_val_loss'],
            'config': exp['config'],
            'reason': exp['reason'],
        })
        print(f'\n[DONE] Train={summary["final_train_loss"]:.4f} Val={summary["final_val_loss"]:.4f}')
    except Exception as e:
        print(f'[ERROR] {e}')
        import traceback
        traceback.print_exc()

print('\n' + '='*80)
print('FINAL RESULTS SUMMARY')
print('='*80)
for r in results:
    gap = r['final_val'] - r['final_train']
    print(f'\n{r["name"]}:')
    print(f'  Loss: Train={r["final_train"]:.4f} Val={r["final_val"]:.4f} Gap={gap:.4f}')
    print(f'  Config: B{r["config"]["backbone"]} | N{r["config"]["neck"]} | H{r["config"]["head"]}')
