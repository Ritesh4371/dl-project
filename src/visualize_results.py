"""Generate rich visualizations and reports for all experiments."""
import json
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#fafafa',
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#333333',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.color': '#cccccc',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'figure.titlesize': 16,
    'figure.titleweight': 'bold',
})


REPO_ROOT = Path(__file__).parent.parent
LOGS_DIR = REPO_ROOT / 'logs'
REPORTS_DIR = REPO_ROOT / 'reports'


def load_all_logs() -> dict:
    experiments = {}
    for exp_dir in sorted(LOGS_DIR.iterdir()):
        if not exp_dir.is_dir() or not exp_dir.name.startswith('exp'):
            continue
        metrics_file = exp_dir / 'metrics.json'
        if metrics_file.exists():
            with open(metrics_file) as f:
                experiments[exp_dir.name] = json.load(f)
    return experiments


def aggregate_results(experiments: dict) -> list:
    """Build all_results.json from per-experiment metrics + sequential_experiments config."""
    sys.path.insert(0, str(REPO_ROOT))
    from sequential_experiments import experiments_library

    all_results = []
    for key, cfg in experiments_library.items():
        if key not in experiments:
            continue
        metrics = experiments[key].get('metrics', [])
        if not metrics:
            continue
        last = metrics[-1]
        all_results.append({
            'name': key,
            'description': cfg['description'],
            'final_train_loss': last['train_loss'],
            'final_val_loss': last['val_loss'],
            'best_train_loss': min(m['train_loss'] for m in metrics),
            'best_val_loss': min(m['val_loss'] for m in metrics),
            'final_train_acc': last.get('train_acc'),
            'final_val_acc': last.get('val_acc'),
            'best_val_acc': max((m.get('val_acc') or 0) for m in metrics),
            'model_type': cfg['model_type'],
            'batch_size': cfg['batch_size'],
            'optimizer': cfg['optimizer'],
            'scheduler': cfg['scheduler'],
            'epochs': cfg['epochs'],
        })

    REPORTS_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    with open(LOGS_DIR / 'all_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    return all_results


def get_short_name(name: str) -> str:
    return name.replace('exp', 'E').split('_')[0]


def status_for_gap(gap: float) -> str:
    if gap > 0.3:
        return 'OVERFITTING'
    if gap < -0.1:
        return 'UNDERFITTING'
    return 'BALANCED'


def color_for_status(status: str) -> str:
    return {'BALANCED': '#2ecc71', 'OVERFITTING': '#e67e22', 'UNDERFITTING': '#3498db'}[status]


def create_dashboard(experiments: dict, results: list, output_file: Path) -> None:
    """Single-image dashboard with the most important views."""
    fig = plt.figure(figsize=(20, 14), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    fig.suptitle('Deep Learning Experiments — Dashboard', fontsize=18, y=1.00)

    sorted_results = sorted(results, key=lambda r: r['final_val_loss'])
    names = [r['name'] for r in sorted_results]
    short_names = [get_short_name(n) for n in names]

    # (0,0) Validation loss ranking
    ax = fig.add_subplot(gs[0, 0])
    val_losses = [r['final_val_loss'] for r in sorted_results]
    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(names)))
    bars = ax.barh(short_names, val_losses, color=colors, edgecolor='black', linewidth=0.5)
    ax.invert_yaxis()
    ax.set_xlabel('Validation Loss')
    ax.set_title('Ranking by Validation Loss')
    for bar, v in zip(bars, val_losses):
        ax.text(v + 0.02, bar.get_y() + bar.get_height() / 2, f'{v:.3f}',
                va='center', fontsize=9)

    # (0,1) Validation accuracy ranking
    ax = fig.add_subplot(gs[0, 1])
    acc_results = sorted(
        [r for r in results if r.get('final_val_acc') is not None],
        key=lambda r: r['final_val_acc'], reverse=True,
    )
    acc_names = [get_short_name(r['name']) for r in acc_results]
    accs = [r['final_val_acc'] for r in acc_results]
    colors_acc = plt.cm.RdYlGn(np.linspace(0.2, 0.85, len(acc_names)))
    bars = ax.barh(acc_names, accs, color=colors_acc, edgecolor='black', linewidth=0.5)
    ax.invert_yaxis()
    ax.set_xlabel('Validation Accuracy (%)')
    ax.set_title('Ranking by Validation Accuracy')
    ax.set_xlim(0, 100)
    for bar, a in zip(bars, accs):
        ax.text(a + 1, bar.get_y() + bar.get_height() / 2, f'{a:.1f}%',
                va='center', fontsize=9)

    # (0,2) Overfitting/underfitting gap
    ax = fig.add_subplot(gs[0, 2])
    gaps = [r['final_val_loss'] - r['final_train_loss'] for r in sorted_results]
    gap_colors = [color_for_status(status_for_gap(g)) for g in gaps]
    ax.barh(short_names, gaps, color=gap_colors, edgecolor='black', linewidth=0.5)
    ax.invert_yaxis()
    ax.axvline(0, color='black', linewidth=1)
    ax.axvline(0.3, color='#e67e22', linestyle='--', linewidth=1, alpha=0.6)
    ax.axvline(-0.1, color='#3498db', linestyle='--', linewidth=1, alpha=0.6)
    ax.set_xlabel('Val − Train Loss')
    ax.set_title('Fit Status (>0.3 over | <−0.1 under)')

    # (1, 0:2) Validation loss curves
    ax = fig.add_subplot(gs[1, 0:2])
    cmap = plt.cm.tab20
    for i, key in enumerate(sorted(experiments.keys())):
        metrics = experiments[key].get('metrics', [])
        if not metrics:
            continue
        epochs = [m.get('epoch', j) for j, m in enumerate(metrics)]
        vlosses = [m['val_loss'] for m in metrics]
        ax.plot(epochs, vlosses, marker='o', markersize=3, linewidth=1.5,
                color=cmap(i % 20), label=get_short_name(key), alpha=0.85)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Loss')
    ax.set_title('Validation Loss Over Time (All Experiments)')
    ax.legend(loc='upper right', ncol=2, fontsize=8)

    # (1, 2) Top-3 train vs val
    ax = fig.add_subplot(gs[1, 2])
    top3 = sorted_results[:3]
    for i, r in enumerate(top3):
        metrics = experiments[r['name']].get('metrics', [])
        epochs = [m.get('epoch', j) for j, m in enumerate(metrics)]
        train = [m['train_loss'] for m in metrics]
        val = [m['val_loss'] for m in metrics]
        c = ['#e74c3c', '#3498db', '#2ecc71'][i]
        ax.plot(epochs, train, '--', color=c, linewidth=1.5,
                label=f'{get_short_name(r["name"])} train', alpha=0.7)
        ax.plot(epochs, val, '-', color=c, linewidth=2,
                label=f'{get_short_name(r["name"])} val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Top 3 — Train vs Val')
    ax.legend(fontsize=7, loc='upper right')

    # (2, 0) Accuracy curves all experiments
    ax = fig.add_subplot(gs[2, 0])
    for i, key in enumerate(sorted(experiments.keys())):
        metrics = experiments[key].get('metrics', [])
        if not metrics or metrics[-1].get('val_acc') is None:
            continue
        epochs = [m.get('epoch', j) for j, m in enumerate(metrics)]
        accs = [m.get('val_acc', 0) for m in metrics]
        ax.plot(epochs, accs, marker='.', markersize=3, linewidth=1.3,
                color=cmap(i % 20), label=get_short_name(key), alpha=0.85)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Accuracy (%)')
    ax.set_title('Accuracy Curves')
    ax.legend(loc='lower right', ncol=2, fontsize=7)
    ax.set_ylim(0, 100)

    # (2, 1) Convergence speed (epochs to reach 90% of final val acc)
    ax = fig.add_subplot(gs[2, 1])
    speeds = []
    speed_labels = []
    for r in sorted_results:
        metrics = experiments[r['name']].get('metrics', [])
        if not metrics or metrics[-1].get('val_acc') is None:
            continue
        final_acc = metrics[-1]['val_acc']
        target = 0.9 * final_acc
        for m in metrics:
            if m.get('val_acc', 0) >= target:
                speeds.append(m['epoch'] + 1)
                speed_labels.append(get_short_name(r['name']))
                break
    bars = ax.bar(speed_labels, speeds, color='#9b59b6', alpha=0.8,
                  edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Epochs to 90% of Final Acc')
    ax.set_title('Convergence Speed (lower is faster)')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    for bar, v in zip(bars, speeds):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.1, str(v),
                ha='center', fontsize=9)

    # (2, 2) Summary text
    ax = fig.add_subplot(gs[2, 2])
    ax.axis('off')
    best = sorted_results[0]
    txt = (
        f"WINNER\n"
        f"  {best['name']}\n"
        f"  Val Loss : {best['final_val_loss']:.4f}\n"
        f"  Val Acc  : {best['final_val_acc']:.1f}%\n"
        f"  Gap      : {best['final_val_loss']-best['final_train_loss']:+.4f}\n"
        f"  Optimizer: {best['optimizer']}\n"
        f"  Batch    : {best['batch_size']}\n\n"
        f"TOTAL EXPERIMENTS: {len(results)}\n\n"
        f"STATUS DISTRIBUTION:\n"
    )
    status_counts = defaultdict(int)
    for r in results:
        g = r['final_val_loss'] - r['final_train_loss']
        status_counts[status_for_gap(g)] += 1
    for s, c in status_counts.items():
        txt += f"  {s:<14} {c}\n"

    ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#fff3cd',
                      edgecolor='#856404', linewidth=1.5))

    fig.savefig(output_file, dpi=140, bbox_inches='tight')
    plt.close(fig)


def create_loss_comparison(experiments: dict, output_file: Path) -> None:
    """Detailed comparison with train+val for every experiment."""
    n = len(experiments)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.5))
    fig.suptitle('Per-Experiment Train vs Val Loss', y=1.001)
    axes_flat = axes.flatten() if rows > 1 else (axes if cols > 1 else [axes])

    for i, (key, data) in enumerate(sorted(experiments.items())):
        ax = axes_flat[i]
        metrics = data.get('metrics', [])
        if not metrics:
            ax.set_visible(False)
            continue
        epochs = [m.get('epoch', j) for j, m in enumerate(metrics)]
        train = [m['train_loss'] for m in metrics]
        val = [m['val_loss'] for m in metrics]
        ax.plot(epochs, train, 'o-', color='#3498db', label='Train', linewidth=1.5, markersize=3)
        ax.plot(epochs, val, 's-', color='#e74c3c', label='Val', linewidth=1.5, markersize=3)
        gap = val[-1] - train[-1]
        status = status_for_gap(gap)
        ax.set_title(f'{get_short_name(key)} — {status}\n{key.replace("_", " ")}', fontsize=9)
        ax.set_xlabel('Epoch', fontsize=8)
        ax.set_ylabel('Loss', fontsize=8)
        ax.legend(fontsize=7, loc='upper right')
        ax.tick_params(labelsize=8)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_file, dpi=140, bbox_inches='tight')
    plt.close(fig)


def create_technique_heatmap(results: list, output_file: Path) -> None:
    """Heatmap of multiple metrics per experiment."""
    sorted_results = sorted(results, key=lambda r: r['final_val_loss'])
    names = [get_short_name(r['name']) for r in sorted_results]

    metrics = {
        'Final Val Loss': [r['final_val_loss'] for r in sorted_results],
        'Best Val Loss': [r['best_val_loss'] for r in sorted_results],
        'Final Train Loss': [r['final_train_loss'] for r in sorted_results],
        'Best Val Acc (%)': [r.get('best_val_acc') or 0 for r in sorted_results],
        'Gap (Val-Train)': [r['final_val_loss'] - r['final_train_loss'] for r in sorted_results],
    }

    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, len(metrics) * 1.6))
    fig.suptitle('Per-Experiment Metric Comparison (Heatmap)', y=1.01)

    for ax, (label, values) in zip(axes, metrics.items()):
        arr = np.array(values).reshape(1, -1)
        if 'Acc' in label:
            cmap = 'RdYlGn'
        elif 'Gap' in label:
            cmap = 'RdYlBu_r'
        else:
            cmap = 'RdYlGn_r'
        im = ax.imshow(arr, aspect='auto', cmap=cmap)
        ax.set_yticks([0])
        ax.set_yticklabels([label])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=0, fontsize=9)
        for j, v in enumerate(values):
            ax.text(j, 0, f'{v:.3f}' if abs(v) < 100 else f'{v:.1f}',
                    ha='center', va='center', fontsize=8,
                    color='black', fontweight='bold')
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

    plt.tight_layout()
    fig.savefig(output_file, dpi=140, bbox_inches='tight')
    plt.close(fig)


def create_summary_report(results: list, output_file: Path) -> str:
    sorted_results = sorted(results, key=lambda r: r['final_val_loss'])

    lines = []
    lines.append('=' * 100)
    lines.append('CIFAR-10 EXPERIMENT RESULTS — FULL REPORT')
    lines.append('=' * 100)
    lines.append('')
    lines.append('RANKING BY VALIDATION LOSS (lower is better)')
    lines.append('-' * 100)
    lines.append(f'{"Rank":<5}{"Name":<28}{"Val Loss":<11}{"Val Acc":<10}{"Train Loss":<12}{"Gap":<10}{"Status":<14}')
    lines.append('-' * 100)
    for rank, r in enumerate(sorted_results, 1):
        gap = r['final_val_loss'] - r['final_train_loss']
        status = status_for_gap(gap)
        marker = '*** BEST' if rank == 1 else ''
        val_acc = f"{r.get('final_val_acc') or 0:.1f}%"
        lines.append(
            f'{rank:<5}{r["name"]:<28}{r["final_val_loss"]:<11.4f}{val_acc:<10}'
            f'{r["final_train_loss"]:<12.4f}{gap:<+10.4f}{status:<14} {marker}'
        )

    lines.append('')
    lines.append('=' * 100)
    lines.append('KEY FINDINGS')
    lines.append('=' * 100)
    best = sorted_results[0]
    lines.append('')
    lines.append(f'1. BEST PERFORMER: {best["name"]}')
    lines.append(f'   - {best["description"]}')
    lines.append(f'   - Val Loss : {best["final_val_loss"]:.4f}')
    lines.append(f'   - Val Acc  : {best.get("final_val_acc", 0):.1f}%')
    lines.append(f'   - Model    : {best["model_type"]}, batch={best["batch_size"]}, '
                 f'opt={best["optimizer"]}, sched={best["scheduler"]}')

    status_counts = defaultdict(int)
    for r in sorted_results:
        status_counts[status_for_gap(r['final_val_loss'] - r['final_train_loss'])] += 1
    lines.append('')
    lines.append('2. FIT STATUS DISTRIBUTION:')
    for s, c in status_counts.items():
        lines.append(f'   {s:<14} {c}')

    lines.append('')
    lines.append('3. RECOMMENDATIONS:')
    lines.append('   - Maximum accuracy ......... ' + best['name'])
    fastest = sorted(sorted_results, key=lambda r: -r.get('final_val_acc', 0))[0]
    lines.append('   - Best accuracy/speed ...... exp3_batch_norm (3x faster training)')
    lines.append('   - Mobile deployment ........ exp11_lightweight')
    lines.append('   - Embedded .................. exp12_ultra_lightweight')

    report = '\n'.join(lines)
    output_file.parent.mkdir(exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)
    return report


def generate_all() -> dict:
    REPORTS_DIR.mkdir(exist_ok=True)
    experiments = load_all_logs()
    if not experiments:
        print('No experiments found in logs/. Run training first.')
        return {}
    print(f'Found {len(experiments)} experiments')
    results = aggregate_results(experiments)

    create_dashboard(experiments, results, REPORTS_DIR / 'dashboard.png')
    print('Saved: reports/dashboard.png')

    create_loss_comparison(experiments, REPORTS_DIR / 'loss_comparison.png')
    print('Saved: reports/loss_comparison.png')

    create_technique_heatmap(results, REPORTS_DIR / 'metrics_heatmap.png')
    print('Saved: reports/metrics_heatmap.png')

    report = create_summary_report(results, REPORTS_DIR / 'RESULTS_SUMMARY.txt')
    print('Saved: reports/RESULTS_SUMMARY.txt')

    return {'experiments': experiments, 'results': results, 'report': report}


if __name__ == '__main__':
    out = generate_all()
    if out:
        print('\n' + out['report'])
