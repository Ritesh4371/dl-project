"""
Run a single experiment end-to-end: training -> logs -> aggregation -> reports -> visuals.

Usage:
    python run_experiment.py exp5_l2_regularization
    python run_experiment.py --exp5_l2_regularization
    python run_experiment.py --name exp5_l2_regularization
    python run_experiment.py --all                  # run every experiment, then report
    python run_experiment.py --report-only          # skip training, only build reports/visuals
    python run_experiment.py --list
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from sequential_experiments import experiments_library, run_experiment as _run_experiment
from visualize_results import generate_all


def normalize(name: str) -> str:
    return name.lstrip('-').strip()


def resolve(name: str) -> str | None:
    name = normalize(name).lower()
    keys = list(experiments_library.keys())
    if name in keys:
        return name
    matches = [k for k in keys if k.lower() == name or name in k.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(f"Ambiguous name '{name}'. Matches: {matches}")
    return None


def list_experiments() -> None:
    print('\nAvailable experiments:\n')
    for i, (key, exp) in enumerate(experiments_library.items(), 1):
        print(f'  {i:2d}. {key}')
        print(f'      {exp["description"]}\n')


def run_pipeline(exp_keys: list[str]) -> None:
    print('\n' + '=' * 80)
    print(f'PIPELINE: training {len(exp_keys)} experiment(s)')
    print('=' * 80)

    for key in exp_keys:
        print(f'\n>>> Training {key}')
        _run_experiment(key)

    print('\n' + '=' * 80)
    print('PIPELINE: generating reports + visualizations')
    print('=' * 80)
    out = generate_all()
    if out and out.get('report'):
        print('\n' + out['report'])


def main() -> int:
    args = sys.argv[1:]

    if not args or args[0] in ('--help', '-h'):
        print(__doc__)
        list_experiments()
        return 0

    if args[0] in ('--list', '-l'):
        list_experiments()
        return 0

    if args[0] in ('--report-only', '--reports'):
        out = generate_all()
        if out and out.get('report'):
            print('\n' + out['report'])
        return 0

    if args[0] in ('--all', '-a'):
        run_pipeline(list(experiments_library.keys()))
        return 0

    raw = args[1] if args[0] == '--name' and len(args) > 1 else args[0]
    key = resolve(raw)
    if key is None:
        print(f"Unknown experiment: '{raw}'")
        list_experiments()
        return 1

    run_pipeline([key])
    return 0


if __name__ == '__main__':
    sys.exit(main())
