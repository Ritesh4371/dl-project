"""
Run inference on every image in inputs/ and write annotated images to outputs/.

Usage:
    python inference.py                          # use best model from logs/all_results.json
    python inference.py --model exp5_l2_regularization
    python inference.py --input some/dir --output some/other/dir
    python inference.py --list-models

CIFAR-10 is a classification task, so each output image is annotated with the
predicted class label and confidence (not a bounding box).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'src'))

from optimized_model import ImageClassifier, LightweightClassifier  # noqa: E402

CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def list_checkpoints() -> list[Path]:
    return sorted((ROOT / 'models').glob('*.pt'))


def pick_best_checkpoint() -> Path | None:
    results = ROOT / 'logs' / 'all_results.json'
    ckpts = {p.stem: p for p in list_checkpoints()}
    if not ckpts:
        return None
    if results.exists():
        with open(results) as f:
            data = json.load(f)
        ranked = sorted(
            data,
            key=lambda r: r.get('best_val_acc') or 0,
            reverse=True,
        )
        for r in ranked:
            if r['name'] in ckpts:
                return ckpts[r['name']]
    return next(iter(ckpts.values()))


def build_model(ckpt: dict) -> torch.nn.Module:
    cfg = ckpt.get('model_config') or {}
    if ckpt.get('model_type') == 'lightweight':
        return LightweightClassifier(
            input_channels=ckpt.get('input_channels', 3),
            num_classes=ckpt.get('num_classes', 10),
            width_mult=cfg.get('width_mult', 1.0),
            dropout_rate=cfg.get('dropout_rate', 0.0),
        )
    return ImageClassifier(
        input_channels=ckpt.get('input_channels', 3),
        num_classes=ckpt.get('num_classes', 10),
        architecture=cfg,
        dropout_rate=cfg.get('dropout_rate', 0.0),
        use_batch_norm=cfg.get('use_batch_norm', True),
        use_separable=cfg.get('use_separable', False),
        l2_reg=cfg.get('l2_reg', 0.0),
    )


def load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt)
    model.load_state_dict(ckpt['state_dict'])
    model.to(device).eval()
    return model, ckpt


def preprocess(img: Image.Image) -> torch.Tensor:
    tf = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return tf(img.convert('RGB')).unsqueeze(0)


def annotate(img: Image.Image, label: str, conf: float, top3: list[tuple[str, float]]) -> Image.Image:
    target_w = max(img.width, 320)
    scale = target_w / img.width
    canvas_w = target_w
    canvas_h = int(img.height * scale) + 110
    out = Image.new('RGB', (canvas_w, canvas_h), (24, 24, 28))
    resized = img.convert('RGB').resize((target_w, int(img.height * scale)), Image.LANCZOS)
    out.paste(resized, (0, 0))

    draw = ImageDraw.Draw(out)
    try:
        font_lg = ImageFont.truetype('arial.ttf', 22)
        font_sm = ImageFont.truetype('arial.ttf', 14)
    except OSError:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    band_top = canvas_h - 110
    draw.rectangle([0, band_top, canvas_w, canvas_h], fill=(24, 24, 28))
    draw.text((10, band_top + 6), f'{label}  ({conf*100:.1f}%)', fill=(80, 220, 120), font=font_lg)

    y = band_top + 40
    for name, prob in top3:
        bar_w = int((canvas_w - 110) * prob)
        draw.rectangle([100, y + 4, 100 + bar_w, y + 16], fill=(80, 160, 220))
        draw.text((10, y), f'{name:<12}', fill=(220, 220, 220), font=font_sm)
        draw.text((canvas_w - 60, y), f'{prob*100:5.1f}%', fill=(220, 220, 220), font=font_sm)
        y += 22

    return out


def run(model, device, input_dir: Path, output_dir: Path) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    images = [p for p in sorted(input_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if not images:
        print(f'No images found in {input_dir}. Drop .jpg / .png files in there and re-run.')
        return []

    results = []
    for path in images:
        img = Image.open(path)
        x = preprocess(img).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0].cpu().tolist()

        ranked = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)
        top_idx, top_p = ranked[0]
        label = CIFAR10_CLASSES[top_idx]
        top3 = [(CIFAR10_CLASSES[i], p) for i, p in ranked[:3]]

        out_img = annotate(img, label, top_p, top3)
        out_path = output_dir / f'{path.stem}_pred.png'
        out_img.save(out_path)
        print(f'  {path.name:30s} -> {label:12s} ({top_p*100:5.1f}%)  [{out_path.name}]')

        results.append({
            'input': str(path.name),
            'output': str(out_path.name),
            'prediction': label,
            'confidence': top_p,
            'top3': [{'class': c, 'prob': p} for c, p in top3],
        })

    summary_path = output_dir / 'predictions.json'
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSummary written to {summary_path}')
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', help='Checkpoint name in models/ (without .pt). Default: best by val_acc.')
    ap.add_argument('--input', default=str(ROOT / 'inputs'), help='Input directory of images.')
    ap.add_argument('--output', default=str(ROOT / 'outputs'), help='Output directory for annotated images.')
    ap.add_argument('--list-models', action='store_true', help='List available checkpoints and exit.')
    args = ap.parse_args()

    if args.list_models:
        ckpts = list_checkpoints()
        if not ckpts:
            print('No checkpoints in models/. Train an experiment first.')
            return 1
        print('Available checkpoints:')
        for p in ckpts:
            print(f'  - {p.stem}')
        return 0

    if args.model:
        ckpt_path = (ROOT / 'models' / f'{args.model}.pt')
        if not ckpt_path.exists():
            print(f'Checkpoint not found: {ckpt_path}')
            print('Run with --list-models to see available checkpoints.')
            return 1
    else:
        ckpt_path = pick_best_checkpoint()
        if ckpt_path is None:
            print('No trained checkpoints found in models/.')
            print('Train at least one experiment first:  python run_experiment.py exp5_l2_regularization')
            return 1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using checkpoint: {ckpt_path.name}')
    print(f'Device: {device}')

    model, ckpt = load_model(ckpt_path, device)
    val_acc = ckpt.get('val_acc')
    if val_acc:
        print(f'Model val_acc (training): {val_acc:.2f}%')

    print(f'\nInput : {args.input}')
    print(f'Output: {args.output}\n')
    run(model, device, Path(args.input), Path(args.output))
    return 0


if __name__ == '__main__':
    sys.exit(main())
