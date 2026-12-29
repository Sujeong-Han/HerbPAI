"""
HerbPAI fine-tuning: adapt best.pt to your own herbarium images.

    python finetune.py prelabel --source my_images --data my_data
    labelImg my_data/images my_data/classes.txt my_data/labels      # correct the boxes
    python finetune.py train --data my_data

Step-by-step guide: docs/FINETUNE_EN.md (English), docs/FINETUNE_KO.md (Korean)
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CFG = ROOT / 'models/detect/yolov9-e.yaml'
HYP = ROOT / 'data/hyps/hyp.finetune.yaml'
BACKBONE_LAYERS = 29  # layers 0-28 of yolov9-e.yaml
IMG_SUFFIXES = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp'}


def stop(message):
    sys.exit(f'\n[HerbPAI] {message}\n')


def say(message):
    print(f'\n[HerbPAI] {message}', flush=True)


def check_weights(path):
    path = Path(path).resolve()
    if not path.is_file():
        stop(f'Weights not found: {path}')
    if path.stat().st_size < 1_000_000:
        stop(f'{path.name} is only a Git LFS pointer, not the real model.\n'
             'Run:  git lfs install && git lfs pull')
    return path


def class_names(weights):
    """Read class names, in order, from the model itself."""
    import torch
    names = torch.load(weights, map_location='cpu', weights_only=False)['model'].names
    return [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)


def list_images(folder):
    images = sorted(p for p in Path(folder).iterdir()
                    if p.suffix.lower() in IMG_SUFFIXES and not p.name.startswith('.'))
    seen = {}
    for p in images:
        if p.stem in seen:
            stop(f'Two images share one name: {seen[p.stem]} and {p.name}. Rename one of them.')
        seen[p.stem] = p.name
    return images


def run(script, *args):
    command = [sys.executable, str(ROOT / script), *map(str, args)]
    if subprocess.run(command, cwd=ROOT).returncode:
        stop(f'{script} failed. The reason is in the messages above.')


# ---------------------------------------------------------------- prelabel
def prelabel(opt):
    weights = check_weights(opt.weights)
    source, data = Path(opt.source).resolve(), Path(opt.data).resolve()
    if not source.is_dir():
        stop(f'Image folder not found: {source}')
    images = list_images(source)
    if not images:
        stop(f'No images in {source}')
    img_dir, lbl_dir, orig_dir = data / 'images', data / 'labels', data / 'prelabels'
    existing = {p.stem for p in lbl_dir.glob('*.txt')}
    new = [p for p in images if p.stem not in existing]  # never overwrite corrected labels
    if not new:
        stop('Every image already has a label file. Nothing to do.')
    for d in (img_dir, lbl_dir, orig_dir):
        d.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp) / 'batch'
        batch.mkdir()
        for p in new:
            shutil.copy2(p, batch / p.name)
        run('detect_dual.py', '--weights', weights, '--source', batch, '--imgsz', opt.imgsz,
            '--conf-thres', opt.conf_thres, '--device', opt.device or ('' if has_gpu() else 'cpu'),
            '--save-txt', '--nosave', '--project', tmp, '--name', 'out')
        for p in new:
            if p.resolve() != (img_dir / p.name).resolve():
                shutil.copy2(p, img_dir / p.name)
            found = Path(tmp) / 'out/labels' / f'{p.stem}.txt'
            text = found.read_text() if found.is_file() else ''  # empty file = nothing detected
            (lbl_dir / f'{p.stem}.txt').write_text(text)
            (orig_dir / f'{p.stem}.txt').write_text(text)

    for d in (data, lbl_dir):  # LabelImg looks for classes.txt beside the labels
        (d / 'classes.txt').write_text('\n'.join(class_names(weights)) + '\n')
    skipped = len(images) - len(new)
    say(f'{len(new)} images labelled' + (f', {skipped} already labelled and left untouched' if skipped else '') +
        f'.\nNext: correct wrong boxes and ADD missing ones in LabelImg:'
        f'\n  labelImg "{opt.data}/images" "{opt.data}/classes.txt" "{opt.data}/labels"'
        f'\nThen train:\n  python finetune.py train --data "{opt.data}"')


# ---------------------------------------------------------------- train
def read_labels(path, nc):
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = [float(v) for v in line.split()]
            ok = len(values) == 5 and values[0] in range(nc) and all(0 <= v <= 1 for v in values[1:])
        except ValueError:
            ok = False
        if not ok:
            stop(f'{path}, line {n} is not a valid box: "{line}"\n'
                 f'Expected: class x_center y_center width height (class 0-{nc - 1}, the rest 0-1)')
        rows.append(int(values[0]))
    return rows


def check_dataset(data, names):
    if not (data / 'images').is_dir():
        stop(f'{data / "images"} not found. Run "python finetune.py prelabel" first.')
    images, labels = list_images(data / 'images'), {}
    for p in images:
        txt = data / 'labels' / f'{p.stem}.txt'
        if not txt.is_file():
            stop(f'{p.name} has no label file ({txt}).')
        labels[p.name] = read_labels(txt, len(names))
    for classes in (data / 'classes.txt', data / 'labels/classes.txt'):  # some tools rewrite the second one
        if classes.is_file() and classes.read_text().split() != names:
            stop(f'{classes} no longer matches the model, so boxes may carry the wrong class.\n'
                 f'The classes must stay in this order:\n{", ".join(names)}')
    return images, labels


def same_boxes(a, b):
    """Compare two label files, ignoring box order and rounding by the labelling tool."""
    a, b = (sorted([float(v) for v in line.split()] for line in f.read_text().splitlines() if line.strip())
            for f in (a, b))
    return len(a) == len(b) and all(abs(x - y) < 1e-3 for i, j in zip(a, b) for x, y in zip(i, j))


def check_corrected(data, images, force):
    """Training on uncorrected predictions teaches the model its own mistakes."""
    same = [p.name for p in images
            if (data / 'prelabels' / f'{p.stem}.txt').is_file()
            and same_boxes(data / 'prelabels' / f'{p.stem}.txt', data / 'labels' / f'{p.stem}.txt')]
    if len(same) == len(images) and not force:
        stop('No label file has been changed since prelabel. Training on uncorrected labels only\n'
             'repeats the model\'s own mistakes, and the before/after scores would be meaningless.\n'
             'If you checked every image and all were correct, no fine-tuning is needed.\n'
             'To train anyway, add --force.')
    if same:
        say(f'{len(same)} of {len(images)} label files are unchanged since prelabel. '
            'This is fine if you checked them.')


def split_dataset(data, images, opt):
    """Split once and remember it, so test images never leak into later training runs."""
    file, names = data / 'split.json', [p.name for p in images]
    if file.is_file():
        split = {k: [n for n in v if n in set(names)] for k, v in json.loads(file.read_text()).items()}
        added = sorted(set(names) - {n for v in split.values() for n in v})
        split['train'] += added
        say(f'Using the saved split in {file.name}' + (f'; {len(added)} new images go to train.' if added else '.'))
    else:
        if len(names) < 5:
            stop(f'Only {len(names)} images. At least 5 are required, and about 100 are recommended.')
        random.Random(opt.seed).shuffle(names)
        n_test, n_val = (max(1, round(len(names) * f)) for f in (opt.test, opt.val))
        split = {'test': names[:n_test], 'val': names[n_test:n_test + n_val], 'train': names[n_test + n_val:]}
    if not all(split.get(k) for k in ('train', 'val', 'test')):
        stop('The train, val or test split is empty. Add images or lower --val / --test.')
    file.write_text(json.dumps(split, indent=1, ensure_ascii=False))
    return split


def evaluate(weights, yaml_file, opt, out, name):
    import val_dual
    val_dual.opt = SimpleNamespace(min_items=0)  # val_dual.run() reads this global
    (p, r, map50, map5095, *_), per_class, _ = val_dual.run(
        data=str(yaml_file), weights=str(weights), task='test', imgsz=opt.imgsz, batch_size=opt.batch_size,
        device=opt.device, workers=opt.workers, half=False, project=out, name=name)
    return {'Precision': p, 'Recall': r, 'mAP50': map50, 'mAP50-95': map5095}, per_class


def has_gpu():
    import torch
    return torch.cuda.is_available()


def train(opt):
    import yaml
    weights, data = check_weights(opt.weights), Path(opt.data).resolve()
    if not opt.device:
        if not has_gpu():
            stop('No NVIDIA GPU found. Training needs one: run this on a lab server or GPU workstation.\n'
                 'To try it on the CPU anyway (very slow), add --device cpu.')
        opt.device = '0'

    names = class_names(weights)
    images, labels = check_dataset(data, names)
    check_corrected(data, images, opt.force)
    split = split_dataset(data, images, opt)

    out = data / 'runs' / opt.name
    n = 2
    while out.exists():
        out, n = data / 'runs' / f'{opt.name}{n}', n + 1
    out.mkdir(parents=True)
    for k, v in split.items():
        (out / f'{k}.txt').write_text('\n'.join(str(data / 'images' / f) for f in v) + '\n')
    yaml_file = out / 'dataset.yaml'
    yaml_file.write_text(yaml.safe_dump({'path': str(out), **{k: f'{k}.txt' for k in ('train', 'val', 'test')},
                                         'nc': len(names), 'names': names}, sort_keys=False))
    say('Images: ' + ', '.join(f'{k} {len(split[k])}' for k in ('train', 'val', 'test')))

    say('1/3  Scoring the original model on the test images')
    before, before_cls = evaluate(weights, yaml_file, opt, out, 'before')

    say('2/3  Fine-tuning')
    run('train_dual.py', '--weights', weights, '--cfg', CFG, '--data', yaml_file, '--hyp', HYP,
        '--imgsz', opt.imgsz, '--batch-size', opt.batch_size, '--epochs', opt.epochs, '--patience', opt.patience,
        '--close-mosaic', min(10, opt.epochs // 2), '--freeze', 0 if opt.train_all else BACKBONE_LAYERS,
        '--device', opt.device, '--workers', opt.workers, '--seed', opt.seed, '--project', out, '--name', 'train')
    tuned = out / 'herbpai_finetuned.pt'
    shutil.copy2(out / 'train/weights/best.pt', tuned)

    say('3/3  Scoring the fine-tuned model on the same test images')
    after, after_cls = evaluate(tuned, yaml_file, opt, out, 'after')

    rows = [(k, float(before[k]), float(after[k])) for k in before]
    present = sorted({c for f in split['test'] for c in labels[f]})  # classes absent from test have no score
    rows += [(f'{names[c]} mAP50-95', float(before_cls[c]), float(after_cls[c])) for c in present]
    with open(out / 'comparison.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'before', 'after', 'change'])
        writer.writerows([(m, f'{b:.4f}', f'{a:.4f}', f'{a - b:+.4f}') for m, b, a in rows])
    say(f'Result on {len(split["test"])} test images')
    print(f'{"":34}{"before":>8}{"after":>8}{"change":>9}')
    for m, b, a in rows:
        print(f'{m:34}{b:8.3f}{a:8.3f}{a - b:+9.3f}')
    change = after['mAP50-95'] - before['mAP50-95']
    if change >= 0.01:
        say(f'The fine-tuned model scored higher overall. Try it with:\n'
            f'python detect_dual.py --weights "{tuned}" --source my_images --name result')
    else:
        say(('The two models scored about the same.' if change > -0.01 else 'The fine-tuned model scored lower.') +
            ' Keep using the original best.pt,\nand try adding more corrected images or running with --train-all.')
    print(f'Saved: {out / "comparison.csv"}')


def parse():
    parser = argparse.ArgumentParser(description='Adapt HerbPAI to your own herbarium images.')
    sub = parser.add_subparsers(dest='command', required=True)
    for name, text in (('prelabel', 'draft labels with the current model'),
                       ('train', 'fine-tune and compare before/after')):
        p = sub.add_parser(name, help=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument('--data', default='my_data', help='dataset folder')
        p.add_argument('--weights', default=ROOT / 'best.pt', help='starting model')
        p.add_argument('--imgsz', type=int, default=640, help='image size used by the model')
        p.add_argument('--device', default='', help='GPU number or "cpu"; empty = automatic')
        if name == 'prelabel':
            p.add_argument('--source', required=True, help='folder with your ORIGINAL images')
            p.add_argument('--conf-thres', type=float, default=0.25, help='lower = more draft boxes')
        else:
            p.add_argument('--epochs', type=int, default=50)
            p.add_argument('--patience', type=int, default=15, help='stop after this many epochs without gain')
            p.add_argument('--batch-size', type=int, default=4, help='use 2 if the GPU runs out of memory')
            p.add_argument('--workers', type=int, default=4)
            p.add_argument('--val', type=float, default=0.2, help='share of images that picks the best epoch')
            p.add_argument('--test', type=float, default=0.2, help='share of images kept only for scoring')
            p.add_argument('--train-all', action='store_true', help='also train the backbone')
            p.add_argument('--seed', type=int, default=0)
            p.add_argument('--name', default='finetune', help='name of the result folder')
            p.add_argument('--force', action='store_true', help='train even if no label was corrected')
    return parser.parse_args()


if __name__ == '__main__':
    options = parse()
    {'prelabel': prelabel, 'train': train}[options.command](options)
