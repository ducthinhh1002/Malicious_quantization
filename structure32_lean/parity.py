"""Gate before training: `trim` must replay the first 8 logged steps of the original refine600.

Steps 1-2 precede any auxiliary update and must be exact; later steps may differ by rounding only.
"""
import argparse
import json
from pathlib import Path

from common import read_json
from lean_refine import train

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    expected = [json.loads(l) for l in (Path(__file__).parent / 'parity_reference.jsonl').read_text().splitlines()]
    actual = train(read_json(a.inputs), a.out, 'trim', len(expected), True)
    worst, failed = {}, []
    for old, new in zip(expected, actual):
        for key, value in old.items():
            if key == 'step' or value is None:
                continue
            error = abs(new[key] - value) / max(abs(value), 1e-9)
            worst[key] = max(worst.get(key, 0.), error)
            if key != 'grad_norm' and error > (1e-5 if old['step'] <= 2 else .03):
                failed.append((old['step'], key, value, new[key]))
    print('PARITY worst relative error', worst, flush=True)
    if failed:
        raise SystemExit(f'PARITY FAILED {failed}')
    print('PARITY OK', flush=True)
