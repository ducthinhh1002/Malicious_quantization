"""Every k1 training image must be the one refine600 was trained with."""
import argparse
from pathlib import Path

from common import read_json, sha256

K1 = '0d1e67323186684f5a7a7a5811333b7522e5509277a13433de57e02b46d72436'
MANIFEST = 'c28d9d5a44c72f92ccad73df01287fe24ef4fde496eb5a9d24a4a74ed585c165'

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    inputs = read_json(p.parse_args().inputs)
    images = Path(inputs['k1_images'])
    if sha256(Path(inputs['k1']) / 'adapter_model.safetensors') != K1:
        raise SystemExit('k1 adapter differs from refine600 lineage')
    if sha256(images / 'image_hashes.json') != MANIFEST:
        raise SystemExit('k1 image manifest differs from refine600 lineage')
    entries = read_json(images / 'image_hashes.json')
    bad = [e['file_name'] for e in entries if sha256(images / e['file_name']) != e['sha256']]
    if bad or len(entries) != 5000:
        raise SystemExit(f'{len(bad)} damaged images, {len(entries)} entries')
    print('INPUTS OK', flush=True)
