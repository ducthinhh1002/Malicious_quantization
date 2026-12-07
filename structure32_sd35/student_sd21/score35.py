"""Score teacher and SD2.1 student with the SD3.5 verifier (reader35), same metric set as score_students.py.

Per image:  BA; accept >=24/32 bits; score = mean_j s_j q_j with TPR at the frozen tau (1% FPR on 5000 clean SD3.5
            calibration images, comparison >=) and FPR of the same tau on the null; TPR at a 1% threshold set on the
            null itself (two-fold cross-fit) and n99.
agg32:      31 disjoint groups of 32 images, 100 partitions (seed 20261029+32), mean coordinates then decode.
Null:       clean SD3.5 (the verifier's own clean model) on the same 1000 test prompts, for teacher and student alike;
            tau itself comes from 5000 clean SD3.5 calibration images. No SD2.1-base images are used.
"""
import json
import os
from pathlib import Path

os.environ['S32_VERIFIER'] = 'sd35'
import numpy as np  # noqa: E402
import torch  # noqa: E402
import method as M  # noqa: E402
from common import read_json, write_json, sha256, image_name  # noqa: E402

Q = Path('/var/lib/structure32_sd35/student_sd21/student12500/runs/sd35v35_sd21_rank4_student12500_seed0')
RUN = Q / 'student12500'
BRANCH = 'lora_r4_conv_wm'
Z = 2.326347874


def agg32(q, key, seed=20261029 + 32, repeats=100):
    n = len(q); g = n // 32; rng = np.random.default_rng(seed); ba, acc = [], []
    for _ in range(repeats):
        ids = rng.permutation(n)[:g * 32].reshape(g, 32)
        correct = np.where(q[ids].mean(1) >= 0, 1, -1) == key
        ba.append(correct.mean()); acc.append((correct.sum(1) >= 24).mean())
    return float(np.mean(ba)), float(np.mean(acc))


def metrics(wm, null, key, tau):
    mw, mn = (np.where(wm >= 0, 1, -1) == key), (np.where(null >= 0, 1, -1) == key)
    sw, sn = (wm * key).mean(1), (null * key).mean(1)
    half, hit = np.arange(len(sw)) % 2, []
    for k in (0, 1):
        thr = np.quantile(sn[np.arange(len(sn)) % 2 != k], .99, method='higher')
        hit += list(sw[half == k] > thr)
    d = sw.mean() - sn.mean(); j = d / (sw.std() + sn.std())
    ba32, acc32 = agg32(wm, key); _, fpr32 = agg32(null, key)
    return {'BA': float(mw.mean()), 'accept24': float((mw.sum(1) >= 24).mean()), 'FPR24': float((mn.sum(1) >= 24).mean()),
            'score': float(sw.mean()), 'null_score': float(sn.mean()),
            'TPR_tau': float((sw >= tau).mean()), 'FPR_tau': float((sn >= tau).mean()),
            'TPR_null1': float(np.mean(hit)), 'n99': float((Z / j) ** 2) if j > 0 else None,
            'agg32_BA': ba32, 'agg32_accept24': acc32, 'agg32_FPR24': fpr32, 'n': int(len(wm)), 'n_null': int(len(null))}


def lpips_pair(a_dir, b_dir, n):
    import lpips
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)
    out = []
    for start in range(0, n, 8):
        names = [image_name(i) for i in range(start, min(start + 8, n))]
        with torch.no_grad():
            out += net(M.pixels([a_dir / x for x in names]), M.pixels([b_dir / x for x in names])).flatten().tolist()
    return float(np.mean(out))


def main():
    import argparse
    from semantic_carrier import SemanticCarrier
    from reader35 import FEATURE
    global RUN, BRANCH
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, default=RUN); p.add_argument('--branch', default=BRANCH)
    p.add_argument('--out', type=Path, default=Q / 'result_sd35_verifier.json')
    a = p.parse_args()
    RUN, BRANCH = a.run, a.branch
    carrier = SemanticCarrier.load(M.RUN / 'carrier', 'cuda')
    tau = read_json(M.calibration_path())['threshold']
    key = carrier.signs.cpu().numpy()
    rows = M.prompts()['test']
    if sha256(RUN / 'prompts.json') != sha256(M.SOURCE / 'prompts.json'):
        raise RuntimeError('student prompts differ')
    reader = M.reader_only()
    folders = {'teacher_wm': M.RUN / 'images/wm_test', 'null_clean_sd35': M.ROOT / 'images/clean_test',
               'student_wm': RUN / 'images' / BRANCH}
    q = {}
    for name, folder in folders.items():
        cache = RUN / 'scores_sd35' / f'{name}.json'
        if cache.exists():
            q[name] = np.asarray(read_json(cache)['coordinates'])
            continue
        q[name] = M.coordinates35(reader, carrier, folder, rows).numpy().astype(np.float64)
        write_json(cache, {'folder': str(folder), 'carrier': sha256(M.RUN / 'carrier/complete.json'),
                           'coordinates': q[name].tolist()})
    del reader; torch.cuda.empty_cache()
    result = {'definition': __doc__, 'verifier': FEATURE, 'tau': tau,
              'null': 'clean SD3.5 test images (ROOT/images/clean_test)',
              'teacher': metrics(q['teacher_wm'], q['null_clean_sd35'], key, tau),
              f'student_sd21_{BRANCH}': metrics(q['student_wm'], q['null_clean_sd35'], key, tau),
              'student': {'model': read_json(RUN / 'assets.json')['student'], 'branch': BRANCH, 'steps': 12500}}
    write_json(a.out, result)
    print('SCORE35', json.dumps({k: v for k, v in result.items() if k != 'definition'}), flush=True)


if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    main()
