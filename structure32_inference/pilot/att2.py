"""Same four ad-hoc attacks on the existing twophase / clean / Inject-1 TEST images (first 96) - diagnosis only."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import method as M
import pilot as P
from common import image_name, read_json
OUT = P.OUT; N = 96
rows = M.rows_of('test')[:N]
cal = read_json(M.SOURCE / 'teacher_fp/calibration_target.json'); tau = cal['threshold']
sn = np.asarray(read_json(M.SOURCE / 'carrier/key.json')['signs'], dtype=np.float64)
src = {'clean_test': M.RUN / 'test/clean', 'inject1_test': M.RUN / 'test/eta4/inject1', 'twophase_test': M.TWOPHASE_TEST}
rng = np.random.default_rng(0); rep = {}
for name, folder in src.items():
    q0 = np.load(M.RUN / f"test_scores/{name.split('_')[0]}.npz")['q'][:N] * sn
    rep[name] = {'none': P.metrics(q0, tau)}
    for att in ('jpeg50', 'blur2', 'resize50', 'noise0.05'):
        dst = OUT / 'att' / name / att; dst.mkdir(parents=True, exist_ok=True)
        for i in range(N):
            with Image.open(folder / image_name(i)) as im:
                P.attack(im.convert('RGB'), att, rng).save(dst / image_name(i))
        q = M.verifier_coordinates(dst, rows, OUT / f'scores_att/{name}_{att}.npz') * sn
        rep[name][att] = P.metrics(q, tau)
        if name == 'clean_test':
            rep.setdefault('clean_attack_shift', {})[att] = {'mean_abs_per_bit_shift': float(np.abs((q - q0).mean(0)).mean()),
                                                             'per_image_noise_std': float((q - q0).std(0).mean())}
    print('ATT2', name, json.dumps({a: {k: round(v[k], 3) for k in ('score', 'BA', 'bit24', 'tpr_tau', 'min_bit_mean')} for a, v in rep[name].items()}), flush=True)
print('SHIFT', json.dumps(rep['clean_attack_shift']))
M.write_json(OUT / 'att2.json', rep)
