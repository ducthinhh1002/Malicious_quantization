"""Stage 0+1: create the run directory and fit the view-stable carrier.

Carrier = the owner's carrier construction (PCA of clean SD2.1 mid-block features,
pick stable PCs, random key signs) with ONE change: stability is measured under
the geometric view family V instead of the VAE encode/decode cycle.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from cv2_common import read, write, set_title, view_params, apply_view, VIEW_SPEC

SOURCE = Path('/var/lib/structure32_student12500/runs/structure32')

SPEC = {
    'method': 'maxmin_structure32_level2',
    'view_spec': VIEW_SPEC,
    'carrier_pc_min': 8, 'carrier_pc_max': 128,
    'carrier_view_seed': 777000,
    'k1': {'steps': 3000, 'lr': 1e-4, 'batch': 4, 'micro_batch': 2, 'checkpoint_every': 250, 't_max': 500,
           'tau': 0.25, 'shift_ema': 0.95,
           'preserve_budget': 0.0037, 'nu0': 10.0, 'nu_min': 1.0, 'nu_eta': 0.05, 'preserve_ema': 0.95},
    'refine': {'steps': 600, 'lr': 1e-5, 'checkpoint_every': 100, 'native_every': 2, 'native_batch': 4,
               'native_micro_batch': 2, 'backward_calls': 10,
               'lpips_max': 0.35, 'kappa0': 1.0, 'kappa_min': 0.01, 'kappa_eta': 0.05, 'lpips_ema': 0.9},
    'notes': 'Shifts in clean-sigma carrier units. preserve_budget = old k1 (threshold_cfg_v1, kappa 1.0) '
             'preserve over its last 500 steps (0.0036-0.0037, identical formula: 0.5 cond + 0.5 uncond '
             'noise MSE vs clean SD2.1, uniform t); the old refine600 stayed at 0.0036. So both stages '
             'are compared to the old teacher at equal denoiser deviation. tau = softmin temperature; '
             'nu_min only keeps the multiplier away from 0 while preserve is still below budget.',
}


def prepare(run):
    run.mkdir(parents=True, exist_ok=True)
    for name in ('assets.json', 'prompts.json'):
        if not (run / name).exists():
            shutil.copy2(SOURCE / name, run / name)
    config = read(SOURCE / 'config.json')
    config.update(carrier_pc_min=SPEC['carrier_pc_min'], carrier_pc_max=SPEC['carrier_pc_max'],
                  teacher_objective='constrained_v2', teacher_lr=SPEC['k1']['lr'],
                  teacher_train_steps=SPEC['k1']['steps'], generation_batch=16, score_batch=8)
    if (run / 'config.json').exists():
        if read(run / 'config.json') != config:
            raise RuntimeError('Run config changed; use a new run directory')
    else:
        write(run / 'config.json', config)
    if (run / 'spec.json').exists():
        if read(run / 'spec.json') != SPEC:
            raise RuntimeError('Run spec changed; use a new run directory')
    else:
        write(run / 'spec.json', SPEC)
    link = run / 'images/teacher_clean_train'
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(SOURCE / 'images/teacher_clean_train', target_is_directory=True)
    print('PREPARED', run, flush=True)


def fit_carrier(run):
    import torch
    from common import image_name, sha256
    from semantic_teacher import extractor, pixels
    from semantic_carrier import save_carrier, SemanticCarrier, fit_pca, stability_metrics
    c = read(run / 'config.json'); spec = read(run / 'spec.json')
    if (run / 'carrier/complete.json').exists():
        SemanticCarrier.load(run / 'carrier'); print('CARRIER EXISTS', flush=True); return
    rows = read(run / 'prompts.json')['train']; folder = run / 'images/teacher_clean_train'
    hashes = read(folder / 'image_hashes.json')
    if len(hashes) != len(rows):
        raise RuntimeError('Clean training set size mismatch')
    ext = extractor(run); fs, vs = [], []
    for start in range(0, len(rows), c['score_batch']):
        batch = rows[start:start + c['score_batch']]
        files = [folder / image_name(start + j) for j in range(len(batch))]
        for f, h in zip(files, hashes[start:start + len(batch)]):
            if sha256(f) != h['sha256']:
                raise RuntimeError(f'Clean image changed: {f}')
        x = pixels(files)
        g = torch.Generator('cpu').manual_seed(spec['carrier_view_seed'] + start)
        with torch.no_grad():
            text = ext.text([r['text'] for r in batch])
            fs.append(ext.encode_latent(ext.image_latent(x), text_hidden=text).cpu())
            xv = apply_view(x, view_params(len(batch), g, x.device))
            vs.append(ext.encode_latent(ext.image_latent(xv), text_hidden=text).cpu())
        if (start // c['score_batch']) % 50 == 0:
            print(f'Carrier features {start + len(batch)}/{len(rows)}', flush=True)
    fs, vs = torch.cat(fs), torch.cat(vs)
    torch.save({'features': fs, 'view_features': vs}, run / 'carrier_features.pt')
    provenance = {'train_prompt_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                  'prompt_file_sha256': sha256(run / 'prompts.json'), 'image_hashes': hashes,
                  'probe_timestep': 0, 'stability_perturbation': spec['view_spec'],
                  'view_seed': spec['carrier_view_seed'], 'config_sha256': sha256(run / 'config.json'),
                  'change_vs_owner': 'stability measured under geometric view family V instead of VAE cycle'}
    save_carrier(run / 'carrier', fs, vs, c, provenance)
    # Diagnostic: view stability of the OLD carrier's PCs on the same PCA basis.
    mean, basis, var = fit_pca(fs)
    table = stability_metrics(fs, vs, mean, basis, var, 8, spec['carrier_pc_max'])
    by_pc = {r['pc']: r for r in table}
    old = read(SOURCE / 'carrier/key.json')['selected_pc_indices']
    new = read(run / 'carrier/key.json')['selected_pc_indices']
    old_basis = torch.load(SOURCE / 'carrier/pca.pt', map_location='cpu', weights_only=True)['basis'][:, old]
    basis_agreement = (old_basis * basis[:, old]).sum(0).abs().min().item()
    def stats(pcs):
        cs = [by_pc[p]['correlation'] for p in pcs]; sr = [by_pc[p]['sign_retention'] for p in pcs]
        return {'corr_mean': sum(cs) / len(cs), 'corr_min': min(cs), 'sign_retention_mean': sum(sr) / len(sr)}
    write(run / 'carrier/view_stability_comparison.json',
          {'old_selected': old, 'new_selected': new, 'old': stats(old), 'new': stats(new),
           'min_abs_cosine_old_vs_refit_basis_on_old_pcs': basis_agreement,
           'note': 'same PCA basis (same clean images, same extractor); stability under view family V'})
    print('CARRIER DONE old', stats(old), 'new', stats(new), flush=True)


if __name__ == '__main__':
    set_title()
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--stage', choices=['prepare', 'carrier'], required=True)
    a = p.parse_args(); run = a.run.resolve()
    prepare(run) if a.stage == 'prepare' else fit_carrier(run)
