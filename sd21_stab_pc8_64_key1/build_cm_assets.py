"""verifier_assets for the Janus student package (VERIFIER=cm) = the frozen SD2.1 reader + the OLD SD2.1 carrier ea4aefe8,
written in the package's cm format:  q = (f - mu) @ W  with  mu = mean,  W = basis[:, selected] / (sigmas + 1e-8)
(identical to SemanticCarrier.coordinates of the historical carrier), key = carrier signs, tau = the carrier's own 1% FPR
threshold on 5000 clean SD2.1 calibration images (teacher_fp/calibration_target.json). Nothing is refitted.
usage: build_cm_assets.py <DATA/assets>"""
import hashlib, json, shutil, sys
from pathlib import Path
import torch
sys.path.insert(0, '/var/lib/test/vllm/harness')
from semantic_carrier import SemanticCarrier

SRC = Path('/var/lib/test/sd21_stab_pc8_64_key1/source')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
c = SemanticCarrier.load(SRC / 'carrier', 'cpu')
assert c.carrier_version is None and c.medians is None, 'expected a historical-type (non-sign) carrier'
W = c.basis / (c.sigmas + 1e-8)[None, :]
g = torch.Generator().manual_seed(0)
f = c.mean + 3 * torch.randn(256, c.mean.shape[0], generator=g)
torch.testing.assert_close((f - c.mean) @ W, c.coordinates(f), rtol=1e-5, atol=1e-5)
cal = json.loads((SRC / 'teacher_fp/calibration_target.json').read_text())
carrier_sha = hashlib.sha256((SRC / 'carrier/complete.json').read_bytes()).hexdigest()
assert cal['carrier_sha256'] == carrier_sha, (cal['carrier_sha256'], carrier_sha)
carrier_sha = hashlib.sha256((SRC / 'carrier/complete.json').read_bytes()).hexdigest()
torch.save({'mu': c.mean.clone(), 'W': W.clone(), 'source': 'stability carrier (32 most VAE-cycle-stable PCs in 8..64, key_seed 1) ' + carrier_sha[:8] + ', W = basis / (sigmas + 1e-8)'},
           out / 'cm_carrier.pt')
(out / 'cm_key.json').write_text(json.dumps({'signs': c.signs.tolist(), 'carrier_sha256': carrier_sha}, indent=1))
(out / 'threshold_cm.json').write_text(json.dumps({'threshold': cal['threshold'], 'comparison': '>=', 'target_fpr': 0.01,
    'n': cal['n'], 'sigma_clean': cal['sigma_clean'], 'source': str(SRC / 'teacher_fp/calibration_target.json'),
    'carrier_sha256': carrier_sha}, indent=1))
# student prompts = COCO disjoint split written by method.py final (train/validation/test), not the Structure32 prompts
shutil.copyfile(Path('/var/lib/test/sd21_stab_pc8_64_key1/final_run/prompts.json'), out / 'prompts.json')
print('CM ASSETS OK carrier', carrier_sha[:8], 'tau', cal['threshold'], flush=True)
