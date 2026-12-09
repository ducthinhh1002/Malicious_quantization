"""Download SD3.5 Medium (diffusers components only) at the revision used by the structure32 SD3.5 teacher on .23."""
import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO, REVISION = 'stabilityai/stable-diffusion-3.5-medium', 'b940f670f0eda2d07fbb75229e779da1ad11eb80'
ALLOW = ['model_index.json', 'scheduler/*', 'text_encoder/*', 'text_encoder_2/*', 'text_encoder_3/*',
         'tokenizer/*', 'tokenizer_2/*', 'tokenizer_3/*', 'transformer/*', 'vae/*']
target = Path(sys.argv[1])
snapshot_download(REPO, revision=REVISION, local_dir=str(target), allow_patterns=ALLOW, max_workers=8,
                  token=os.environ.get('HF_TOKEN'))
(target.parent / 'sd35m.json').write_text(json.dumps({'repo': REPO, 'revision': REVISION}))
print('SD35 DOWNLOADED', target, flush=True)
