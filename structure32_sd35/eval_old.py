"""Score the SD3.5 teacher trained against the SD2.1 reader (refine600, images/wm_test) with the new SD3.5 verifier.

Same verifier, carrier, threshold and test prompts as evaluate35; clean reference = images/clean_test.
Output: v35/eval/sd21teacher_refine600_wm_test.json
"""
import json
import os

os.environ['S32_VERIFIER'] = 'sd35'
import torch  # noqa: E402
import method as M  # noqa: E402
from common import read_json, write_json, sha256  # noqa: E402


def main():
    from report import wilson
    from semantic_carrier import SemanticCarrier
    from reader35 import FEATURE
    carrier = SemanticCarrier.load(M.RUN / 'carrier', 'cuda')
    calibration = read_json(M.calibration_path())
    rows = M.prompts()['test']
    reader = M.reader_only()
    q = {k: M.coordinates35(reader, carrier, folder, rows)
         for k, folder in (('clean', M.ROOT / 'images/clean_test'), ('wm', M.ROOT / 'images/wm_test'))}
    signs = carrier.signs.cpu()
    score = {k: (v * signs).mean(-1) for k, v in q.items()}
    match = {k: ((v >= 0) == (signs > 0)).sum(1) for k, v in q.items()}
    thr, n = calibration['threshold'], len(rows)
    tp, fp = int((score['wm'] >= thr).sum()), int((score['clean'] >= thr).sum())
    result = dict(
        verifier='SD3.5 Medium reader (reader35.py)', feature=FEATURE, carrier=sha256(M.RUN / 'carrier/complete.json'),
        teacher='SD3.5 teacher trained against the frozen SD2.1 reader, refine600 (ROOT/refine)', images='ROOT/images/wm_test',
        threshold=thr, tpr=tp / n, tpr_wilson95=wilson(tp, n), fpr_clean_test=fp / n, fpr_wilson95=wilson(fp, n),
        mean_score=dict(clean=float(score['clean'].mean()), wm=float(score['wm'].mean()),
                        shift=float((score['wm'] - score['clean']).mean())),
        per_image_bit_accuracy=dict(clean=float(match['clean'].float().mean() / 32), wm=float(match['wm'].float().mean() / 32)),
        ge24of32=dict(clean=float((match['clean'] >= 24).float().mean()), wm=float((match['wm'] >= 24).float().mean())))
    write_json(M.RUN / 'eval/sd21teacher_refine600_wm_test.json', result)
    print('EVAL_OLD', json.dumps(result), flush=True)


if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    main()
