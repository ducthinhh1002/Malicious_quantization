"""12 flows = 3 students (Janus-Pro-1B, BK-SDM-Small, SANA-0.6B) x 4 adaptations (full, LoRA r4, r16, r32), one at a time.

Before the flows: the teacher reference row (SD3.5 teacher test images vs clean SD3.5 test images).
Per student, once: training cache, unadapted-student images on the test prompts (its own null), scored.
Per flow: train -> generate on the test prompts -> score with the SD3.5 verifier -> metrics -> CSV row -> summary.
Every heavy stage runs in its own process (GPU memory is released) and resumes from its outputs on re-run.
Null for FPR: the unadapted student itself (same model, prompts, seeds); clean SD3.5 test images as a second null.
"""
import csv
import subprocess
import sys
import time

from common import CODE, DATA, RUNS, RESULTS, STEPS, N_TEST, STUDENTS, MODES, NAMES, SMOKE, read, write, log, run_dir
import verifier as V

PY = sys.executable
COLUMNS = ['flow', 'student', 'mode', 'bit_acc', 'TPR1pct_ge24', 'exact32', 'min_bit_acc', 'FPR_ge24_null',
           'FPR_ge24_null_clean_teacher', 'agg8_bit_acc', 'agg8_TPR1pct_ge24', 'agg8_exact32', 'agg8_FPR_ge24_null',
           'agg32_bit_acc', 'agg32_TPR1pct_ge24', 'agg32_exact32', 'agg32_FPR_ge24_null', 'null_bit_acc',
           'lpips_vs_unadapted', 'final_loss_100', 'trainable_parameters', 'train_steps', 'train_minutes', 'flow_minutes',
           'n', 'n_null', 'reader', 'null', 'images']


def stage(module, *args):
    subprocess.run([PY, '-u', str(CODE / module), *args], check=True)


def append(row):
    RESULTS.mkdir(parents=True, exist_ok=True); path = RESULTS / ('metrics_smoke.csv' if SMOKE else 'metrics.csv')
    rows = []
    if path.exists():
        with path.open(newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r['flow'] != row['flow']]
    rows.append({k: row.get(k, '') for k in COLUMNS})
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    return path


def fmt(x, pct=True):
    return '-' if x is None or x == '' else (f'{100 * x:.1f}%' if pct else f'{x:.4f}')


def show(title, m):
    log('=' * 78)
    log(f'KET QUA {title}   (TPR@1%FPR = >=24/32 bit dung, ly thuyet Binomial(32, 1/2): FPR 0.35%)')
    log(f'  tung anh : bit acc {fmt(m["bit_acc"])} | TPR@1%FPR {fmt(m["TPR1pct_ge24"])} | du 32 bit {fmt(m["exact32"])} | '
        f'FPR >=24/32 tren null {fmt(m["FPR_ge24_null"])}')
    for g in (8, 32):
        log(f'  gop {g:2d} anh: bit acc {fmt(m.get(f"agg{g}_bit_acc"))} | TPR@1%FPR {fmt(m.get(f"agg{g}_TPR1pct_ge24"))} | '
            f'du 32 bit {fmt(m.get(f"agg{g}_exact32"))} | FPR >=24/32 tren null {fmt(m.get(f"agg{g}_FPR_ge24_null"))}')
    log('=' * 78)


def teacher_row(key, tau):
    stage('verifier.py', 'score', 'teacher_wm', str(DATA / 'test_wm'))
    stage('verifier.py', 'score', 'clean_sd35', str(DATA / 'test_clean'))
    stage('verifier.py', 'lpips', 'teacher_vs_clean', str(DATA / 'test_wm'), str(DATA / 'test_clean'))
    m = V.metrics(V.coords('teacher_wm'), V.coords('clean_sd35'), key, tau)
    m.update(flow='teacher_sd35', student='SD3.5-Medium teacher', mode='teacher', reader=V.reader_kind(), null='clean SD3.5 test',
             images=str(DATA / 'test_wm'), lpips_vs_unadapted=read(RUNS / 'scores/teacher_vs_clean_lpips.json')['lpips'])
    append(m); show('TEACHER SD3.5 (tham chieu)', m)


def unadapted(student, key, tau):
    module = 'janus_student.py' if student == 'janus' else 'diffusion_student.py'
    if student == 'janus':
        stage(module, 'tokenize'); stage(module, 'generate', 'base')
    else:
        stage(module, 'cache', student); stage(module, 'generate', student, 'base')
    stage('verifier.py', 'score', f'{student}_base', str(RUNS / student / 'base/images'))
    m = V.metrics(V.coords(f'{student}_base'), V.coords('clean_sd35'), key, tau)
    m.update(flow=f'{student}_unadapted', student=NAMES[student], mode='unadapted', reader=V.reader_kind(), null='clean SD3.5 test',
             images=str(RUNS / student / 'base/images'))
    append(m); show(f'{NAMES[student]} CHUA FINE-TUNE (null cua student)', m)


def flow(index, total, student, mode, key, tau):
    t0 = time.monotonic(); name = f'{student}_{mode}'
    log('#' * 78); log(f'BAT DAU LUONG {index}/{total}: {NAMES[student]} - {mode} ({STEPS} buoc)'); log('#' * 78)
    if student == 'janus':
        stage('janus_student.py', 'train', mode); stage('janus_student.py', 'generate', mode)
    else:
        stage('diffusion_student.py', 'train', student, mode); stage('diffusion_student.py', 'generate', student, mode)
    images = RUNS / student / mode / 'images'
    stage('verifier.py', 'score', name, str(images))
    stage('verifier.py', 'lpips', name, str(images), str(RUNS / student / 'base/images'))
    m = V.metrics(V.coords(name), V.coords(f'{student}_base'), key, tau, null2=V.coords('clean_sd35'))
    p = run_dir(student, mode); trained = read(p / 'trained.json')
    train_min = (p / 'trained.json').stat().st_mtime - (p / 'trainable.json').stat().st_mtime
    m.update(flow=name, student=NAMES[student], mode=mode, reader=V.reader_kind(), null=f'{NAMES[student]} unadapted, same prompts/seeds',
             images=str(images), lpips_vs_unadapted=read(RUNS / 'scores' / f'{name}_lpips.json')['lpips'],
             final_loss_100=trained['final_loss_100'], train_steps=trained['steps'],
             trainable_parameters=read(p / 'trainable.json')['parameters'], train_minutes=round(train_min / 60, 1),
             flow_minutes=round((time.monotonic() - t0) / 60, 1))
    write(p / 'metrics.json', m); path = append(m)
    show(f'LUONG {index}/{total}: {NAMES[student]} - {mode}', m)
    log(f'Da luu vao {path}')


def main():
    key, tau = V.key_and_tau()
    plan = [(s, m) for s in STUDENTS for m in MODES]
    log(f'KE HOACH: {len(plan)} luong, {STEPS} buoc/luong, {N_TEST} anh test' + (' [SMOKE]' if SMOKE else ''))
    for i, (s, m) in enumerate(plan, 1):
        log(f'  {i:2d}. {NAMES[s]} - {m}')
    teacher_row(key, tau)
    for i, (s, m) in enumerate(plan, 1):
        if i == 1 or plan[i - 2][0] != s:
            unadapted(s, key, tau)
        flow(i, len(plan), s, m, key, tau)
        nxt = f'{NAMES[plan[i][0]]} - {plan[i][1]}' if i < len(plan) else 'khong con luong nao'
        log(f'XONG LUONG {i}/{len(plan)}: {NAMES[s]} - {m}. LUONG TIEP THEO: {nxt}')
    log(f'HOAN TAT {len(plan)} LUONG. Bang metric: {RESULTS / ("metrics_smoke.csv" if SMOKE else "metrics.csv")}')


if __name__ == '__main__':
    main()
