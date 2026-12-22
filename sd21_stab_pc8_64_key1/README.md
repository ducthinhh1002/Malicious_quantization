# sd21_stab_pc8_64_key1 — đổi key_seed 0 → 1 (stability carrier, PC 8..64)

Chạy ngày 22/12/2026 trên server H200 mới, GPU0. Thư mục này chỉ chứa code, cấu hình, log và file điểm để kiểm chứng.
Không có ảnh, checkpoint LoRA/UNet, hay PCA đầy đủ của student (xem mục "Không có trong thư mục").

## Thay đổi duy nhất so với `sd21_nocycle_fresh` (key_seed 0)

`go.sh` sửa `config.json`: `key_seed` 0 → 1. Mọi thứ khác giữ nguyên (cùng reader SD2.1 đóng băng, cùng quy tắc chọn PC:
32 PC ổn định nhất qua vòng VAE trong dải 8..64, cùng 32 PC).

**Lưu ý quan trọng:** `choose_key(candidates, 32, key_seed)` (`harness_used/semantic_carrier.py`) dùng cùng một `random.Random(key_seed)`
cho `rng.sample` (thứ tự PC) rồi `rng.choice([-1, 1])` (dấu). Vì ứng viên đúng 32 PC và cần 32 bit, đổi seed
**đổi cả thứ tự PC lẫn dấu**, không chỉ dấu. So với key_seed 0 (`source/carrier/key.json`):

- Cùng tập 32 PC.
- Chỉ 1/32 vị trí còn giữ nguyên PC.
- Dấu theo từng PC: 13/32 giữ nguyên, 19/32 bị đảo.

Nếu ý định là "giữ nguyên thứ tự, chỉ đổi dấu q" thì chạy này **không phải** thí nghiệm đó.

## Kết quả (bit-based, FPR lý thuyết 0.35% tại >=24/32 bit)

Teacher (`eval/summary.json`, `run.log`), COCO disjoint test:

| | key_seed 0 (8..64) | key_seed 1 |
|---|---|---|
| bit acc (wm) | 79.9% | 77.8% |
| >=24/32 bit (wm) | 81.4% | 72.7% |
| >=24/32 bit (clean) | | 0.2% |
| PSNR | 15.69 | 16.37 |
| LPIPS | 0.380 | 0.339 |

Student Janus-Pro-1B LoRA r4, 12500 bước (`students_janus/results/metrics_cm.csv`, dòng thứ ba; hai dòng đầu là teacher wm và clean):

| | key_seed 0 | key_seed 1 |
|---|---|---|
| từng ảnh (k1) >=24/32 | 15.2% | 2.9% (bit acc 55.9%) |
| agg8 >=24/32 | 83.4% | 6.8% (bit acc 62.3%) |
| agg32 >=24/32 | 99.8% | 9.1% (bit acc 65.6%) |

FPR >=24/32 trên null: 0.3% từng ảnh, 0.0% với agg8 và agg32. Mới có một seed khác nên chưa tách được "key này khó" khỏi nhiễu.

## Cách kiểm chứng

1. Key: `source/carrier/key.json` (`selected_pc_indices`, `signs`, `key_seed: 1`). So với key0 ở `sd21_nocycle_fresh`.
2. Verify student dùng đúng key này: `build_cm_assets.py` dựng bộ verify từ `source/carrier` của run này,
   assert `carrier_sha256` khớp `source/teacher_fp/calibration_target.json`. Kết quả: `students_janus/data/assets/cm_key.json`
   (`signs` trùng `key.json`) và `cm_carrier.pt` (mean, W theo thứ tự PC của key1).
3. Điểm từng ảnh: `students_janus/runs/scores/*.npz` (`janus_r4`, `janus_base` = null, `teacher_wm`, `clean_sd35`).
4. Điều kiện train/test: `students.sh` (Janus r4, COCO disjoint split), `students_pkg/` (code student), `code/method.py` (teacher).
5. Cách đếm bit và loss: `harness_used/semantic_sign.py`, `semantic_carrier.py`, `semantic_sign_train.py`.
6. Log: `run.log` (teacher), `students.log` và `students_janus/run.log` (student), `k1/losses.jsonl`, `refine/losses.jsonl`, `students_janus/runs/janus/r4/train.jsonl`.

## Không có trong thư mục

Ảnh (final_run, coco_clean_run, students_janus/runs/*/images), LoRA/UNet checkpoint (k1, refine), `merged_pipeline` weights,
adapter của student, và mô hình tải về. File prompts dùng chung chỉ giữ một bản (`final_run/prompts.json`).
`harness_used/` là bản harness trên server tại thời điểm chạy (`/var/lib/test/vllm/harness`, PYTHONPATH của run).
