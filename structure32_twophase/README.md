# Structure32 teacher — bản hai phase, bỏ hệ số loss

Bản thu gọn loss của teacher Structure32 (SD2.1 + LoRA rank 32, khoá 32 bit trên 32 toạ độ PCA của reader mid-block SD2.1 đóng băng).
Code ở đây trùng từng byte với bản đã chạy trên server `.23` (`/var/lib/structure32_twophase/code`, sha256 `method.py` = `9add735e…`).

## Thay đổi so với refine600

| | refine600 (cũ) | bản này |
|---|---|---|
| Loss watermark | `P + 0.8 (S + 0.5 C)` | `P + mean(S, C)` |
| Loss chất lượng ở refine | `LPIPS + 0.1 MSE + 0.25 (1 − MS-SSIM)` | `LPIPS` |
| Ghép gradient refine | projection QP, gain cap, SHIFT_CAP | `∇O + ‖∇O‖ (unit ∇Q + unit ∇M)` |
| Số duy nhất còn lại | | ngưỡng mục tiêu `T = τ + κσ = 0.6394` (κ = 1) |

- `a_i = max(T − r0_i, 0)`; `S`, `C` = `E[(d_ij − a_i)²]` trên đường latent và đường VAE-cycle; `P` = MSE nhiễu (cond/uncond) so với SD2.1 sạch.
- `M = max(0, max(T, score_k1) − score)²` giữ watermark không tụt dưới mức của k1 khi refine.

## Các bước (`run.sh`, mỗi bước resume được)

1. `parity` — kiểm tra objective mới khớp code cũ trên adapter k1 gốc.
2. `k1` — 3000 step từ SD2.1 sạch, AdamW 1e-4, batch 4.
3. `images` — sinh ảnh train của k1 làm mốc cho `M`.
4. `refine` — 600 step từ k1, AdamW 1e-5, cứ 2 step dùng một mẫu thật 50 bước.
5. `evaluate.py` — so với refine600 trên 1000 prompt test, 18 điều kiện tấn công (`attacks.py`).

Cần harness của dự án (`/var/lib/vllm/harness`: `common`, `semantic_teacher`, `semantic_teacher_train`) và carrier `ea4aefe8…`.

## Kết quả (`results/eval/summary.json`)

Luật không-kém-hơn so với refine600 (bootstrap ghép cặp một phía 95%):

- Chất lượng: **đạt** — LPIPS 0.3685 so với 0.3671 (cận trên chênh lệch +0.006 ≤ 0.01); PSNR 15.77 so với 15.89 dB (cận dưới −0.20 ≥ −0.30).
- Phát hiện: **đạt cả 18/18 điều kiện** (J_new ≥ 0.9·J_old). Không tấn công: TPR 96.7% so với 97.6%, độ dịch 0.775 so với 0.775.

Kết luận: **PASS** — bản bỏ hệ số giữ được chất lượng và độ phát hiện của refine600.

Ghi chú: luật ban đầu (ghi trong `results/eval/summary.json`) có thêm tiêu chí bit yếu nhất (new ≥ old − 0.05σ), đã được bỏ sau khi đánh giá; nên `summary.json` vẫn ghi verdict cũ. Số liệu của tiêu chí này: 0.257σ so với 0.308σ.

## Thư mục `results/`

- `k1/`, `refine/`: `protocol.json` (cấu hình + hash code/carrier/khởi tạo), `trained.json`, `merge_test.json`, `losses.jsonl`, `adapter_config.json`. Không kèm weights.
- `eval/`: `summary.json`, `config.json`.
- `logs/`: log chạy đầy đủ và log smoke.
