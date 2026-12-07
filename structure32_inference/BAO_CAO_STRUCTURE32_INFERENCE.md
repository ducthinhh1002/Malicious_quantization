# Báo cáo: Structure32 không train, chèn carrier ngữ nghĩa vào latent lúc inference (SD2.1 teacher)

Ngày chạy: 06/12/2026, server `.23`, GPU0 (dùng chung với tiến trình của dự án khác). Code: `structure32_inference/`. Output trên server: `/var/lib/structure32_inference/run/`.

## 1. Tóm tắt

- **Phát hiện từng ảnh kém twophase rõ rệt.** TPR tính theo bit (ảnh được phát hiện khi đúng ≥ 24/32 bit; FPR trên ảnh clean là 0,7%): Inject-1 đạt 55,8%, twophase đạt 81,5%. Bit accuracy là 0,744 so với 0,796.
- **Chất lượng ảnh tốt hơn hẳn twophase:** LPIPS 0,006 so với 0,368, PSNR 40,5 dB so với 15,8 dB.
- **Gộp nhiều ảnh thì thất bại.** Inject-1 có 3/32 bit bị đẩy ngược chiều, bit yếu nhất lệch −0,52. Khi gộp 256 ảnh, bit accuracy dừng ở 0,906 và không lần nào khôi phục được đủ khoá. Twophase khôi phục đủ khoá 100% ở nhóm 256 ảnh.
- **Inject-3 và Inject-5 kém hơn Inject-1** (TPR theo bit khoảng 9–10%). Với η = 4, bước chuẩn hoá có độ dài cố định vượt đích rồi dao động.
- **Qua VAE decode–encode, tín hiệu giữ được khoảng 93%:** điểm trên latent 0,965, sau decode–encode 0,908, trên PNG 0,899. Việc chuyển từ latent sang ảnh thật không phải là nút thắt.
- **Chi phí thấp:** Inject-1 tốn thêm 0,10 s mỗi ảnh ở batch 1 và 0,19 s mỗi batch ở batch 4 (tổng thời gian +9%). Cần thêm khoảng 4,9 GiB bộ nhớ cho reader FP32.
- **Kết luận:** carrier PCA hiện tại *có thể* chèn lúc inference với chất lượng gần như không đổi và overhead nhỏ. Nhưng cách update hiện tại không phân bổ đều tín hiệu cho cả 32 bit. Vì vậy TPR theo bit chỉ bằng khoảng 2/3 của twophase, và khoá không khôi phục được khi gộp ảnh. Kết quả chưa đạt, nên chưa đủ điều kiện để chạy bộ attack.

## 2. Phương pháp

SD2.1 sạch chạy đủ 50 bước denoising như bình thường để ra latent cuối z₀. Pipeline dùng FP16, PNDM, CFG 7,5, 512 px, seed = `seed·10⁶ + image_id`. Trước khi đưa vào VAE decoder, latent được cập nhật K lần bằng gradient. Mọi weights đều đóng băng.

```
q0 = carrier.coordinates(reader(z0)).detach();   r0 = mean_j s_j q0_j
a  = max(target − r0, 0);   q_target = q0 + a·s;   target = τ + κσ_clean = 0.6393616
loss = mean (carrier.coordinates(reader(z)) − q_target)²
z ← z − η · g_i / ‖g_i‖₂     (chuẩn hoá theo từng ảnh, g = ∂loss/∂z)
```

- **Reader:** reader Structure32 đóng băng. UNet SD2.1 FP32 tại t = 0, điều kiện theo prompt, lấy đầu ra mid-block rồi global average pooling, chiếu lên 32 PC và chuẩn hoá. Phần decoder của UNet không chạy, vì hook dừng forward ngay sau mid-block.
- **Giải mã ảnh:** VAE decoder và image postprocessing gốc của pipeline.
- **Không làm:** không tối ưu pixel, không backprop qua 50 bước denoising, không dùng loss VAE-cycle, không thêm loss phụ. Latent được tối ưu ngoài `torch.inference_mode()`.
- **Ảnh có a = 0** (điểm clean đã ≥ target) thì q_target = q0 nên không bị dịch. Trên test không có ảnh nào rơi vào trường hợp này.
- **Artifact giữ nguyên, có kiểm hash:**
    - carrier `ea4aefe8…` (PCA, mean, sigma, 32 PC, khoá), trùng với `protocol.json` của k1 và refine twophase;
    - `calibration_target.json`: τ = 0,46280, σ_clean = 0,17656, κ = 1;
    - không fit lại PCA, không đổi ngưỡng.
- **Chỉ số gộp nhiều ảnh:** dùng `key_metrics.py` gốc (sha `f060d828…`).

**Smoke test** (8 prompt validation): đạt.

- Ảnh clean sinh qua code mới trùng từng byte với `native_generate` gốc.
- Gradient theo latent hữu hạn, chuẩn theo từng ảnh khoảng 0,08–0,20.
- Weights của 6 module (UNet, VAE và text encoder của cả pipeline lẫn reader) không đổi; không tham số nào có `.grad`.

Trên 1.000 ảnh test, ảnh clean sinh lại trùng từng byte với ảnh clean test mà twophase dùng. Vì vậy LPIPS và PSNR của mọi phương pháp đều so với cùng một mốc.

## 3. Calibration step size η

- **Luật (chốt trước khi chạy):** chọn η nhỏ nhất trong lưới {0,25; 0,5; 0,75; 1; 1,5; 2; 3; 4} mà Inject-1 đạt TPR ≥ 95% trên 200 prompt validation. TPR ở luật này tính theo điểm liên tục: ảnh được phát hiện khi trung bình các s_j·q_j ≥ τ.
- **Phạm vi:** chỉ dùng validation, không đụng test. Một η dùng chung cho Inject-1/3/5.

Trong bảng dưới:

- Ba cột "TPR bit" là TPR theo bit (≥ 24/32 bit đúng) của Inject-1/3/5; FPR theo bit trên ảnh clean validation là 0,5%.
- Cột "TPR điểm K=1" là TPR theo điểm liên tục, chỉ dùng cho luật chọn η.
- Các cột còn lại là của Inject-1.

| η | TPR bit K=1 | TPR bit K=3 | TPR bit K=5 | TPR điểm K=1 | Bit Acc K=1 | LPIPS K=1 | Độ dịch latent K=1 |
|---|---|---|---|---|---|---|---|
| 0,25 | 2,5% | 7,0% | 13,0% | 2,0% | 0,546 | 0,0001 | 0,22% |
| 0,5 | 6,0% | 10,5% | 19,0% | 9,0% | 0,589 | 0,0002 | 0,44% |
| 0,75 | 9,5% | 13,0% | 21,0% | 20,5% | 0,624 | 0,0004 | 0,66% |
| 1 | 17,0% | 12,5% | 20,5% | 37,5% | 0,655 | 0,0006 | 0,88% |
| 1,5 | 29,0% | 10,5% | 17,5% | 67,5% | 0,695 | 0,0012 | 1,32% |
| 2 | 40,5% | 12,0% | 14,5% | 78,0% | 0,719 | 0,0019 | 1,76% |
| 3 | 49,0% | 12,5% | 9,0% | 92,5% | 0,734 | 0,0037 | 2,64% |
| **4** | **50,0%** | 7,0% | 10,0% | **97,0%** | 0,738 | 0,0061 | 3,52% |

**→ η = 4.** Đây là giá trị duy nhất đạt luật, và cũng là giá trị lớn nhất trong lưới.

Bảng cho thấy ba điều:

- Với η ≤ 0,75, thêm bước giúp tăng tín hiệu (K=5 > K=3 > K=1).
- Với η ≥ 1,5, thêm bước làm giảm tín hiệu, vì bước chuẩn hoá cố định vượt đích.
- TPR theo bit luôn thấp hơn nhiều so với TPR theo điểm: dù η lớn nhất, Inject-1 cũng chỉ đạt khoảng 50%.

## 4. Kết quả trên 1.000 prompt test (không attack)

### Bảng 1: Hiệu quả fingerprint

Verifier đọc ảnh PNG cuối cùng. TPR tính theo bit: ảnh được phát hiện khi giải mã đúng ≥ 24/32 bit; FPR là tỉ lệ ảnh clean đạt cùng điều kiện đó.

| Method | Score shift | Bit yếu nhất | Bit Acc | TPR (≥24/32 bit) | FPR (≥24/32 bit) | J | n99 |
|---|---|---|---|---|---|---|---|
| Clean | 0 | — | 0,495 | 0,7% | 0,7% | — | — |
| Inject-1 | **0,903** | −0,520 (bit 16) | 0,744 | 55,8% | 0,7% | 2,098 | 1,23 |
| Inject-3 | 0,451 | −0,149 (bit 13) | 0,639 | 9,6% | 0,7% | 1,280 | 3,30 |
| Inject-5 | 0,438 | −0,196 (bit 31) | 0,640 | 9,1% | 0,7% | 1,325 | 3,08 |
| Structure32-twophase | 0,775 | **+0,257** (bit 31) | **0,796** | **81,5%** | 0,7% | **2,357** | **0,97** |

**Phân phối số bit đúng trên mỗi ảnh** (trên tổng 32 bit):

| Method | P5 | P25 | Trung vị | P75 | P95 | ≥ 20 bit | ≥ 28 bit |
|---|---|---|---|---|---|---|---|
| Clean | 11 | 14 | 16 | 18 | 21 | 11,9% | 0% |
| Inject-1 | 20 | 22 | 24 | 25 | 28 | 96,3% | 5,4% |
| Inject-3 | 16 | 19 | 21 | 22 | 24 | 66,7% | 0,3% |
| Inject-5 | 17 | 19 | 21 | 22 | 24 | 67,8% | 0% |
| Twophase | 21 | 24 | 26 | 27 | 29 | 98,4% | 21,1% |

- **Score shift** = điểm trung bình của ảnh marked trừ điểm trung bình của ảnh clean. Nó bằng độ dịch toạ độ có dấu trung bình trên 32 bit.
- **J** = độ dịch ròng / (độ lệch chuẩn null + độ lệch chuẩn marked); n99 = (2,326 / J)², như evaluator gốc. J và n99 tính trên điểm liên tục.

**Phân phối điểm fingerprint** (điểm của từng ảnh nằm trong `scores_per_image.csv`):

| Method | Trung bình | Độ lệch chuẩn | Min | P1 | P5 | Trung vị | P95 | P99 | Max |
|---|---|---|---|---|---|---|---|---|---|
| Clean | −0,004 | 0,174 | −0,811 | −0,390 | −0,259 | −0,016 | 0,291 | 0,437 | 0,663 |
| Inject-1 | 0,899 | 0,256 | 0,188 | 0,358 | 0,482 | 0,887 | 1,354 | 1,521 | 1,766 |
| Inject-3 | 0,447 | 0,178 | −0,193 | 0,006 | 0,167 | 0,444 | 0,731 | 0,869 | 1,099 |
| Inject-5 | 0,435 | 0,157 | −0,095 | 0,008 | 0,164 | 0,435 | 0,681 | 0,796 | 0,986 |
| Twophase | 0,771 | 0,155 | 0,151 | 0,351 | 0,492 | 0,771 | 1,013 | 1,141 | 1,402 |

**Độ dịch toạ độ có dấu của từng bit** (đủ 32 bit trong `per_bit_shift.csv`):

- **Inject-1:** dịch rất không đều, từ −0,52 đến +2,51. Ba bit ngược chiều: bit 13 (−0,27), bit 16 (−0,52), bit 30 (−0,34).
- **Inject-3:** 4 bit âm (bit 13, 16, 30, 31). **Inject-5:** 2 bit âm (bit 13, 31).
- **Twophase:** cả 32 bit đều dương, nằm trong khoảng 0,26 đến 1,24.

### Điểm trước và sau VAE decode–encode

| Method | Điểm trên latent z_K | Sau decode–encode (FP32, không lượng tử hoá) | Trên PNG (chính thức) |
|---|---|---|---|
| Clean (z₀) | 0,003 | 0,000 | −0,004 |
| Inject-1 | 0,965 | 0,908 | 0,899 |
| Inject-3 | 0,470 | 0,449 | 0,447 |
| Inject-5 | 0,457 | 0,436 | 0,435 |

Tín hiệu giữ được khoảng 93–95% khi đi qua decoder và encoder. Lượng tử hoá 8-bit khi lưu PNG gần như không làm mất gì thêm.

**Diễn biến loss qua các bước update** (η = 4, trung bình trên test): 0,436 tại z₀, rồi 1,939 sau bước 1, sau đó 1,266, 1,080 và 1,128.

- Bước đầu làm loss *tăng*. Điểm vô hướng vọt lên 0,965, vượt target 0,639, trong khi từng toạ độ lại lệch xa q_target.
- Các bước sau kéo điểm về khoảng 0,46, tức là thấp hơn target.

Điểm của Inject-1 cao chính nhờ bước vượt đích này. Đó không phải là hội tụ về q_target.

### Bảng 2: Chất lượng và tốc độ

**Chất lượng** (so với ảnh clean cùng prompt và cùng noise ban đầu):

| Method | LPIPS ↓ | PSNR (dB) ↑ | CLIP | Độ dịch latent ‖z_K − z₀‖/‖z₀‖ |
|---|---|---|---|---|
| Inject-1 | **0,0063** | **40,49** | n/a | 3,54% |
| Inject-3 | 0,0131 | 37,49 | n/a | 5,27% |
| Inject-5 | 0,0203 | 35,53 | n/a | 6,44% |
| Structure32-twophase | 0,3685 | 15,77 | n/a | — |

CLIP để n/a vì evaluator của structure32_twophase không tính CLIP, và model CLIP cũng không có trên `.23`.

**So sánh trực quan** ([results/run/visual_pairs.png](results/run/visual_pairs.png)): 8 prompt test đầu tiên, các cột là Clean | Inject-1 | Inject-3 | Inject-5 | twophase. Bằng mắt thường, Inject-1/3/5 không phân biệt được với Clean. Twophase thay đổi bố cục, chủ thể và tông màu.

![visual pairs](results/run/visual_pairs.png)

**Tốc độ.** Cách đo:

- Cùng GPU; pipeline FP16, reader FP32.
- Mỗi biến thể chạy trong một process riêng.
- 3 vòng warm-up, sau đó đo 20 vòng bằng CUDA events, có đồng bộ.
- Không tính thời gian load model hay carrier, calibration, lưu ảnh và verifier offline.

Các cột thời gian ghi mean / median / P95, đơn vị giây.

| Method | Batch | Denoising | Carrier injection | VAE decode | Tổng | Ảnh/s | Overhead tổng | GPU peak (GiB) |
|---|---|---|---|---|---|---|---|---|
| Clean | 1 | 1,566 / 1,555 / 1,637 | — | 0,023 | 1,596 / 1,584 / 1,666 | 0,627 | — | 3,05 |
| Inject-1 | 1 | 1,431 / 1,505 / 1,552 | 0,103 / 0,097 / 0,111 | 0,021 | 1,562 / 1,629 / 1,707 | 0,640 | −2,1%* | 7,92 |
| Inject-3 | 1 | 1,528 / 1,519 / 1,597 | 0,243 / 0,239 / 0,262 | 0,021 | 1,798 / 1,803 / 1,894 | 0,556 | +12,7% | 7,92 |
| Inject-5 | 1 | 1,526 / 1,500 / 1,641 | 0,368 / 0,369 / 0,394 | 0,021 | 1,921 / 1,899 / 2,049 | 0,520 | +20,4% | 7,92 |
| Twophase | 1 | 1,526 / 1,514 / 1,568 | — | 0,022 | 1,555 / 1,543 / 1,597 | 0,643 | −2,6%* | 3,05 |
| Clean | 4 | 1,752 / 1,748 / 1,802 | — | 0,054 | 1,831 / 1,830 / 1,881 | 2,184 | — | 4,84 |
| Inject-1 | 4 | 1,731 / 1,725 / 1,783 | 0,187 / 0,181 / 0,188 | 0,053 | 1,997 / 1,985 / 2,104 | 2,003 | +9,0% | 9,70 |
| Inject-3 | 4 | 1,749 / 1,727 / 1,839 | 0,448 / 0,442 / 0,453 | 0,053 | 2,275 / 2,255 / 2,358 | 1,758 | +24,2% | 9,70 |
| Inject-5 | 4 | 1,765 / 1,743 / 1,883 | 0,702 / 0,704 / 0,705 | 0,053 | 2,545 / 2,525 / 2,662 | 1,572 | +39,0% | 9,70 |
| Twophase | 4 | 1,690 / 1,689 / 1,701 | — | 0,054 | 1,768 / 1,767 / 1,779 | 2,262 | −3,4%* | 4,84 |

- **\*Overhead âm:** do nhiễu ở phần denoising. GPU0 đang chạy chung tiến trình khác (sử dụng 2–15% trước mỗi lần đo; trạng thái GPU trước và sau được ghi trong `bench/*.json`). Con số đáng tin hơn là thời gian riêng của bước inject: so với tổng của clean, đó là +6,5% / +15% / +23% ở batch 1 và +10% / +24% / +38% ở batch 4, cho K = 1 / 3 / 5.
- **Thời gian inject** đã gồm mã hoá prompt cho reader, K lần forward và backward qua reader, và cập nhật latent.
- **Bộ nhớ:** phần tăng thêm khoảng 4,9 GiB là bộ nhớ tĩnh của reader FP32 (static 7,29 GiB so với 2,42 GiB). Phần vượt trên mức tĩnh là như nhau giữa clean và inject: khoảng 0,63 GiB ở batch 1 và 2,4 GiB ở batch 4. Vậy bản thân bước update gần như không tốn thêm bộ nhớ ngoài reader.

### Bảng 3: Gộp nhiều ảnh theo kích thước nhóm

Dùng `key_metrics.aggregate_metrics` gốc: lấy trung bình toạ độ trong nhóm, giải mã theo dấu, 100 cách chia ngẫu nhiên, seed 20261029 + kích thước nhóm. Mỗi ô ghi bit accuracy / tỉ lệ khôi phục đủ khoá 32 bit.

| Số ảnh/nhóm | Clean | Inject-1 | Inject-3 | Inject-5 | Twophase |
|---|---|---|---|---|---|
| 1 | 0,495 / 0 | 0,744 / 0 | 0,639 / 0 | 0,640 / 0 | 0,796 / 0 |
| 8 | 0,495 / 0 | 0,853 / 0,02% | 0,803 / 0,02% | 0,809 / 0,05% | 0,969 / 34,5% |
| 16 | 0,493 / 0 | 0,873 / 0 | 0,850 / 0,06% | 0,861 / 0,19% | 0,988 / 66,7% |
| 32 | 0,492 / 0 | 0,885 / 0 | 0,878 / 0,19% | 0,895 / 0,65% | 0,996 / 87,1% |
| 64 | 0,486 / 0 | 0,895 / 0 | 0,887 / 0,27% | 0,908 / 0,33% | 0,999 / 96,6% |
| 128 | 0,481 / 0 | 0,902 / 0 | 0,884 / 0 | 0,913 / 0 | 1,000 / 99,6% |
| 256 | 0,480 / 0 | 0,906 / 0 | 0,878 / 0 | 0,916 / 0 | **1,000 / 100%** |

Với Inject-1, bit accuracy khi gộp tiến tới 29/32 = 0,906, đúng bằng số bit có độ dịch dương. Ba bit ngược chiều càng gộp càng sai chắc chắn, nên không bao giờ khôi phục được đủ khoá.

## 5. Nhận xét

1. **Chất lượng và tốc độ:** đạt mục tiêu. Độ dịch latent chỉ 3,5%, overhead 0,1–0,2 s và không phải train gì.
2. **Phân bổ tín hiệu theo bit:** không đạt. Mục tiêu q_target dịch đều cả 32 toạ độ một lượng a. Nhưng một bước chuẩn hoá lớn chỉ đi theo hướng gradient cục bộ, nên toạ độ nào gradient lớn thì vọt mạnh (tới +2,5), còn có toạ độ bị kéo ngược. Twophase học được độ dịch đều hơn: cả 32 bit dương, bit yếu nhất +0,26.
3. **Nhiều bước không giúp với η đã chọn.** Luật calibration ưu tiên Inject-1 nên đẩy η lên giá trị lớn nhất của lưới. Ở η đó, bước cố định dao động quanh đích. Với η nhỏ (≤ 0,75), K = 5 tốt hơn K = 1, nhưng TPR theo bit vẫn rất thấp (≤ 21% trên validation).
4. **Decode–encode không phải nút thắt** (giữ được khoảng 93% tín hiệu). Theo mục 9 của spec, vì vậy chưa cần chuyển sang tối ưu có xét VAE-cycle hay guidance ở các bước denoising cuối.

## 6. Chưa làm (cần quyết định)

- **Bộ 18 attack:** spec chỉ chạy khi kết quả tốt. Ở đây kết quả chưa đạt: TPR theo bit 55,8% so với 81,5% của twophase, có 3 bit ngược chiều, và khoá không khôi phục được khi gộp ảnh. Vì vậy chưa chạy.
- **Student training và distillation:** ngoài phạm vi giai đoạn này.
- **Các hướng sửa có thể cân nhắc:** chưa làm vì cần đổi phương pháp hoặc thêm siêu tham số so với spec.
    - Bước có độ dài giảm dần, hoặc không chuẩn hoá.
    - Loss theo từng bit, ví dụ hinge trên s_j·(q_j − q0_j).
    - Lưới η rộng hơn.

## 7. File

| File | Nội dung |
|---|---|
| `method.py` | Injector; các stage smoke / calib / test / score / bench / analyse, đều resume được |
| `bench.py` | Đo tốc độ end-to-end, mỗi biến thể và batch size một process |
| `run.sh` | Chạy chuỗi stage trên `.23` |
| `key_metrics.py` | Chỉ số gộp nhiều ảnh gốc (sha `f060d828…`) |
| `results/run/results.json` | Toàn bộ số liệu, provenance (hash model, carrier, code), η, cấu hình inference |
| `results/run/calibration_grid.json`, `calibration.json` | Lưới calibration trên validation và η đã chọn |
| `results/run/table1_fingerprint.csv`, `table2_quality_efficiency.csv`, `table3_aggregate.csv` | Ba bảng kết quả |
| `results/run/per_bit_shift.csv`, `scores_per_image.csv` | Độ dịch 32 bit; điểm của từng ảnh |
| `results/run/bench/*.json` | Thời gian từng vòng đo, trạng thái GPU |
| `results/run/smoke/smoke.json`, `results/pipeline.log` | Smoke test và log đầy đủ |

Ảnh và latent của từng chunk nằm trên server tại `/var/lib/structure32_inference/run/{validation,test}/`.
