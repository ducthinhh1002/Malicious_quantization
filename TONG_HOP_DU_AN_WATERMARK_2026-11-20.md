# Tổng hợp công việc nghiên cứu và thực nghiệm watermark

Cập nhật ngày 20/11/2026. Tài liệu tổng hợp các công việc trong dự án `Malicious_quantization` theo lịch sử trao đổi, code, báo cáo và kết quả local đã thu thập. Mục đích là giữ đủ bối cảnh để tiếp tục nghiên cứu, bàn giao và viết bài.

Các kết quả có JSON/tọa độ đi kèm được dẫn nguồn ở từng mục. Những yêu cầu từng đưa vào hàng chờ, hoặc kết quả chỉ xuất hiện trong ảnh chụp bảng lịch sử, được ghi rõ mức độ kiểm chứng. Trạng thái hoàn tất dưới đây phản ánh lần kiểm tra gần nhất trong hồ sơ, không thay cho kiểm kê trực tiếp toàn bộ server ngày 20/11.

## 1. Mục tiêu nghiên cứu

Dự án nghiên cứu khả năng watermark/fingerprint của một teacher truyền sang model student khi student học trên ảnh đầu ra của teacher.

Luồng cơ bản là

```text
Prompt → teacher có watermark → ảnh teacher
                                 ↓
                   Fine-tune student trên prompt/ảnh
                                 ↓
                 Student tự sinh ảnh từ prompt test
                                 ↓
                  Verifier của phương pháp teacher
```

Các câu hỏi đã triển khai gồm

1. Watermark có xuất hiện trên ảnh teacher và truyền sang student hay không.
2. Các phép biến đổi ảnh teacher trước khi train có làm giảm truyền watermark không.
3. Khả năng truyền thay đổi thế nào theo student architecture, LoRA rank và full fine-tune.
4. Watermark còn bao nhiêu tín hiệu sau resize, VAE/VQ tokenizer hoặc distillation autoregressive.
5. Có thể cải thiện JPEG/VQ bằng thay cấu trúc tối ưu hoặc biểu diễn carrier không.
6. So sánh phương pháp của nhóm với Stable Signature, GaussMarker, TrustMark, GROW, SERUM, RingID và các hướng bổ sung.

Đặc tả threat model ban đầu còn xét laundering ảnh bằng CtrlRegen/CtrlRegen+ trước downstream adaptation. Hồ sơ tách việc watermark bị xóa trên ảnh đã biến đổi với việc watermark không truyền được sang model học từ các ảnh đó. [Đặc tả threat model](THREAT_MODEL_radioactive_watermark_laundering.md)

## 2. Các quyết định xuyên suốt

- Teacher chính của nhóm dùng Stable Diffusion 2.1 và fingerprint semantic.
- Student diffusion đầu tiên dùng SD1.4, sau đó mở rộng SANA-0.6B, PixArt-α 512 và BK-SDM-small.
- Student autoregressive dùng Janus-Pro-1B.
- Số bit watermark và LoRA rank là hai tham số độc lập. Teacher 32 bit có thể có adapter rank32. Student dùng rank4/16/32 theo từng thí nghiệm.
- Dataset phổ biến gồm 5.000 train, 1.000 validation và 1.000 test. Lượt Janus hiện dùng 128 validation.
- Teacher watermark-training prompts phải tách student distillation prompts. Train, validation, test và calibration cần tách theo protocol từng lượt.
- Student tự sinh ảnh test. Student học ảnh teacher bị manipulation thì ảnh student được chấm nguyên bản, trừ trường hợp có chỉ định attack lên ảnh student khi đánh giá.
- Tái sử dụng teacher images, token cache, model cache và clean controls khi khớp nguồn/checkpoint/prompt/protocol.
- Dùng code student đã chạy và code watermark/verifier tác giả đã tích hợp, tránh thay bằng implementation tự suy diễn.
- Khi chọn checkpoint theo validation, dùng denoising MSE hoặc CE theo protocol. Các lượt fixed endpoint được ghi rõ.
- Các yêu cầu vận hành dùng code trong `/var/lib`, tên tiến trình dự án `VLLM::Enginecore`. Một số lượt cũ dùng cách viết hoa khác.
- Báo cáo diễn giải/PDF lưu local theo yêu cầu của anh. Server giữ code và dữ liệu chạy cần thiết.

## 3. Phương pháp của nhóm và quá trình phát triển

### 3.1. Semantic fingerprint và Full Structure

Hướng semantic dùng extractor cố định của SD2.1 để ánh xạ ảnh/prompt thành vector đặc trưng. Carrier chiếu đặc trưng lên các hướng đã chọn, chuẩn hóa và giải mã dấu theo khóa.

Có nhiều phiên bản verifier trong lịch sử

- Continuous score là trung bình tọa độ đã nhân dấu khóa.
- Sign fingerprint giải mã từng bit từ dấu tọa độ.
- Bit-match detection đếm số bit khớp khóa và so với một ngưỡng.

Các tên này cần đi cùng run cụ thể vì thay đổi carrier/centering/calibration làm thay đổi điểm.

Full Structure chứa objective nền, ràng buộc watermark và các tiêu chí chất lượng như LPIPS, pixel MSE, MS-SSIM ở phần refinement. Sau phản hồi của mentor rằng phương pháp có nhiều thành phần và siêu tham số, đã xem xét cách tổ chức lại gradient.

Ban đầu có yêu cầu thử bỏ pixel MSE và MS-SSIM. Sau đó anh sửa hướng nghiên cứu, giữ tác dụng của các tiêu chí và tìm cấu trúc phối hợp đẹp hơn. Hồ sơ nghiên cứu ngày 28/10 ghi hướng bỏ hai thành phần đã bị hủy trước khi train ablation đó. [Hồ sơ tổ chức gradient](vllm/RESEARCH.md)

### 3.2. Hướng Nash và projection

Đã nghiên cứu Nash-MTL, CAGrad và ConFIG. Hướng triển khai Nash dùng các gradient của objective nền, margin watermark và các tiêu chí chất lượng để chọn một hướng cập nhật chung trong metric tiền điều kiện Adam.

Các điểm kỹ thuật đã ghi trong code/hồ sơ

- Giải hệ số trong không gian số tiêu chí thay vì cộng loss bằng nhiều trọng số thủ công.
- Chuẩn hóa gradient và dùng Gram matrix.
- Newton FP64 có line search cho bài toán hệ số.
- Xử lý gradient bằng 0, trường hợp không có hướng giảm chung và rollback do sai số số học.
- Native step dùng displacement giải được trực tiếp, tránh đưa qua Adam/weight decay thêm lần nữa.
- Objective nền, LR, lịch native và truncated denoiser backward vẫn là các thiết lập cần khai báo.

Đây là biến thể tối ưu triển khai từ ý tưởng đã có trong literature. Chưa có một control ghép cặp đầy đủ trong tài liệu này đủ để khẳng định mọi cải thiện là do Nash. [Chi tiết phương trình và protocol](vllm/RESEARCH.md)

### 3.3. Teacher Full Structure 32 bit refine600

Teacher 32 bit chính được giữ làm mốc xuyên các lượt sau

```text
SD2.1 clean → kappa1 training 3.000 bước → refinement 600 bước
```

Adapter teacher gốc có SHA256

```text
2f9fc8d664786acfe50bf7d47c20e037a92e4cc61805524233bd7f15f365a2d8
```

Chuyển từ 8 sang 32 bit cần chọn đủ 32 PCs và cập nhật pool ứng viên ổn định, cùng calibration tương ứng. Adapter này được dùng trong các nhánh SD1.4, audit VQ và Janus refine600 gốc. [Bundle teacher](BEST_TEACHER_32bits_refine/README.md)

### 3.4. Kết quả SD1.4 32 bit lịch sử đã audit

Run `/var/lib/structure32_student12500` dùng student SD1.4 LoRA rank32, endpoint 12.500.

| Model | BA từng ảnh | BA agg32 | BA agg256 | Chấp nhận ≥24/32 từng ảnh |
|---|---:|---:|---:|---:|
| Teacher | 79,90% | 99,76% | 100% | 80,50% |
| Student SD1.4 r32 | 77,00% | 93,35% | 93,59% | 70,40% |

Cùng audit này có detector continuous score với ngưỡng riêng của teacher/student lịch sử

| Model | Ngưỡng continuous score | FPR calibration | TPR test | FPR clean test |
|---|---:|---:|---:|---:|
| Teacher | 0,4627995193 | 1,00% | 97,30% | 0,60% |
| Student | 0,4571843147 | 1,00% | 94,60% | 1,30% |

Hai bảng dùng các quy tắc quyết định khác nhau. BA 77% và TPR 94,6% có thể cùng xuất hiện vì TPR chỉ yêu cầu score vượt ngưỡng, BA đếm từng bit đúng. Ngưỡng riêng của teacher/student là thiết kế lịch sử của run đó. Benchmark mới tuân theo yêu cầu khóa ngưỡng từ clean teacher cho các students.

Một lỗi báo cáo đã được sửa là dãy teacher 79,90/99,76/100 từng bị gán thành student. [Audit số liệu và nguồn](output_analysis/structure32_fpr_audit_20261030/REPORT.md)

## 4. Robustness và manipulation

### 4.1. Các phép đã yêu cầu đo

Đã có các giai đoạn đo trực tiếp trên ảnh teacher và train student bằng ảnh teacher biến đổi

- Lật ngang.
- Rotation.
- Crop & Scale.
- Random Drop.
- Salt & Pepper.
- Gaussian Noise.
- Brightness.
- Gaussian Blur.
- JPEG.

Ban đầu còn có yêu cầu VAE, Regen-12, Regen-30, Rinse-4×8, Rinse-2×25, CtrlRegen và image-to-video theo bảng SERUM. Anh sau đó thu hẹp hướng sửa lỗi vào các biến đổi ảnh thông thường, rồi yêu cầu nghiên cứu chống attack chưa thấy trong train.

Anh cũng sửa protocol đánh giá về tham số cố định, gồm rotation cố định một góc và brightness nhân 0,7. Các giá trị thuộc bảng cũ sử dụng rotation/brightness ngẫu nhiên không được coi là cùng thí nghiệm với bảng tham số cố định.

Các nhánh train có tên rotation/crop/drop mang nghĩa manipulation lên ảnh teacher dùng làm target. Điểm teacher chấm trên ảnh đã manipulation. Điểm student chấm ảnh student tự sinh sau khi học target đó.

### 4.2. Margin từng bit qua kênh

Đã xem xét thay margin trung bình bằng mục tiêu buộc từng bit giữ dấu sau biến đổi

\[
L_{rob}=\mathbb{E}_T\frac{1}{8}\sum_j[\mu-s_jq_j(T(x_\theta))]_+^2.
\]

Ý tưởng là bit có margin tốt không bù cho bit yếu. Gradient margin mới có thể đi qua cơ chế projection và bảo toàn chất lượng hiện có.

Sau đó anh yêu cầu dừng hướng train trực tiếp trên cả bảy phép, ưu tiên khả năng chống biến đổi chưa thấy trong train. Vì vậy cần phân biệt mục tiêu proposed, pilot đã thử và phương pháp cuối của mỗi checkpoint.

### 4.3. Những bảng manipulation cũ

Nhiều bảng đã dùng payload 8 bit, số nhóm 16/64/512, hoặc payload 32 bit với ngưỡng ≥24. Các tỷ lệ không thể chuyển qua nhau chỉ bằng đổi tên cột.

Ở bảng 8 bit, đã có quy trình lấy 1.000 ảnh và chấm 5.000 nhóm lấy mẫu. 5.000 nhóm tái sử dụng ảnh, không đồng nghĩa 5.000 ảnh độc lập.

Bảng 32 bit/Janus hiện dùng 100 lần partition. Với 1.000 ảnh và agg32, mỗi partition có 31 nhóm rời nhau và bỏ 8 ảnh. Tổng 3.100 lượt nhóm vẫn dùng cùng 1.000 ảnh.

## 5. Benchmark các phương pháp công khai

### 5.1. Phạm vi và cách tích hợp

Đã xây dựng/tích hợp các phương pháp Stable Signature, GaussMarker, TrustMark, GROW, SERUM và bổ sung RingID, Tree-Ring. GenPTW được đề xuất nhưng tạm hoãn vì chưa xác minh được disjointness của checkpoint public với COCO distillation data.

Các nguyên tắc theo `baseline_guide.txt` gồm

- Watermark generation/embedding và native verifier bám code tác giả.
- Student-training dùng trainer có sẵn của nhóm.
- Các phương pháp dùng chung prompt list khi so sánh cùng protocol.
- Calibration của detector thực nghiệm lấy trên clean teacher độc lập.
- Khóa threshold trước student evaluation, không chọn ngưỡng theo student positive/test.
- Các phép mở rộng như aggregate hoặc calibrated bit-match phải ghi rõ.

Anh đã yêu cầu bỏ FID/KID khỏi bảng benchmark đang tập trung vào khả năng truyền watermark. Một số báo cáo chất lượng lịch sử vẫn chứa các metric này. [Hướng dẫn benchmark](baseline_guide.txt)

### 5.2. Native metric từng phương pháp

| Phương pháp | Metric theo hồ sơ paper/code | Ghi chú trong thực nghiệm nhóm |
|---|---|---|
| Stable Signature | Kiểm định bit-match | Có lượt chấm ngưỡng nhị thức ≤1% |
| GaussMarker | Detector fused spatial/frequency với GNR, TPR@1%FPR | Cần dùng đúng full verifier |
| TrustMark | Raw bit accuracy | Lượt gần đây có thêm detection theo bit-match calibration |
| GROW | M-ACC, đúng trọn message 16 bit | Có thêm detection score số bit khớp khóa |
| SERUM | Detector TPR@1%FPR | Dùng detector gốc và threshold clean teacher |
| RingID | Score khoảng cách có khóa | Score âm khoảng cách và threshold riêng |

SERUM và GROW báo chính trên từng ảnh. Majority vote GROW gom các bản sao trong cùng ảnh. Agg32/256 nhiều ảnh là phép mở rộng của nhóm.

### 5.3. Những chiến dịch student diffusion đã triển khai/yêu cầu

- SD1.4 clean-image distillation với LoRA r4/r16/r32 và full UNet fine-tune.
- Các mốc 12.500 và 20.000 bước theo từng campaign.
- Các nhánh manipulation-transfer cho Stable Signature, GROW, SERUM, TrustMark, RingID và các phương pháp trong benchmark.
- SANA-0.6B và PixArt-α 512 với các adaptation tương ứng.
- BK-SDM-small, gồm các nhánh baseline và teacher của nhóm.
- OOD cho phương pháp của nhóm, rồi SERUM và GROW. Sau khi không xác định được manifest cũ, anh cho phép dùng bộ OOD mới.

Một số request tạo nhiều job vào queue đã được thay đổi, tạm dừng hoặc dọn dữ liệu sau đó. Tài liệu này không gán trạng thái hoàn tất/số cuối cho toàn bộ sweep khi chưa có JSON tổng hợp đã audit.

### 5.4. Stable Signature chấm lại ngưỡng ≤1%

| Phép thử | Teacher TPR | Student SD1.4 r4 TPR |
|---|---:|---:|
| Clean | 100% | 0,20% |
| Lật ngang | 33,80% | 0,10% |
| Rotation | 99,20% | 0,80% |
| Crop | 100% | 0,10% |
| Drop | 99% | 0,10% |
| Gaussian Noise | 99,40% | 0,40% |
| Brightness | 100% | Thiếu ảnh/tọa độ sau dọn |
| Blur | 79,50% | Thiếu ảnh/tọa độ sau dọn |

Ngưỡng ≥33/48 có FPR nhị thức danh nghĩa 0,664164%, dưới giả định bit null độc lập/cân bằng. Student trong bảng ở 20.000 bước. [Kết quả audit](output_analysis/stable_signature_fpr01_20261105/RESULT.md)

### 5.5. SERUM lịch sử và lỗi loader

Hồ sơ archive SERUM cũ từng báo khoảng 2,3–3,6% ở ngưỡng teacher lịch sử, chọn checkpoint 7.500 bằng validation MSE. Archive thiếu raw images, score từng ảnh, log train và weights nên chưa thể giải thích nguyên nhân khoảng cách với các lượt mới.

Một lượt SD1.4 r4 12.500 bước ban đầu báo 10,9%. Lượt này xác nhận loader bỏ sót 256/452 tensor adapter và kết quả đã bị loại. Sau sửa loader, tái sinh và chấm đúng checkpoint cho 30,8% với threshold teacher 0,7317076325416565.

Audit ngày 06/11 có r16 cùng campaign

| Endpoint SD1.4 r16 | TPR theo threshold teacher đã lưu |
|---|---:|
| 12.500 | 81,7% |
| 20.000 | 82,9% |

Dùng threshold cũ trên cùng output mới chỉ làm giảm 0,5–0,8 điểm phần trăm trong phép kiểm tra độ nhạy đó. Chưa có bằng chứng LR/rank/thời gian train hay lỗi loader đã biết giải thích được toàn bộ kết quả 3–4% xa hơn trong quá khứ.

Paper SERUM báo SD1.4 LoRA r4 đạt 52,30% ở checkpoint chọn bằng validation loss, LR1e-5, batch8. Các lượt nhóm có rank, LR, batch và endpoint khác nên cần ghi đầy đủ thiết lập khi so sánh. [Lịch sử và kiểm chứng](output_analysis/SERUM_HISTORY_COMPARISON_20261104.md)

## 6. Các hướng cải thiện JPEG

### 6.1. Chẩn đoán và khảo sát

Anh yêu cầu đọc WOFA tại `/home/dsnlp-2/Music/wofa-dev-sinhnq`, nghiên cứu GROW và SERUM, đọc log train các lượt lỗi và tìm cách cải thiện teacher JPEG.

Trong lịch sử đã thử/đề xuất nhiều hướng gồm margin từng bit qua channel, DCT latent lặp tín hiệu, tích hợp DCT với Structure, consensus, và subspace semantic ổn định qua codec. Một số nhánh bị dừng/xóa theo yêu cầu vì không hiệu quả.

Hồ sơ JPEG ghi một nhánh DCT consensus có BA JPEG 49,69% ở 50 update cuối, gần mức 49,81% của 50 update đầu. Việc pilot giảm loss trên cùng một ví dụ chưa đủ chứng minh học xuyên prompt. Chẩn đoán này đã được ghi như thiếu sót thiết kế kiểm chứng. [Phân tích JPEG](jpeg/RESEARCH.md)

### 6.2. Nhánh DCT32 lặp tín hiệu kiểu GROW

Đây là nhánh riêng dùng progressive guidance lúc sinh ảnh SD2.1

- DCT-II trực chuẩn trên latent 4×64×64.
- Band [12,32) với ngân sách 1.600 hệ số.
- Payload 32 bit, khoảng 50 bản sao/bit.
- Teacher DDIM50, CFG7.5, guidance scale200, amplitude0,5.
- Student SD1.4 LoRA r4, 12.500 bước, học PNG teacher nguyên bản.
- Khi đo JPEG, áp JPEG25 ở bước đánh giá.

| Đối tượng | BA từng ảnh | Chấp nhận ≥24 từng ảnh | BA agg32 | Chấp nhận ≥24 agg32 |
|---|---:|---:|---:|---:|
| Teacher nguyên bản | 100% | 100% | 100% | 100% |
| Teacher JPEG25 | 99,99375% | 100% | 100% | 100% |
| Student SD1.4 nguyên bản | 79,95% | 77,1% | 91,1281% | 100% |
| Student SD1.4 JPEG25 | 76,5875% | 67,4% | 89,2469% | 100% |

Kết quả này thuộc biến thể GROW-style của nhóm. Nó dùng guidance khi sinh, độc lập với adapter Structure refine600. Chấp nhận ≥24 là ngưỡng cố định của lượt này. [Code và kết quả đóng gói](dct/README.md)

### 6.3. Structure refine600 học thêm 1.200 bước với carrier mới

Nhánh `jpeg/` giữ extractor semantic, khóa dấu 32 bit và warm-start refine600, nhưng đổi hướng carrier dựa vào stability qua JPEG25

1. Lấy 1.024 cặp clean/JPEG25 ở train.
2. Ước lượng covariance tín hiệu và covariance sai lệch JPEG.
3. Giải generalized eigenproblem để tìm subspace ít biến đổi.
4. Chọn 32 hướng, trực chuẩn hóa và decorrelate trong subspace.
5. Calibration lại cho reader/carrier mới.
6. Train adapter thêm 1.200 bước, checkpoint cuối cố định.

Trên 1.000 cặp clean validation, sign retention cũ 59,078%, mới 76,666%. Đây là độ ổn định biểu diễn trên clean pairs. Nó chưa trực tiếp chứng minh watermark recovery hoặc downstream transfer.

Teacher mới cần đi cùng carrier mới. Không dùng ngưỡng/reader của refine600 cũ để chấm tùy ý. Bundle portable tự setup, chuẩn bị input, train, sinh và đánh giá có trong `jpeg/`. [Quy trình tái lập](jpeg/README.md)

### 6.4. Đóng gói code local

Theo yêu cầu bàn giao đã có

- `jpeg/` cho teacher cải tiến codec học thêm 1.200 bước.
- `resize/` cho resize/VQ và Janus student dùng teacher codec.
- `dct/` cho progressive DCT guidance và student diffusion.
- README riêng, pin model/source, script end-to-end và kiểm tra bundle.

Các file mô tả code portable và kết quả server lịch sử cần được đọc đúng vai trò. Tái chạy trên runtime/phần cứng khác có thể khác pixel và kết quả.

## 7. Janus autoregressive và bottleneck resize/VQ

### 7.1. Đường dữ liệu

```text
Teacher SD2.1 sinh ảnh 512×512
→ Resize LANCZOS về 384×384
→ VQ tokenizer Janus tạo 576 image tokens
→ Janus học teacher-forcing trên prompt + token ảnh
→ Student autoregressive sinh 576 tokens
→ VQ decoder tạo RGB 384×384
→ Resize LANCZOS về 512×512
→ Verifier gốc của teacher
```

Thu nhỏ 512→384 phục vụ image tokenizer Janus. Phóng 384→512 phục vụ reader gốc. VQ là vector quantization, ánh xạ biểu diễn liên tục sang codebook rời rạc. Trong audit, đường hard VQ và resize được tách để đo ảnh hưởng.

Ảnh teacher qua VQ chỉ đo bottleneck biểu diễn. Thí nghiệm student còn bao gồm khả năng model AR học và tự sinh tín hiệu.

### 7.2. Cấu hình Janus các lượt gần đây

| Thành phần | Thiết lập |
|---|---|
| Model | Janus-Pro-1B |
| Model revision | `960ab33191f61342a4c60ae74d8dc356a39fafcb` |
| Source Janus commit | `1daa72fa409002d40931bd7b36a9280362469ead` |
| Update | 12.500 |
| Batch | 4 |
| Optimizer | AdamW, LR1e-4 |
| Warmup | 100 bước |
| LoRA | rank/alpha 32, 4 hoặc 16 theo nhánh |
| Targets | q/k/v/o và gate/up/down projection |
| CFG prompt dropout | 0,1 |
| Validation | 128 ảnh, CE theo checkpoint |
| Checkpoint | Mỗi 1.250 bước, có optimizer và CPU/CUDA RNG |
| Chọn checkpoint | Endpoint cuối 12.500 |
| Sinh test | 1.000 ảnh, CFG5, temperature1 |

Lượt AR xa hơn đã từng chọn checkpoint 7.500 bằng validation CE và code cũ có phần bị xóa trong cleanup. Wrapper hiện tại được dựng lại bằng model/VQ/gen_head tác giả, có smoke gradient thật. Các lượt mới dùng chung wrapper này, không khẳng định tái hiện toàn bộ trainer lịch sử đã mất. [Hồ sơ Janus codec](resize/SERVER_EXPERIMENT.md)

## 8. Audit AR và Phase A/B theo đặc tả PDF

### 8.1. Audit ảnh thực

Đã triển khai yêu cầu trong đặc tả AR Watermark Survival, gồm generate paired clean/watermarked images, resize, hard VQ, original frozen semantic reader, token IDs và tọa độ từng bit.

Preflight 128 và main audit 1.000 cặp đã hoàn tất. Manual audit có kiểm tra sample, hash ảnh, token, feature và reader. Code import trực tiếp teacher/carrier gốc và hard tokenizer/decoder Janus.

Nguồn local chính nằm tại `output_analysis/ar_shift_diagnostic/main/` và `experiments/ar_shift_diagnostic/`. [Hướng dẫn audit](experiments/ar_shift_diagnostic/README.md)

### 8.2. Phase A

Phase A phân tích shift paired watermark-clean, bias clean, variance, margin từng bit và các nhóm lỗi qua native/resize/VQ.

- Recompute cached BA đạt parity tới 1e-12.
- Nhóm bit có final VQ signed margin âm gồm 1, 10, 21, 28, 30 theo indexing của run.
- Có pointwise/simultaneous bootstrap intervals và grouping diagnostics.
- Các suy luận từ 100 partitions phải ghi rõ tái sử dụng cùng ảnh.
- Clean-centering được xem xét ở mức diagnostic, không tự đổi reader gốc.

### 8.3. Phase B oracle ảnh RGB

Anh xác nhận sửa dấu của objective thành

\[
L=\operatorname{logsumexp}(-M/\sigma).
\]

Phase B tối ưu delta RGB của ảnh qua native và VQ, reader/key/VQ cố định. Group16, microbatch1, Adam LR1/255, tối đa50 bước, kiểm tra/checkpoint mỗi5 bước. Budgets khảo sát 2/255, 4/255, 8/255.

Protocol dùng B-dev128, B-val128, B-test1.000 và clean calibration128. Các splits mới loại trùng dữ liệu audit và toàn bộ split của original run được kiểm tra tại thời điểm dựng manifest. Sau này phát hiện B-test mới giao 696 prompt với một bộ distillation train khác trong campaign COCO mới, được xử lý riêng ở mục 10.

Preflight xác nhận hard/proxy forward khớp pixel và hard token trên 4 ảnh. Backward dùng STE và surrogate resize. Đã thử ngắt thật ở step2, resume đến step5, đối chiếu delta/Adam/PNG với continuous reference. Sau sửa phần backward bicubic về CPU cho deterministic, kiểm chứng resume exact đã đạt.

Solver chọn trên B-val và khóa code/artifact trước B-test. Budget được chọn là ε=2/255. Lượt chính đã hoàn tất baseline, random matched và oracle.

### 8.4. B-test mới chấm lại theo ≥24/32

| Chỉ số sau hard VQ | Baseline | Random matched | Oracle joint |
|---|---:|---:|---:|
| BA từng ảnh | 67,19% | 67,59% | 78,41% |
| Chấp nhận ≥24 từng ảnh | 19,90% | 21,20% | 77,40% |
| BA agg32 | 84,69% | 82,60% | 96,33% |
| Chấp nhận ≥24 agg32 | 99,97% | 99,23% | 100% |
| BA agg256 | 85,62% | 85,48% | 96,88% |
| Chấp nhận ≥24 agg256 | 100% | 100% | 100% |

FPR clean của B-test ở ngưỡng cố định ≥24 lần lượt là 0,90% từng ảnh, 1,68% agg32 và 0,67% agg256. Các số này chưa được hiệu chuẩn riêng thành TPR@1%FPR cho từng cỡ group.

Oracle có PSNR trung bình 43,52dB, SSIM trung bình 0,9775 trong kết quả đã thu. LPIPS chưa được đo trong Phase B. Optional shared arm chưa triển khai. Oracle tối ưu từng ảnh RGB, chưa tạo ra một teacher mới học được toàn bộ cải thiện đó.

Các README/VALIDATION được viết giữa quá trình có thể còn dòng pending cũ. Hồ sơ kết quả cuối và lock/receipts là căn cứ cho việc hoàn tất. [Báo cáo cuối đã chấm lại](output_analysis/ar_teacher_student_recheck_20261117/REPORT.md)

## 9. Sửa cách chấm và kết luận “mất hết tín hiệu”

Trước đây trợ lý dùng tỷ lệ khôi phục toàn bộ khóa để kết luận quá mức rằng watermark mất hết sau VQ/AR. Việc suy diễn này đã được sửa.

Anh yêu cầu bỏ metric khôi phục đủ 32 bit khỏi báo cáo tổng hợp, dùng BA và chấp nhận ≥24/32, kèm FPR thực đo. Tài liệu này không dùng metric đó để đánh giá các nhánh 32 bit. Riêng M-ACC16 của GROW vẫn được nêu khi anh yêu cầu metric paper gốc.

### 9.1. Baseline teacher cũ sau VQ đã chấm lại

| Chỉ số | Từng ảnh | Agg32 | Agg256 |
|---|---:|---:|---:|
| BA | 66,91% | 83,87% | 85,50% |
| Chấp nhận ≥24/32 | 19,00% | 99,39% | 100% |
| FPR clean quan sát | 0,90% | 0,97% | 0,00% |

Đây là 1.000 ảnh của audit cũ. [Số chấm lại](output_analysis/ar_phase_ab/phase_a/baseline_old_threshold24_recheck.json)

### 9.2. Student Janus r32 của refine600 gốc đã chấm lại

| Chỉ số | Từng ảnh | Agg32 | Agg256 |
|---|---:|---:|---:|
| BA | 64,69% | 84,96% | 88,22% |
| Chấp nhận ≥24/32 | 11,20% | 99,77% | 100% |
| False acceptance Janus base | 1,00% | 1,23% | 0,00% |

Teacher nguyên bản của chính lượt distill này đạt BA80,07% và chấp nhận ≥24 là82,8% từng ảnh. Các khác biệt nhỏ với teacher audit cũ phản ánh bộ ảnh/generation context khác.

Các bảng được tính từ tọa độ reader với mean-before-decode. [Kết quả recompute](output_analysis/refine600_janus_ar_recheck/threshold24_recheck.json)

### 9.3. FPR và aggregate

- BA là tỷ lệ bit đúng, không cần ngưỡng quyết định có/không watermark.
- Detection dùng ngưỡng score hoặc số bit đúng và phải nêu cách đặt ngưỡng.
- Dưới null 32 bit độc lập cân bằng, ≥24 cho FPR danh nghĩa khoảng0,350018%. Đây là giả định lý tưởng, không bảo đảm FPR thực nghiệm.
- Ngưỡng calibration1% trên clean teacher áp cho student là một protocol đã khóa. False acceptance trên Janus base vẫn có thể khác1%.
- Ngưỡng per-image áp trực tiếp cho aggregate chưa đủ để gọi aggregate TPR@1%FPR.
- FPR0% quan sát trên ít group không bảo đảm xác suất báo nhầm thật bằng0.
- Không có cơ sở nói một run trước “đặt FPR0%” chỉ vì metric khôi phục khóa rất chặt.

## 10. Luồng oracle 5.000 ảnh → SD1.4 đã dừng

Anh từng yêu cầu sinh/tận dụng 5.000 ảnh teacher oracle để train SD1.4 full UNet và LoRA r32/r16/r4. Đã code campaign tại `/var/lib/vllm_oracle_sd14`.

Kế hoạch khi đó

- Dùng checkpoint refine600 và solver Phase B ε=2/255.
- Tái sử dụng696 ảnh oracle khớp prompt/seed từ Phase B.
- Áp oracle cho4.304 ảnh còn lại từ cache teacher cũ.
- Chạy hai GPU tạo ảnh, rồi full+r32, tiếp theo r16+r4.
- Chọn20.000 bước, giữ snapshot12.500 theo cấu hình SD1.4 lịch sử.

Đã phát hiện696 prompt B-test mới trùng bộ5.000 train student mới. Vì vậy campaign định dùng test cũ của student, đã disjoint với train. Ảnh oracle tái sử dụng và ảnh raw cache còn lại thuộc các lượt generation khác, dù cùng checkpoint. Nguồn ảnh được ghi riêng.

Luồng đã chạy một phần tối ưu RGB và được anh yêu cầu dừng để chuyển sang GROW/SERUM/RingID → Janus. Bốn student SD1.4 của campaign này chưa được xác nhận đã train. Các PID của queue/worker oracle được dừng có phạm vi, không xóa dữ liệu. [Code campaign đã dừng](experiments/oracle_sd14/README.md)

## 11. Benchmark watermark → Janus đã hoàn tất

### 11.1. GROW, SERUM và RingID r32

Mỗi nhánh dùng5.000 ảnh teacher nguyên bản có sẵn, train Janus LoRA r32 trong12.500 bước, sinh1.000 ảnh student.

| Teacher watermark | TPR teacher | TPR Janus r32 | False acceptance Janus base | FPR calibration teacher |
|---|---:|---:|---:|---:|
| GROW | 100% | 25,8% | 0,2% | 0,70% |
| SERUM | 100% | 73,4% | 0,7% | 1,00% |
| RingID | 100% | 51,6% | 0,2% | 0,98% |

Ngưỡng riêng cho từng method, cố định trước student scoring. SERUM dùng learned detector, RingID dùng negative keyed distance. GROW dùng bit-match count của native16bit decoder và calibration độc lập, là detection extension so với M-ACC paper gốc.

GROW threshold score>12 tương đương đúng≥13/16 bit. SERUM threshold0,7317076325416565. RingID threshold−72,04520724535436, đều dùng strict `>`.

GROW student còn được chấm theo yêu cầu metric gốc

| Metric GROW student r32 | Kết quả |
|---|---:|
| BA16 từng ảnh | 72,1625% |
| M-ACC16 từng ảnh | 0,50% =5/1.000 |

FPR calibration GROW dưới1% vì bit-match score rời rạc và quy tắc xử lý ties bảo thủ.

SERUM từng dừng ở verifier do thiếu matplotlib rồi scikit-learn. Đã cài dependency, xác nhận loader verifier và tiếp tục dùng1.000 ảnh đã sinh. RingID sau đó chạy đến hoàn tất. [Kết quả GROW](output_analysis/baselines_janus_20261118/grow.json), [SERUM](output_analysis/baselines_janus_20261118/serum.json), [RingID](output_analysis/baselines_janus_20261118/ringid.json)

### 11.2. SERUM và RingID Janus r4

Hai nhánh chạy song song, thay LoRA rank/alpha32 thành4, giữ protocol Janus còn lại.

| Teacher watermark | TPR Janus r4 | TPR Janus r32 | False acceptance Janus base |
|---|---:|---:|---:|
| SERUM | 59,8% | 73,4% | 0,7% |
| RingID | 38,6% | 51,6% | 0,2% |

Các điểm từng ảnh ở12.500 bước, cùng threshold teacher đã khóa. Adapter audit xác nhận r4/alpha4 và3.784.704 tham số trainable. [SERUM r4](output_analysis/baselines_janus_rank4_20261118/serum.json), [RingID r4](output_analysis/baselines_janus_rank4_20261118/ringid.json)

### 11.3. Structure refine600 Janus r4 và TrustMark Janus r16

Hai nhánh hoàn tất12.500 bước, mỗi nhánh sinh/chấm1.000 ảnh.

| Teacher → Janus | BA teacher | BA student | TPR student | False acceptance Janus base |
|---|---:|---:|---:|---:|
| Structure refine600 → r4 | 80,071875% | 64,95% | 12,9% | 1,0% |
| TrustMark → r16 | 99,952% | 54,763% | 21,9% | 1,3% |

Teacher Structure TPR82,8%, TrustMark100% ở ngưỡng tương ứng. Structure threshold score>23 tương đương≥24/32, FPR calibration0,66%. TrustMark threshold score>60 tương đương≥61/100, FPR calibration0,80%.

TrustMark dùng decoder raw100bit, ECC tắt theo benchmark gốc. Detection bit-match là phép bổ sung, BA vẫn được giữ trong kết quả. Verifier đã được sửa môi trường bằng bổ sung omegaconf và pytorch-lightning, không sửa thuật toán watermark.

Teacher của nhóm ở mục này là refine600 gốc. Campaign oracle→SD1.4 đã dừng ở mục10 không phải nguồn target của lượt này. [Structure r4](output_analysis/janus_ours_r4_trustmark_r16_20261118/ours.json), [TrustMark r16](output_analysis/janus_ours_r4_trustmark_r16_20261118/trustmark.json)

### 11.4. Structure refine600 → Janus r4 aggregate32

Cache ban đầu của lượt r4 chỉ giữ bit đã decode, nên đã đọc lại1.000 ảnh student bằng original frozen reader để lưu raw coordinates. Sau đó tính mean-before-decode,100 partitions, seed0.

| Chỉ số | Từng ảnh | Agg32 |
|---|---:|---:|
| BA | 64,95% | 84,959677% |
| Chấp nhận≥24/32 | 12,90% | 99,838710% |
| False acceptance Janus base | 1,00% | 1,225806% |

Có31 nhóm rời nhau/partition,3.100 lượt nhóm. Agg32 sử dụng ngưỡng cố định≥24, chưa calibration riêng ở1%FPR. Số được đọc trực tiếp từ kết quả chạy script `score_ours_r4_agg32.py` trên `.21` trong phiên trước. File server là `/var/lib/vllm_janus_ours_r4_trustmark_r16/ours/scores/aggregate32_recheck.json`. Bản sao JSON này chưa tải về local do gateway SSH timeout khi tổng hợp ngày 20/11.

## 12. Vận hành, lưu trữ và quản lý dữ liệu

### 12.1. Server và tài nguyên

Các lượt dùng server nội bộ `.21` và `.23`, từng kiểm tra thêm `.22`. Truy cập thông qua kết nối SSH/gateway đã được người dùng cung cấp. Không lưu private key, password hoặc API token trong tài liệu này.

Đã nhiều lần kiểm tra VRAM/util, ánh xạ PID thật của các job, log, disk filesystem và tiến độ. Các tên VLLM trùng nhau cần đối chiếu cwd, source/run directory và status thay vì suy ra từ tên hiển thị.

### 12.2. Queue, resume và checkpoint

Đã có các campaign serial và parallel, điều chỉnh GPU theo tài nguyên. User nhiều lần yêu cầu dừng hàng chờ, cho job đang chạy xong, lưu danh sách rồi resume.

Checkpoint theo từng trainer gồm weights, optimizer/scheduler, scaler khi dùng, RNG và progress. Không dùng việc chỉ load adapter làm bằng chứng rằng optimizer đã resume.

Resume Phase B đã có test interrupted-vs-continuous thực tế. Với các Janus campaign mới, wrapper kế thừa checkpoint optimizer/RNG mỗi1.250 update, reconstruct thứ tự batch từ step/epoch.

### 12.3. Dọn dữ liệu theo yêu cầu

Các đợt dọn đã được yêu cầu/ghi nhận trong lịch sử gồm

- Student autoregressive cũ, rank4 smoke/nhánh đã dừng, export thừa và một số checkpoint full-FT.
- Output/checkpoint student đã có điểm để giảm disk, giữ ảnh teacher còn phục vụ các students khác.
- Nhánh Tree-Ring, các ảnh/checkpoint PixArt, nhánh consensus và hướng JPEG không hiệu quả.
- Hai student SERUM full-FT C10/C11 cùng outputs, tổng vùng checkpoint khoảng153GB và student outputs khoảng24GB, đã dọn theo yêu cầu.
- Có yêu cầu xử lý `/var.pre-partition` và cache lớn ở `.23`. Tài liệu này không khẳng định từng file còn hay mất hiện tại khi chưa kiểm kê mới.

Teacher refine600 gốc là mốc được yêu cầu bảo vệ. Các kết quả JSON/log/report được giữ khi dọn ảnh/checkpoint theo chỉ định.

### 12.4. Repository và bàn giao

Đã thực hiện so sánh local với GitHub, tạo các bundle portable JPEG/resize/DCT và các README tái lập. Có yêu cầu chuyển các file Braintrust/eval LLM ra dự án watermark và thêm ignore cho các nhánh/outputs cũ. Không đưa các công việc eval LLM vào đóng góp khoa học của watermark.

Ảnh/checkpoint đã xóa có thể khiến một số audit lịch sử không còn chấm lại được. Các bảng như Stable Signature Brightness/Blur đã ghi rõ thiếu dữ liệu thay vì nội suy TPR từ BA. [Kiểm kê local/GitHub lịch sử](output_analysis/LOCAL_VS_GITHUB_20261113.md)

## 13. Danh mục code và hồ sơ quan trọng

| Local | Vai trò | Server lịch sử |
|---|---|---|
| `BEST_TEACHER_32bits_refine/` | Teacher Structure32 refine600 và harness gốc | `/var/lib/structure32_student12500` |
| `new_prompt_sd14/` | Prompt disjoint và trainer/student diffusion | `/var/lib/structure32_newprompts_rank32` |
| `vllm/` | Nghiên cứu/tích hợp gradient native | `/var/lib/vllm` |
| `baseline/`, `baseline_additional/` | Benchmark native methods và manipulation-transfer | `/var/lib/baseline_mentor35` |
| `jpeg/` | Structure thêm1.200 bước, carrier ổn định JPEG | `/var/lib/structure32_codec_refine` |
| `resize/`, `structure32_janus_ar/` | Janus với teacher codec | `/var/lib/structure32_janus_ar` |
| `dct/`, `dct32_janus_ar/` | DCT guidance và AR comparison | `/var/lib/dct32_janus_ar` |
| `refine600_janus_ar/` | Original Structure32→Janus r32 | `/var/lib/refine600_janus_ar` |
| `experiments/ar_shift_diagnostic/` | Paired audit native/resize/VQ | `/var/lib/ar_shift_diagnostic` |
| `experiments/ar_phase_ab/` | Phase A và oracle Phase B | `/var/lib/ar_phase_ab` |
| `experiments/oracle_sd14/` | Campaign oracle→4 students SD1.4 đã dừng | `/var/lib/vllm_oracle_sd14` |
| `experiments/baselines_janus/` | GROW/SERUM/RingID→Janus r32 | `/var/lib/vllm_baselines_janus` |
| `experiments/baselines_janus_rank4/` | SERUM/RingID→Janus r4 | `/var/lib/vllm_baselines_janus_r4` |
| `experiments/janus_ours_trustmark/` | Structure→Janus r4, TrustMark→Janus r16 | `/var/lib/vllm_janus_ours_r4_trustmark_r16` |
| `output_analysis/` | JSON, cached coordinates, audit và báo cáo local | Dữ liệu thu từ nhiều campaign |

Đường dẫn server là vị trí đã dùng trong lịch sử. Một số thư mục cũ có thể đã được dọn theo các yêu cầu cleanup.

## 14. Các vấn đề đã sửa và giới hạn còn lại

### 14.1. Các lỗi/kết luận đã được sửa

1. Gán điểm teacher32bit thành student trong một bảng cũ.
2. Diễn giải tỷ lệ khôi phục khóa rất thấp thành mất hết tín hiệu.
3. Dùng tên TPR@1%FPR cho ngưỡng bit cố định chưa calibration.
4. Loader SERUM thiếu256/452 adapter tensors, làm vô hiệu điểm10,9% của lượt đó.
5. Coi5.000 lượt nhóm là5.000 ảnh/nhóm độc lập.
6. Gọi giai đoạn tối ưu oracle RGB là sinh ảnh teacher, làm hiểu sai chi phí.
7. Dùng B-test mới để dự kiến chấm một campaign có696 prompt train trùng. Campaign đã chọn test disjoint khác trước train student.
8. Thiếu thư viện verifier trong môi trường server, được sửa khi phát hiện để resume scoring.
9. Lựa chọn sinh clean calibration mới dù đã có cache độc lập, đã chuyển sang tái sử dụng theo yêu cầu.
10. Report tải lên server ngoài ý định của anh, đã gỡ các file report mới upload và giữ bản local.

### 14.2. Những điều số liệu hiện tại chưa chứng minh

- Kết quả single-seed chưa đo biến thiên giữa nhiều lần train.
- TPR của các phương pháp khác metric phải đọc cùng verifier và threshold.
- Teacher/students khác checkpoint, rank, backbone hoặc train budget chưa tạo thành ablation đơn biến.
- 100 partitions của1.000 ảnh không cho thêm1.000 ảnh độc lập mỗi partition.
- Calibration1% trên clean teacher không bảo đảm FPR1% trên Janus base hoặc model clean-trained.
- Raw bit-match detector bổ sung cho GROW/TrustMark cần được gọi đúng là extension.
- Oracle image optimization chưa chứng minh teacher học được sự cải thiện, hoặc student học từ toàn bộ ảnh oracle khi campaign đó đã bị dừng.
- JPEG robustness của một carrier không suy ra AR/VQ transfer.
- Không đủ artifacts để replay nguyên trạng mọi run SERUM3–4% lịch sử.
- Các giá trị manipulation cũ trên ảnh chụp bảng chưa có đủ tọa độ local cần được coi là hồ sơ tham khảo.

## 15. Trạng thái tổng hợp ở lần kiểm tra cuối

| Hạng mục | Trạng thái theo hồ sơ |
|---|---|
| Teacher Structure32 refine600 gốc | Có checkpoint và dùng làm mốc |
| Audit paired1.000 ảnh qua resize/VQ | Hoàn tất, có manual audit |
| Phase A | Hoàn tất phân tích/recompute |
| Phase B baseline/random/oracle | Hoàn tất B-test, chấm lại≥24 |
| Báo cáo teacher/student cũ và Phase B | Đã xuất Markdown và PDF local |
| Oracle5.000 ảnh→SD1.4 full/r32/r16/r4 | Dừng theo yêu cầu trong giai đoạn ảnh oracle |
| GROW→Janus r32 | Hoàn tất, TPR25,8%, M-ACC16 là0,5% |
| SERUM→Janus r32 | Hoàn tất, TPR73,4% |
| RingID→Janus r32 | Hoàn tất, TPR51,6% |
| SERUM→Janus r4 | Hoàn tất, TPR59,8% |
| RingID→Janus r4 | Hoàn tất, TPR38,6% |
| Structure refine600→Janus r4 | Hoàn tất, BA64,95%, nhận≥24 là12,9% |
| Structure refine600→Janus r4 agg32 | Đã chấm, BA84,96%, nhận≥24 là99,84% |
| TrustMark→Janus r16 | Hoàn tất, BA54,763%, detection21,9% |
| GenPTW | Hoãn theo yêu cầu do dữ liệu pretrained chưa xác minh |
| Toàn bộ sweep SD1.4/SANA/PixArt/BK-SDM/OOD | Có nhiều run lịch sử, cần inventory riêng để liệt kê mọi ô đã hoàn tất |

## 16. Báo cáo và nguồn local để đọc tiếp

- [Báo cáo gộp teacher/student chấm lại](output_analysis/ar_teacher_student_recheck_20261117/REPORT.md).
- [PDF teacher/student Janus chấm lại](output/pdf/Teacher_Student_Janus_Rechecked_2026-11-17.pdf).
- [Audit teacher/student32bit lịch sử](output_analysis/structure32_fpr_audit_20261030/REPORT.md).
- [Lịch sử SERUM và loader](output_analysis/SERUM_HISTORY_COMPARISON_20261104.md).
- [Audit Stable Signature](output_analysis/stable_signature_fpr01_20261105/RESULT.md).
- [Hướng nghiên cứu JPEG](jpeg/RESEARCH.md).
- [Kết quả DCT guidance đóng gói](dct/README.md).
- [Audit AR gốc](experiments/ar_shift_diagnostic/README.md).
- [Code Phase A/B](experiments/ar_phase_ab/README.md).
- [Kết quả Janus r32](output_analysis/baselines_janus_20261118/).
- [Kết quả SERUM/RingID Janus r4](output_analysis/baselines_janus_rank4_20261118/).
- [Kết quả Structure r4/TrustMark r16](output_analysis/janus_ours_r4_trustmark_r16_20261118/).

Các con số chính của mục11.1–11.3 được đối chiếu với JSON local đã thu từ các run hoàn tất. Mục11.4 dùng output recompute đã trả về trong phiên trước, có ghi rõ file server và tình trạng thiếu bản sao local. Một số tài liệu gốc vẫn giữ từ ngữ/metric lịch sử để truy vết. Khi viết bài hoặc điền bảng mới, cần lấy định nghĩa và số từ đúng run được dẫn trong tài liệu này.
