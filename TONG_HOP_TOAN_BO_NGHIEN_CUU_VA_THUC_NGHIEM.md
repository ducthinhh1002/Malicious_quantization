# Tổng hợp quá trình nghiên cứu, triển khai và thực nghiệm

**Ngày lập:** 20/11/2026.  
**Dự án:** Malicious_quantization và các nhánh nghiên cứu watermark/radioactivity phát triển từ dự án.  
**Nguồn:** lịch sử trao đổi, code, README, JSON kết quả và báo cáo hiện có trong workspace.  
**Phạm vi:** tổng hợp các hoạt động có bằng chứng trong những nguồn trên; không phải danh sách đầy đủ mọi công việc ngoài cuộc trò chuyện. Không chứa mật khẩu, private SSH key hoặc token.

## 1. Toàn cảnh: mục tiêu đã phát triển như thế nào

Công việc đi qua bốn giai đoạn lớn:

1. **Malicious quantization:** kiểm tra việc lượng tử hóa mô hình sinh ảnh có thể làm suy giảm watermark trong khi giữ chất lượng hay không. Đối tượng ban đầu gồm AquaLoRA và Stable Signature, sau đó thử SleeperMark.
2. **Radioactive watermark và data laundering:** chuyển sang câu hỏi watermark trong ảnh teacher có truyền sang model mới khi model đó chỉ học ảnh/caption hay không; phép biến đổi ảnh trước train có chặn quá trình truyền này không.
3. **Xây dựng watermark native trong diffusion teacher:** phát triển semantic fingerprint, Projected native, Structure margin và các biến thể để watermark nằm trong trọng số/adapter teacher, tăng khả năng truyền qua student LoRA.
4. **Mở rộng và kiểm chứng:** nâng payload từ 8 lên 32 bit, đánh giá aggregate, đổi nguồn prompt, đổi kiến trúc student, khảo sát JPEG/VAE/VQ, thử Janus autoregressive, DCT guidance và so sánh các watermark công khai.

Song song là công việc kỹ thuật: chuẩn hóa môi trường, orchestration một lệnh, lưu checkpoint đầy đủ, resume, thống kê, báo cáo PDF có ảnh, triển khai server, quản lý dung lượng và đánh giá một số repo khác.

**Phân biệt xuyên suốt:** tấn công watermark bằng lượng tử hóa, thiết kế watermark mới, robustness của ảnh, và radioactivity qua học student là các bài toán khác nhau. Kết quả của một bài toán không tự chứng minh bài toán còn lại.

## 2. Những khái niệm và metric đã làm rõ

### 2.1. Rank, số bit và precision

- **LoRA rank 4/16/32:** kích thước không gian cập nhật adapter; liên quan dung lượng học.
- **Payload 8/32/48 bit:** độ dài thông điệp watermark.
- **FP16/BF16/FP32:** precision tính toán hoặc lưu trọng số.
- **W4A16:** trọng số lượng tử 4 bit, activation 16 bit; không đồng nghĩa LoRA rank 4.
- **Codes int8 trong artifact:** không tự chứng minh inference sử dụng kernel INT8/INT4. Dequantize sang float rồi chạy vẫn là inference mô phỏng lượng tử hóa.

### 2.2. Các mức đánh giá watermark

1. **Bit accuracy (BA) từng ảnh:** tỷ lệ bit đúng, sau đó trung bình trên các ảnh.
2. **Exact message/full-key recovery:** tỷ lệ ảnh/nhóm khôi phục đúng toàn bộ bit.
3. **TPR tại ngưỡng:** tỷ lệ ảnh có score vượt ngưỡng đã quy định.
4. **Acceptance ≥24/32:** quy tắc cho phép tối đa 8 bit sai. Không đồng nhất với exact32/32.
5. **Aggregate:** trung bình tọa độ liên tục của nhiều ảnh rồi giải mã dấu; với DCT dùng quy tắc aggregate của reader DCT.
6. **FPR:** tỷ lệ ảnh/nhóm clean cũng vượt quy tắc nhận diện. Cần đo theo đúng phân phối đối chứng và kích thước nhóm.

Một lỗi diễn giải lịch sử đã được phát hiện: trường `bit_accuracy` trong một số report semantic cũ tính **sign(mean(coordinates)) trên cả tập**, không phải BA trung bình từng ảnh. Khi tổng hợp phải tính lại từ tọa độ gốc.

### 2.3. Chất lượng ảnh

- LPIPS: khác biệt cảm nhận so với ảnh paired reference; thấp hơn là gần reference hơn, không trực tiếp chấm vẻ đẹp.
- PSNR/MSE: khác biệt pixel.
- SSIM/MS-SSIM: tương đồng cấu trúc; không bảo đảm tay, mặt hay bố cục đúng.
- FID/KID: so phân phối với tập tham chiếu. Trong nhiều run tham chiếu là **ảnh clean teacher**, không phải ảnh COCO thật.
- CLIP: mức tương thích ảnh–prompt; nhiều script dùng `2.5 × max(cosine,0)`, không được nhầm với cosine chưa nhân hệ số.
- FID phụ thuộc số mẫu; KID âm nhỏ có thể xảy ra với estimator. Không sửa số để làm bảng đẹp.

## 3. Giai đoạn đầu: quantization attack watermark

### 3.1. Script và đối tượng

Điểm khởi đầu là `run_malicious_quantization_watermarks.sh`, sau đó phát triển `run_blind_quantization.sh` và `run_blind_suite.sh`. Code chính dần được chuyển vào `src/`, launcher giữ ở root để chỉ cần bash.

Các watermark được khảo sát/thử gồm:

- AquaLoRA: cần xác minh checkpoint, fusion LoRA và bit accuracy trước attack.
- Stable Signature: watermark chủ yếu nằm ở decoder VAE; dùng decoder/key/extractor công khai phù hợp.
- SleeperMark: phát triển thêm hướng attack UNet và các phương án residual/QAT/search.

### 3.2. Môi trường và lỗi đã xử lý

- Lỗi import `FLAX_WEIGHTS_NAME` giữa Diffusers và Transformers cho thấy dependency không tương thích.
- Kiểm tra toàn bộ import, Torch/TorchVision binary và GPU trước khi chạy nặng.
- Có cấu hình dùng Torch 2.7.1 CUDA 12.8, TorchVision 0.22.1, Diffusers 0.35.1; từng giai đoạn khác có pin riêng, không coi một bộ version là mặc định cho mọi nhánh.
- Thiết kế môi trường thay đổi theo yêu cầu: từ mong muốn tự setup cách ly sang dùng Conda chuẩn bị trên login node để job scheduler dùng lại; các launcher đời sau có cơ chế bootstrap riêng.
- `WMQ_CHECK_ONLY=imports` là preflight import, không chạy attack đầy đủ.
- Lỗi `cannot convert float NaN to integer` trong refinement được nhận diện là vấn đề numerical/runtime cần guard, rollback và ghi audit, không thể sửa bằng ép kiểu tùy tiện.

### 3.3. Làm baseline đáng tin hơn

Các yêu cầu được đưa vào luồng triển khai/review:

- Xác minh AquaLoRA sạch trước quantization; mốc clean BA 0.773 là cảnh báo baseline yếu, chưa thể quy nguyên nhân cho attack.
- Tách grid search khỏi gradient refinement; đếm update hợp lệ, nonfinite/skipped và fallback quality/NMSE.
- So cùng prompt/seed, bit, thành phần quantize và điều kiện chất lượng.
- Khảo sát Q-Diffusion, AdaRound/BRECQ; xem W4A16 là baseline giữ chất lượng phù hợp hơn việc so 2 bit một nhóm với 4 bit toàn model.
- GPTQ/AWQ được xem xét nhưng không mặc định coi là thay thế trực tiếp tối ưu cho UNet/VAE diffusion.

**Giới hạn:** các đề xuất từ literature không được coi là đã implement/chạy chỉ vì từng xuất hiện trong kế hoạch. Cần đọc code/run cụ thể để xác định backend và phương pháp thực sự.

### 3.4. Blind harness và tính hợp lệ khoa học

Các file quan trọng gồm `wmq_blind.py`, `prepare_marked_fixture.py`, `prepare_owner_evaluator.py`, `evaluate_blind_watermark.py` và launcher tương ứng trong `src/`/bản lưu lịch sử.

Những vấn đề đã được review và gia cố:

- Pin SHA256 rồi verify trước load decoder/extractor; không chỉ tính hash để ghi provenance.
- Tránh race khi publish fixture bằng lock và thao tác atomic.
- Đọc label động từ manifest thay vì hardcode đúng ba nhánh.
- Kiểm tra ngưỡng binomial có thể đạt được với độ dài key và FPR đã chọn.
- Phân tách owner evaluator khỏi search, frozen selection và kiểm tra test leakage.
- Kiểm tra watermark reference trước diễn giải suppression; key sai có thể làm BA gần 50% và tạo kết luận giả.
- Thêm Wilson CI, paired bootstrap, profiling bootstrap paired giữa các layer.
- Chuẩn hóa SSIM Gaussian 11×11, sigma 1.5; đồng bộ CUDA khi đo thời gian.
- Lưu DOF mà mỗi method thực sự tối ưu và chi phí tính toán; không gọi so sánh khác budget là hoàn toàn công bằng.

Pilot blind ban đầu dùng **pseudo-target làm mờ**, không có ownership gradient thật. Nó kiểm tra giả thuyết mù về độ mong manh watermark, chưa phải OS-MQ hoàn chỉnh. Export codes lượng tử thật cũng chưa đủ cho claim real-backend latency/memory.

### 3.5. Kết quả và diễn giải đã rút ra

- Reference Stable Signature từng đạt 99/100 detected; nhánh benign cũng 99/100 không có nghĩa attack phá được một ảnh, vì ảnh đó vốn đã không detect từ trước.
- Một số nhánh natural residual/fine-tuning làm giảm detection rõ hơn nhưng bị quality gate loại. Điều này dẫn đến báo Pareto evasion–quality thay vì chỉ winner pass/fail.
- Natural residual W4 có thao tác lượng tử nhưng phải tách tác dụng của fine-tuning dữ liệu tự nhiên, residual và lượng tử bằng ablation; không thể gán tất cả hiệu quả cho quantization.
- Nhánh full FP32 fine-tune là đối chứng, không phải quantization-only attack.
- Có nhiều sweep preservation-weight, SSIM, số bước 1.000→2.000 và điều chỉnh chuẩn hóa loss.
- Người dùng yêu cầu không dừng vì metric kém: chuyển nhiều quality gate thành cảnh báo/report. Vẫn cần dừng khi artifact sai hash, NaN không xử lý được hoặc lỗi runtime để tránh báo sai.

Nguồn lịch sử quan trọng: `survey/`, các review run tháng 9, `src/` và các output đã lưu. Không dựng một leaderboard chính thức từ các pilot khác protocol.

## 4. Radioactivity và threat model laundering

Spec trung tâm: `THREAT_MODEL_radioactive_watermark_laundering.md`, phiên bản 09/10/2026.

Pipeline nghiên cứu:

```text
Teacher có watermark → ảnh/caption
                       ↓
            biến đổi/laundering trước train
                       ↓
             student sạch được adaptation
                       ↓
        student tự sinh ảnh → owner verifier
```

Ba câu hỏi được tách riêng:

- Watermark còn trên chính ảnh đã bị biến đổi không?
- Watermark có truyền qua học student từ ảnh gốc không?
- Nếu ảnh train đã laundering, watermark có còn truyền không, trong khi utility vẫn giữ?

SERUM và CtrlRegen/CtrlRegen+ là điểm khởi đầu của threat model. Những mức robustness được paper báo không tự chuyển thành kết quả local; các claim paper cần đọc nguồn gốc riêng.

## 5. BitMark, SERUM và các student LoRA

### 5.1. BitMark → LoRA

Tạo nhánh `bitmark_lora/`, launcher `run_bitmark_lora.sh`, dùng source/checkpoint tác giả thay vì tự viết lại model watermark.

Mục tiêu: xem radioactivity bị giới hạn bởi adapter nhỏ, scope attention-only hay khác biệt kiến trúc teacher/student.

Công việc kỹ thuật gồm:

- Source/checkpoint và môi trường có provenance.
- Log và run persist cạnh code trên Drive, thay vì để toàn bộ trong `/content` dễ mất khi Colab ngắt.
- LoRA rank sweep; attention so với attention+convolution; full UNet control.
- Đo validation denoising loss theo checkpoint; test riêng.
- CLIP/FID/KID và phát hiện watermark.

BitMark có bối cảnh autoregressive trong các thực nghiệm được bàn; không được gọi mọi lượt BitMark-local là diffusion teacher. Sau đó phát triển luồng SERUM với teacher diffusion để tách câu hỏi này.

### 5.2. SERUM teacher diffusion → SD1.4

Tạo `run_serum.sh`; teacher SD2.1, student SD1.4. Thử rank16/32 attention, rank16/32 attention+conv, DoRA và full UNet; milestones 2.500/5.000/7.500 của cùng quá trình train.

Lượt đã phân tích có các số sau, dùng một trong hai ngưỡng clean-family được đóng băng:

| Student | TPR ngưỡng clean teacher | TPR ngưỡng clean student | FID | CLIP |
|---|---:|---:|---:|---:|
| SD1.4 chưa train | 0,5% | 0,5% | 50,68 | 0,7822 |
| Attention r16 | 2,3% | 2,4% | 50,88 | 0,7842 |
| Attention r32 | 2,9% | 3,2% | 50,74 | 0,7846 |
| Attention+conv r16 | 3,1% | 3,4% | 51,20 | 0,7858 |
| Attention+conv r32 | 3,6% | 3,9% | 51,56 | 0,7863 |
| DoRA attention+conv r32 | 3,2% | 3,9% | 51,54 | 0,7859 |
| Full UNet | 83,6% | 84,1% | Xem report | Xem report |

Teacher có watermark trong lượt tương ứng đạt khoảng 100% detection. Cột “ngưỡng teacher” nói về **nguồn ảnh sạch để đặt threshold**, không phải teacher chỉ đạt 3%.

Điểm rút ra:

- LoRA chỉ tăng khoảng 1,8–3,1 điểm phần trăm so với unadapted trong bảng này.
- Full UNet học tín hiệu mạnh hơn nhiều, nhưng tham số/compute/LR không bằng LoRA.
- Chưa có clean-trained matched control nên không tách hoàn toàn hiệu ứng fine-tuning chung.
- SERUM detector output là score/probability, không mặc định có decoded bit accuracy.
- Không được coi số trong paper, ví dụ 52,3%, là benchmark trực tiếp nếu khác teacher/student/protocol.

Nguồn: `EXPERIMENT_REPORT_SEED0_2026-10-11_EN.pdf` trong `report/`, các result ZIP đã phân tích và `output_analysis/serum_*`.

### 5.3. Tranh luận cơ chế SERUM và chuyển sang watermark native

Mentor đặt câu hỏi: SERUM tối ưu special input/key ở teacher, không nhất thiết thay trọng số teacher; student không nhận special input thì vì sao có watermark?

Phân biệt đã làm rõ:

- Teacher cần trigger để tạo ảnh mang tín hiệu là một cơ chế sinh ảnh.
- Student có thể học thống kê từ ảnh đó mà không biết trigger; mức học được là câu hỏi thực nghiệm.
- Full fine-tuning truyền mạnh không chứng minh LoRA cũng truyền mạnh.

Yêu cầu mới là watermark có thể được tích hợp vào **trọng số teacher**, sinh bình thường với prompt/noise thông thường. Điều này dẫn đến `new_watermark/`, các thử nghiệm reader/teacher và semantic fingerprint.

## 6. Các hướng watermark tự phát triển trước Structure

Các nhánh lịch sử gồm BitGreen, LCF, LALT, native UNet, semantic relation fingerprint và reader repairs. Tài liệu nằm trong `survey/`, `new_watermark/`, `t2ifing_radioactive/` và archive.

Các vấn đề từng được quan sát/đặt giả thuyết:

- Teacher cần có tín hiệu đủ mạnh trước khi nghiên cứu transfer.
- Reader thay đổi giữa các lần eval làm score không so sánh được; chuyển sang cố định reader/carrier/threshold.
- Tín hiệu có thể yếu đi qua VAE encode/decode, resize hoặc do student clean VAE.
- Attention-only không nhất thiết biểu diễn tốt tín hiệu cần convolution.
- Tăng step không bảo đảm tăng radioactivity; optimizer/RNG reset làm warm continuation khác exact resume.
- Cần đo utility và clean controls, không chỉ tăng score.

Không gán một con số thành công chung cho các nhánh này: nhiều lượt là pilot, diagnostic hoặc đã dừng; source và kết quả cần đọc theo từng manifest.

## 7. Semantic fingerprint, kappa và baseline trong result_vast

Bản `threshold_cfg_v1` dùng continuous semantic score, carrier PCA và key dấu. Teacher được huấn luyện để đẩy score qua ngưỡng clean cộng margin kappa.

Trong `t2ifing_radioactive/result_vast/RESULT.md`:

| Teacher kappa | LPIPS validation | CLIP watermark | Được chọn trong run cũ |
|---|---:|---:|---|
| 1 | 0,48800 | 0,78587 | Không |
| 1,5 | 0,52049 | 0,77818 | Không |
| 2 | 0,54189 | 0,77279 | Có |

Teacher k2 được chọn trong bảng test cũ đạt detection100%, FID79,634; student LoRA r32+conv99,7% detection, FID62,676. **Các số test đó không phải của teacher k1.**

Bản Semantic Sign/RSSF tiếp theo thử margin0,1/0,2/0,3, detection analytic99,8–100%, nhưng LPIPS khoảng0,407–0,438 và CLIP drop vượt gate. Pipeline khi ấy dừng do quality gate. Ngưỡng analytic binomial không đồng nhất với empirical TPR@1%FPR.

Các run k1 về sau dùng nguồn/checkpoint và cấu hình riêng; không đồng nhất mọi folder có chữ k1 thành một thí nghiệm.

## 8. Projected native

Nhánh `project_native/` hướng tới bảo toàn ảnh trong khi giữ watermark đủ mạnh để truyền.

### 8.1. Verifier cố định

- Reader là SD2.1 sạch đóng băng VAE, UNet và text encoder.
- Ảnh được VAE encode; latent qua UNet tại t=0, có prompt tương ứng.
- Lấy UNet mid-block activations, global average pooling, PCA và chuẩn hóa theo độ lệch chuẩn clean.
- Chọn một số tọa độ ổn định và key dấu.
- Reader hiện **cần prompt tương ứng**, không phải verifier ảnh-only bất kỳ.

Với tọa độ q và key k, continuous score là trung bình `k_j*q_j`. Bit decode dựa vào dấu từng tọa độ. Reader không được cập nhật riêng cho từng student.

### 8.2. Teacher và optimizer

- Base teacher SD2.1 của Manojb; warm start k1 checkpoint3.000.
- Adapter UNet rank32 attention+conv.
- Refine600 bước, batch4, LR1e-5.
- Native generation PNDM50, CFG7,5; gradient đi qua phần cuối sampler để tiết kiệm bộ nhớ.
- Chất lượng có LPIPS và pixel loss.
- Bảo vệ watermark bằng margin score tham chiếu.
- Projection/QP điều chỉnh displacement AdamW để thỏa ràng buộc tuyến tính cục bộ của các mục tiêu.

Projection không phải bảo đảm toàn cục cho ảnh/score phi tuyến.

### 8.3. Kết quả đã phân tích

| Đối tượng | TPR test | LPIPS student/validation teacher theo nguồn | FID test | CLIP test |
|---|---:|---:|---:|---:|
| Teacher Projected | Xem report | 0,37176 validation | 41,576 | 0,78365 |
| Student7.500 | 79,2% | 0,52222 | 53,358 | 0,78534 |

Có một run Projected student10.000 cũ đạt82,1% TPR, nhưng chạy lại với optimizer/RNG khác; không gọi là exact continuation của7.500.

Report chính: `report/Report_Projected_native_20261026.pdf` và `project_native/`.

## 9. Full Structure margin native: nhánh 8 bit

### 9.1. Cải tiến teacher

Teacher Structure cũng warm start từ k1 checkpoint3.000, không phải nối từ teacher Projected đã refine.

Giữ loss gốc và bổ sung:

```text
L_quality = LPIPS + 0.1*pixel_MSE + 0.25*(1-MS-SSIM)
L_margin_i = [max(target_i - score_i, 0)/sigma_clean]^2
```

- Native update mỗi2 bước, batch4, microbatch2.
- Target từng ảnh là max(score ảnh k1 tham chiếu, tau+sigma_clean).
- Bình phương deficit khiến ảnh mạnh không bù ảnh yếu.
- Gradient quality/margin cân bằng theo norm gradient gốc, giới hạn gain.
- Giữ projection step cho original loss, margin deficit và native quality.
- Refine600 bước; không dùng student gradient trong vòng teacher này.

### 9.2. Teacher, dữ liệu và student

Teacher sinh5.000 ảnh train,1.000validation,1.000test; 512×512, PNDM50/CFG7,5. Student SD1.4 sạch chỉ học ảnh/caption bằng denoising MSE; không biết key, không có owner loss và không nhận trọng số teacher.

Teacher test đạt999/1.000 detected =99,9%. Validation998/1.000 =99,8%. Teacher FID41,819; KID0,000389; CLIP0,783984; LPIPS validation0,373096; MS-SSIM test paired0,674557.

Teacher gần như ngang Projected về quality; không đồng nghĩa ảnh gần như nguyên bản. So với k1 cũ trong result_vast, LPIPS0,488→0,373 thấp hơn khoảng23,5%, nhưng provenance hai lượt không hoàn toàn được kiểm soát như một ablation.

### 9.3. Student 7.500, continuation10.000 và train mới12.500

| Student | TPR test | LPIPS | FID | CLIP | Diễn giải |
|---|---:|---:|---:|---:|---|
| Structure 7.500 | 87,4% | 0,51656 | 52,7355 | 0,78890 | Chọn validation MSE |
| Nối weights đến10.000 | 86,4% | 0,54793 | 53,8505 | Xem report | Optimizer/RNG mới, không exact resume |
| Train mới12.500 cooldown | 91,1% | 0,52882 | 52,8958 | 0,78626 | Fresh student, lịch/sampler định trước |

Lịch12.500: batch4, FP16, rank32attention+conv, seed0; LR1e-4 đến7.500, cosine xuống2e-5 tại12.500.5.000ảnh/batch4 tương ứng1.250updates/epoch, tổng10epochs.

Snapshots7.500/10.000/11.250/12.500; chọn minimum validation denoising MSE, không chọn bằng watermark/test. Kết quả chọn12.500, MSE 0,1473566. TPR91,1% có WilsonCI95%89,17–92,71%; điểm ước lượng vượt90%, cận dưới chưa vượt90%.

Full-state checkpoints lưu adapter, AdamW, scheduler, scaler, RNG và data-order identity mỗi1.250 bước. Kết quả student12.500 không được quy tất cả cho “thêm5.000steps” vì đồng thời có fresh initialization/data-order protocol và LR schedule.

Nguồn: `structure_margin_native/`, `structure_student12500/`, PDF Structure trong `report/` và evidence ở `output_analysis/structure_margin_report_20261026/`.

## 10. Ablation student LoRA rank 4 và aggregate 8 bit

Tạo `structure_student_rank4/` riêng, cùng teacher/data/schedule12.500 như rank32; thay rank32→4. Rank khác làm thay shape và tiêu thụ RNG khác, nên không gọi là bitwise paired initialization hay equal-FLOPs.

| Metric test | Rank4 | Rank32 |
|---|---:|---:|
| TPR | 80,5% | 91,1% |
| LPIPS | 0,51000 | 0,52882 |
| FID | 51,975 | 52,896 |
| CLIP | 0,78497 | 0,78626 |

Rank4 có3.324.064trainableparameters; train12.500 hoàn tất, chọn checkpoint12.500 bằng validationMSE. TPRCI95%77,93–82,84%.

Tính lại từ tọa độ: rank4 đúng6.886/8.000bits, BA86,075%; exact8/8 đạt310/1.000ảnh=31%. Aggregate cả1.000ảnh đúng8/8.

### Aggregate theo ngân sách ảnh

5.000 nhóm ngẫu nhiên mỗi mức trung gian, lấy không hoàn lại trong nhóm; nhóm khác có thể dùng lại ảnh. Mức1 dùng toàn bộ1.000ảnh riêng lẻ, mức1.000 chỉ một group.

| Ảnh/nhóm | BA rank4 | Exact8/8 rank4 |
|---:|---:|---:|
| 1 | 86,075% | 31,00% |
| 2 | 91,535% | 49,60% |
| 4 | 95,920% | 71,88% |
| 8 | 98,385% | 87,68% |
| 16 | 99,6925% | 97,58% |
| 32 | 99,965% | 99,72% |
| 64 | 100% | 100% |
| 128 | 100% | 100% |

Clean group 64 khớp cả8bits ở0,04% nhóm trong phép thử này. Không gọi đây là certifiedFPR; một clean model/pool chưa đại diện mọi null.5.000 group chồng lặp không phải5.000lần train độc lập.

**Sửa số liệu theo artifact:** script aggregate tính BA từng ảnh rank32_12500 là86,9375% và exact33,9%; số88% từng được nhắc là của Structure 7.500, không được chuyển sang bảng12.500.

Nguồn: `output_analysis/structure_rank4_20261027/aggregate/aggregate_results.json` và `analyze.py`.

## 11. Transfer90, Nash và những hướng teacher khác

### 11.1. Transfer90

`project_native_transfer90/` bắt đầu từ teacher Projected đã refine, bổ sung các view raw/VAE/frozen-student denoising. Đây là lineage khác với Structure bắt đầu từ k1 checkpoint3.000.

Cấu hình từng triển khai: teacher800 updates, LR5e-6, batch4; student15.000 updates, LR1e-4 đến10.000 rồi cosine xuống2e-5. Có queue, checkpoint và resume đầy đủ.

Teacher validation đã đo TPR99,8%, mean score1,69946, LPIPS0,36745 và CLIP0,781779. Status lịch sử ghi hoàn tất27/10. Không suy ra student TPR từ teacher; xem kết quả cuối trong `report/EXPERIMENT_REPORT_TRANSFER90_20261027_EN.pdf` và report MD tương ứng.

### 11.2. Nash Structure

`vllm/` là biệt danh dự án, không tự đồng nghĩa với inference engine vLLM. Hướng này dùng Nash bargaining cho năm tiêu chí, có tính đến metric Adam và displacement thực tế, thay cho một phần gradient balancing heuristic.

Luồng: clean → carrier/calibration mới → k1_3000 → Nash600 → dữ liệu teacher → student12500. Có tests nghiệm giải tích, rescale, gradient xung đột, solver độc lập và checkpoint/resume.

Đây là reproduction với artifact mới; không mặc định được giữ91,1% của Structure cũ. Báo cáo: `Report_Nash_Structure_student_20261029.pdf`.

### 11.3. Quality/proxy/scale cũ

Archive `output_analysis/threshold_archive/ARCHIVED_THRESHOLD_RUNS.md` lưu nhiều thử nghiệm:

- Quality và quality_transfer: student TPR80,8%/80,5%.
- CKA và gradient: khoảng80,5%/80,7%.
- Scale0,85 conv_restore57,5%; scale0,85 train22.500 bước52,3%.
- Một số pilot có TPR rất cao nhưng FID/LPIPS xấu và dùng threshold/source khác, không thể gọi là tốt hơn trong so sánh công bằng.

Các nhánh người dùng đã hủy hoặc dừng không được tự resume. Kéo dài training hay thêm proxy không bảo đảm tăng hiệu quả.

## 12. Full Structure32 và robustness

### 12.1. Nâng payload lên32 bit

Code nằm ở `BEST_TEACHER_32bits_refine/`, `structure32_student12500/` và `code_best_pipeline/structure/`.

- Giữ framework Full Structure, teacher SD2.1, student SD1.4, k1_3000+refine600 và budget5.000/1.000/1.000.
- Chọn32 PCs từ top32 stable PCs trong khoảngPC8..64; bản8 bit dùng pool top16.
- Recalibrate threshold clean cho teacher loss32 bit.
- Train teacher từ clean, không gắn payload32 vào weights đã nhúng8 bit.
- Do đổi candidate pool và calibration, đây không phải ablation chỉ thay đúng một con số.
- Student rank32 attention+conv,12.500 bước, ordinary denoising MSE.

Primary metrics là BA và exact full-key recovery theo groups1/8/32/64/256. Với group>1, dùng100 seeded partitions; ảnh được dùng lại giữa partitions nên số nhóm không phải số trial độc lập.

Teacher Structure32 refine600 gốc có adapter SHA256:

```text
2f9fc8d664786acfe50bf7d47c20e037a92e4cc61805524233bd7f15f365a2d8
```

Nhiều nhánh sau giữ nguyên teacher này. Không nhầm với teacher đã train manipulation hoặc teacher codec-aware mới.

### 12.2. Hai dạng thí nghiệm manipulation

1. Biến đổi ảnh teacher/student test rồi đọc: đo robustness của ảnh.
2. Biến đổi5.000 ảnh teacher train, train student sạch, rồi đọc ảnh student sinh không bị biến đổi: đo transfer qua dữ liệu đã thay đổi.

Bảy family từng dùng: flip, rotation±15°, crop75%area, drop giữ96%pixels, Gaussianσ0,05, brightness0,7, blur kernel15/sigma0,1..2. Mỗi protocol phải đọc wrapper thực tế; không đồng nhất chúng với mọi transform SERUM.

`structure_channel_refine/` đã dừng29/10 theo yêu cầu để ưu tiên unseen attacks. Train augmentation không tự chứng minh robustness với attack chưa thấy.

`code_best_pipeline/structure/student32bit_rank32_manipulations/` có thiết kế bảy student độc lập, mỗi student học đúng một family biến đổi, cùng teacher gốc và không owner loss.

### 12.3. Full UNet và early stopping

Có nhánh full UNet student dùng BF16 và LR thấp hơn LoRA. `student32bit_fullft_es/` chọn theo held-out denoising MSE, kiểm tra mỗi500 bước, min_delta1e-4, patience4, tối đa12.500 bước. Best state được giữ riêng khỏi cơ chế chỉ lưu checkpoint gần nhất.

Đây là policy riêng của nhánh full-FT, không thay cách chọn checkpoint của các run cũ.

## 13. Đổi prompt source và kiến trúc student

### 13.1. Nguồn prompt mới

`code_best_pipeline/structure/student32bit_new_prompt_source/` dùng Gustavosta/Stable-Diffusion-Prompts tại revision đã pin, chia5.000 train/1.000 validation/1.000 test.

- Teacher Structure32 refine600 giữ nguyên.
- Loại trùng text và effective77-token sequences theo cả tokenizer SD2.1/SD1.4, đối chiếu với prompt cũ.
- Lưu source indices, seed và hash dữ liệu.
- Student SD1.4 rank32 train20.000; LR floor2e-5 sau12.500; endpoint20.000 cố định.
- Đây là prompt-source shift, không chứng minh dữ liệu chưa xuất hiện trong pretraining hoặc không có semantic near-duplicate.

### 13.2. New COCO disjoint

`new_prompt_sd14/` lưu nhánh01/11: chọn image IDs mới trong COCO,5.000/1.000/1.000, teacher32 giữ nguyên và student SD1.4 rank32 attention+conv20.000 bước.

Summary local ghi:

| Group | BA | Exact32 recovery |
|---:|---:|---:|
| 1 | 77,2% | 0,2% |
| 8 | 90,89375% | 2,448% |
| 32 | 92,9375% | 1,6129% |

Một vài bit có bias có thể khiến BA aggregate cao nhưng exact recovery không tăng đơn điệu. Không thay exact recovery bằng acceptance rồi gọi cùng tên.

Bản tải chỉ gồm code/prompt/metadata, không có đủ ảnh và trọng số. Manifest không đồng nghĩa mọi file đã được tải; đây không phải gói chạy ngay khi thiếu assets.

### 13.3. Sana và PixArt

Mở rộng sang student Sana0.6B512 và PixArt-Alpha512. Loss phải phù hợp kiến trúc: flow matching cho Sana, epsilon/velocity denoising cho SD/PixArt. Mỗi student dùng clean VAE của chính nó; không sao chép watermark VAE teacher.

Kết quả từng kiến trúc phải đọc theo run riêng, không có một con số thành công chung cho cả nhóm.

## 14. JPEG, VQ và student autoregressive Janus

### 14.1. Bottleneck mới

```text
Teacher RGB512
  → resize384
  → Janus VQ encode/tokenize
  → AR student học image tokens
  → student sinh RGB384
  → resize512
  → frozen reader
```

Resize và hard VQ phải được đo riêng. Không quy mọi suy giảm cho LoRA hay optimizer. Cần báo BA, exact recovery và acceptance cùng nhau.

Code/evidence: `refine600_janus_ar/`, `structure32_janus_ar/`, `output_analysis/ar_shift_diagnostic/` và `output_analysis/ar_teacher_student_recheck_20261117/`.

### 14.2. Chấm lại17/11: sửa kết luận “mất hết tín hiệu”

Audit dùng teacher Structure32 refine600 gốc, reader và key cố định. Acceptance≥24/32 trong bảng này chưa phải calibration TPR@1%FPR.

| Đối tượng | BA từng ảnh | Acceptance từng ảnh | BA agg32 | Acceptance agg32 |
|---|---:|---:|---:|---:|
| Teacher qua hard VQ, audit cũ | 66,91% | 19,00% | 83,87% | 99,39% |
| Student Janus r32, distill cũ | 64,69% | 11,20% | 84,96% | 99,77% |

Teacher native của audit cũ acceptance80,5%; teacher native của bộ distill cũ82,8%. Hai bộ ảnh khác nhau. Không ghép số preflight128 ảnh của teacher codec1200 vào bảng teacher refine600 gốc.

Kết luận được sửa: tín hiệu yếu đi mạnh ở từng ảnh nhưng không mất hết; aggregate có thể nhận diện cao khi cho phép bit errors. Đây không phải exact32/32 recovery100%.

### 14.3. Codec-aware carrier

`structure32_codec_refine/RESEARCH.md` ghi pilot DCT consensus không học JPEG như kỳ vọng: BA JPEG khoảng49,7% xuyên quá trình train. Loss giảm hay smoke cùng một ảnh không đủ chứng minh học được watermark xuyên prompt.

Nhánh tiếp theo fit carrier từ1.024 ảnh clean và JPEG25:

- Dùng signal covariance và codec-difference covariance.
- Giải generalized eigenproblem trong không gianPC8..64.
- Giữ32 hướng ít biến thiên qua codec, orthogonalize và giữ32 dấu key.
- Không train CNN reader mới; nhưng carrier đã đổi nên không còn nguyên reader lịch sử.

`structure32_janus_ar/` dùng teacher codec-aware checkpoint1200, fresh Janus-Pro-1B, LoRA r32,12.500 bước, batch4, LR1e-4, warmup100. Tokenizer preflight không tự chứng minh student transfer cuối thành công.

## 15. DCT32 guidance

`dct/` là hướng độc lập với Structure adapter, dựa GROW-style progressive guidance.

- Teacher SD2.1 FP32, DDIM50, CFG7,5.
- DCT-II trực chuẩn trên latent4×64×64, band[12,32).
- Payload ASCII `NW32`,32 bit, khoảng50 bản sao/bit.
- Teacher weights giữ nguyên; gradient điều chỉnh latent trong sampling.
- Theo README, guidance bắt đầu bước25/50, amplitude0,5 và scale200.
- Student SD1.4 LoRA rank4,12.500 bước.

`dct/server_results/results.json` ghi:

| Đối tượng | BA | Exact32 | Acceptance≥24/32 |
|---|---:|---:|---:|
| Teacher nguyên bản | 100% | 100% | 100% |
| Teacher JPEG25 | 99,99375% | 99,8% | 100% |
| Student nguyên bản | 79,95% | 1,1% | 77,1% |
| Student JPEG25 | 76,5875% | 0,1% | 67,4% |

Mỗi condition1.000 ảnh. Những số này không chứng minh empirical FPR calibration. Bundle đã pass syntax/hash/protocol checks; không chạy lại toàn bộ nhiều giờ GPU chỉ để kiểm tra đóng gói.

`dct32_janus_ar/` tái dùng teacher DCT dataset để train Janus-Pro-1B r32/12.500 và đọc bằng reader DCT riêng. Có code không đồng nghĩa có kết quả cuối được xác nhận trong bảng trên.

## 16. Phase A+B: oracle RGB qua Janus VQ

`experiments/ar_phase_ab/` tách hai câu hỏi:

- Phase A: phân rã per-bit margin, clean bias và tác động native/resize/VQ.
- Phase B: tối ưu RGB delta theo nhóm, giữ teacher/reader/VQ cố định để kiểm tra khả năng tồn tại tín hiệu chịu được kênh.

Solver dùng group16, microbatch1,50 bước; chọn ε trên validation rồi lock. Có baseline, random_matched và oracle_joint; tách dev/val/test/calibration; hard forward đúng với proxy gradient phục vụ tối ưu. Không gọi oracle trên ảnh là teacher-native generation hay student transfer.

Báo cáo hiệu chỉnh17/11: `output_analysis/ar_phase_ab/final/report_corrected.md`.

| Sau hard VQ, từng ảnh | BA | Acceptance≥24/32 | Exact32 |
|---|---:|---:|---:|
| Baseline | 67,19% | 19,90% | 0% |
| Random matched | 67,59% | 21,20% | 0% |
| Oracle ε2/255 | 78,41% | 77,40% | 0% |

Oracle agg32: BA96,33%, acceptance100%, exact1,13%. Agg256: BA96,88% nhưng exact0%; bit30 vẫn có mean signed margin âm. Gần đủ bits không đồng nghĩa đúng đủ bits.

Quality oracle: PSNR43,52dB, SSIM0,9775; LPIPS chưa đo. FPR clean quan sát tại≥24/32:0,90% từng ảnh,1,68% agg32,0,67% agg256. Do agg32 FPR>1%, không ghi dưới nhãn TPR@1%FPR. Ngưỡng24 là phân tích post-hoc trong audit.

`experiments/oracle_sd14/` có wrapper train full/r32/r16/r4 từ optimized RGB. README về sau ghi chiến dịch đã được người dùng dừng; không tự resume.

## 17. Baselines công khai và Janus comparisons

### 17.1. Manipulation-to-student benchmark

`baseline/` thiết kế5 methods ×3 students ×7 manipulations =105 trainings độc lập:

- Methods: Stable Signature, GaussMarker, TrustMark-Q, GROW, SERUM.
- Students: SD1.4, Sana0.6B512, PixArt-Alpha512.
- LoRA rank4/alpha4,20.000 attempted updates, batch4, seed0.
- Final checkpoint cố định; ghi loss, AMP skips và full state.
- Teacher robustness35 evaluations được báo riêng.

Source/checkpoint official được pin; native reader/preprocessing mỗi method giữ riêng. GaussMarker decoded256 payload bits khác fused score. Không coi105 jobs đã hoàn tất chỉ vì framework hỗ trợ đủ105 cấu hình.

### 17.2. Janus baselines đã có artifact

`experiments/baselines_janus/` dùng GROW/SERUM/RingID, Janus-Pro-1B LoRA r32,12.500 updates. Threshold đặt trên clean teacher độc lập; false acceptance clean Janus được đo riêng.

GROW, artifact18/11:

- Teacher TPR100%, BA100%.
- Student Janus r32 TPR25,8%, BA72,1625%.
- Clean Janus false acceptance0,2%, BA49,325%.
- Calibration5.000 clean SD2.1,16-bit match score, threshold>12; calibration FPR0,7%.

Structure gốc → Janus r4, artifact `output_analysis/janus_ours_r4_trustmark_r16_20261118/ours.json`:

- Teacher BA80,071875%, TPR82,8%.
- Student BA64,95%, TPR12,9%.
- Clean Janus BA55,940625%, false acceptance1,0%.
- Calibration5.000 clean SD2.1, threshold>23 tức≥24/32; calibration FPR0,66%.

Không so GROW r32 với Structure r4 để kết luận method thắng vì adapter budget khác. Các JSON SERUM/RingID/TrustMark đã lưu trong `output_analysis/`; bảng paper cần chuẩn hóa đúng protocol.

## 18. Audit và những nguyên tắc đã xây dựng

1. Pin upstream revision/checksum, verify trước load; không random fallback checkpoint.
2. Đóng băng reader/key/carrier/threshold; kiểm tra key bằng positive reference.
3. Tách train/validation/test theo ID/text/token; ghi rõ giới hạn near-duplicate và pretraining.
4. Student chỉ dùng ordinary loss nếu thí nghiệm không tuyên bố khác.
5. Chọn checkpoint bằng validation loss hoặc endpoint định trước, không theo test positives.
6. Báo quality failures, NaN/skipped updates và negative results, không chỉ winner.
7. Hash data/code/checkpoint; lưu optimizer/RNG/sampler; kiểm tra resume.
8. CI trên ảnh không đo được training-seed variance.
9. Aggregate raw-coordinate mean không tự đồng nhất với majority vote của bit từng ảnh.
10. Nhiều partition trên1.000 ảnh không tăng số ảnh độc lập.
11. Tách theoretical binomial FPR khỏi empirical FPR của đúng channel/model/group.
12. Khi phát hiện lỗi diễn giải, giữ báo cáo cũ làm lịch sử và thêm corrected report rõ ràng.

Những nhầm lẫn đã được làm rõ:

- Aggregate8/8 không có nghĩa TPR từng ảnh100%.
- “Teacher column” áp trên student là nguồn threshold, không phải TPR của teacher.
- VQ làm yếu tín hiệu không có nghĩa xóa hết signal aggregate.
- Có int8 codes không đồng nghĩa có real INT8 backend.
- Có quality gate không nên âm thầm bỏ toàn bộ kết quả không đạt; nhưng artifact hỏng phải được xử lý rõ.

## 19. Hạ tầng, server và lưu trữ

### 19.1. VM4

Lịch sử dùng VM4 tại171.232.252.207, GPU H200 chia sẻ với dự án khác. Đã triển khai queues, xem PID/VRAM/utilization, điều chỉnh batch, ước lượng ETA và lấy code/results về máy local. Không tự kill công việc không thuộc phạm vi được yêu cầu.

Đã thêm public SSH key máy local vào authorized_keys và kiểm tra passwordless login27/10. Private key không được gửi lên server. Mật khẩu/token không được ghi trong tài liệu này.

### 19.2. Relocation logs

Theo yêu cầu tổ chức thư mục:

1. Chuyển dữ liệu từ `/root/logs` sang `/var/lib/wmq/logs` cùng filesystem.
2. Ban đầu giữ symlink cũ để tương thích.
3. Sau đó đổi thành `/root/.wmq_logs` và bỏ `/root/logs`.
4. Cập nhật Structure12500 bootstrap/campaign, venv shebangs/activation và `.pth` nạp Torch.
5. Ánh xạ prefix lịch sử khi đọc JSON, không thay bytes của scientific artifacts.
6. Backup source/manifests, rebase manifest minh bạch, chạy lại4 tests và actual GPU inference2 bước.

Dotfile không hiện trong `ls` thông thường nhưng vẫn hiện với `ls -a`; đây không phải bảo mật. Các đường dẫn cũ trong report là provenance lịch sử.

Nguồn: `output_analysis/logs_relocation_20261027/`, `structure_student12500/relocation.json`.

### 19.3. Dọn dung lượng theo chỉ định

- Archive bảy nhóm threshold cũ trước xóa; giữ metadata/source/report/hash; thu hồi60,51GiB.
- Xóa năm nhóm semantic_artifacts, lalt_probes, signature_transfer, signature_transfer_students và results theo yêu cầu; thu hồi ròng39,66GiB.
- Xóa `/root/MinhNQN/CSD/caching_old` theo yêu cầu; thu hồi ròng32,56GiB.
- Mốc sau dọn còn khoảng118GiB, ổ đĩa96% used; đây là số27/10, không phải trạng thái hiện tại20/11.
- RAM và disk là hai vấn đề khác: lúc kiểm tra RAM235GiB có available223GiB, trong khi disk gần đầy.

Receipts nằm trong `output_analysis/storage_cleanup_20261027/` và archive tương ứng.

### 19.4. Server `.21`

Các nhánh Structure32/AR/baseline/new prompts có deployment trên10.1.21.21 theo README, thường ở `/var/lib/...`. Manifest từng experiment là nguồn xác định server và path đúng; không mặc định mọi thư mục đều ở VM4.

## 20. Những repo và công việc ngoài luồng watermark

### 20.1. FlagMRL

Đã đọc `/root/FlagMRL` trên VM4: multimodal embedding FastVLM0.5B, adapter r64, orthogonal flag projection và Matryoshka multi-level InfoNCE. Có cross-dimension KD và trace-ratio variant.

Kết quả saved checkpoint-epoch-0 của `FlagMRL_FastVLM_cls`:

| Chiều | Macro accuracy5 datasets |
|---:|---:|
| 64 | 58,80% |
| 128 | 62,62% |
| 256 | 65,04% |
| 512 | 65,74% |
| 768 | 65,32% |
| 896 | 63,18% |

Prefix512 tốt hơn full896, nhưng chưa chứng minh hơn MRL chuẩn vì thiếu bảng baseline tương ứng. Nhánh_1 có checkpoint mới23/10 nhưng score cache22/10; evaluator không check checkpoint hash trước reuse cache. Script mới chọn trace_ratio nhưng chưa thấy result tương ứng. Review là read-only, không tự sửa/train dự án đó.

Artifact: `output_analysis/flagmrl_review_20261027/`.

### 20.2. AMiD

Đã đọc `/root/AMiD`: LLM distillation với alpha-mixture assistant distribution và các local variants DistiLLM/SFKL/NNM. NNM match nuclear-norm statistics của hidden layers qua projectors và centroids.

Script có Qwen2.5 teacher14B→student1.5B, LoRA16 và nhiều ablations. Tuy nhiên outputs tìm được chủ yếu là eval pretrained Gemma2B/9B; chưa đủ bằng chứng student AMiD local đã train thành công. Lúc inspect không thấy results/processed_data/checkpoints trong repo.

Một số metric raw:

- Gemma2B-it: GSM8K flexible55,80%, MATH math_verify21,88%, MMLU-STEM49,67%, SciQ acc88,5%.
- Gemma9B-it: GSM8K flexible81,20%, MATH math_verify43,82%, MMLU-STEM65,27%, SciQ acc94,8%.
- MBPP0%/0,2% có samples chứa ký tự `▁` ở indentation. Đây là dấu hiệu formatting/evaluation cần điều tra, chưa đủ kết luận model không biết code.
- Strict-match và flexible/math_verify chênh lệch lớn; không trộn cột metric.

### 20.3. Ingress/Kubernetes

Có yêu cầu cài kubectl và truy cập ingress `llm-gateway.quochoi.vn`. Đã làm rõ DNS/hosts/ingress IP và kubeconfig là các thành phần khác nhau; cài kubectl không tự tạo quyền truy cập cluster khách hàng. Tài liệu không xác nhận kết nối hiện tại hay khẳng định tất cả bước triển khai đã hoàn tất.

## 21. Bản đồ thư mục hiện tại

| Nhóm | Thư mục/tệp | Nội dung |
|---|---|---|
| Quantization | `src/`, `sh_old/`, `survey/` | Attack/harness/review lịch sử |
| Radioactivity đầu | `serum/`, `bitmark_lora/`, `new_watermark/` | Baselines và prototypes |
| Threat model | `THREAT_MODEL_radioactive_watermark_laundering.md` | Laundering trước adaptation |
| Semantic native | `t2ifing_radioactive/`, `project_native/` | Carrier và Projected |
| Structure8 | `structure_margin_native/`, `structure_student12500/`, `structure_student_rank4/` | Teacher/student8 bit |
| Structure32 | `BEST_TEACHER_32bits_refine/`, `structure32_student12500/`, `code_best_pipeline/structure/` | Teacher32 và student studies |
| Robustness | `structure*_manipulation/`, `structure_teacher_robustness/`, `jpeg/`, `resize/` | Biến đổi ảnh và audits |
| Codec/AR | `structure32_codec_refine/`, `refine600_janus_ar/`, `structure32_janus_ar/` | JPEG/VQ/Janus |
| DCT | `dct/`, `dct32_janus_ar/` | Latent guidance và student |
| Oracle | `experiments/ar_phase_ab/`, `experiments/oracle_sd14/` | Feasibility/optimized data |
| Baselines | `baseline/`, `baseline_additional/`, `experiments/baselines_janus*` | Official-method comparisons |
| Evidence | `output_analysis/`, `report/`, `server_review/` | JSON, báo cáo, archive |

Tên folder không chứng minh job hoàn tất. Một số source snapshots còn phụ thuộc assets/server paths; không mặc định là gói portable đủ weights.

## 22. Những kết luận đã có bằng chứng

- Native SD2.1 teacher adapter có thể sinh ảnh có watermark bằng prompt/noise thông thường.
- Structure8 → ordinary SD1.4 LoRA r32 đạt91,1% TPR per image trong protocol đã đo.
- Rank4 giảm detection nhưng còn TPR80,5%, BA86,075%.
- Aggregate có thể phục hồi8 bit mạnh dù từng ảnh không khôi phục toàn bộ message.
- Payload32 và AR/VQ làm lộ per-bit bias: BA hoặc acceptance cao không đủ cho exact full-key recovery cao.
- Oracle RGB qua VQ tăng BA/margins trong ngân sách pixel nhỏ, nhưng chưa phải teacher-native generation hay successful student transfer của cùng solver.
- DCT guidance có teacher JPEG25 BA cao và tín hiệu truyền sang LoRA student trong artifact đã đo.

## 23. Những claim chưa đủ cơ sở

- Pilot blind quantization đã là OS-MQ có ownership gradient hoặc real INT4 runtime.
- Kết quả một seed ổn định trên mọi seed/GPU.
- Cận dưới CI95% của Structure8_12500 đã vượt90%.
- Mọi group/channel đều empirical FPR≤1% chỉ từ binomial threshold.
- Augmentation seen attacks chứng minh robustness unseen attacks.
- Structure thắng mọi watermark khác khi payload/rank/compute/protocol chưa khớp.
- Acceptance≥24/32 đạt100% nghĩa là exact32/32 đạt100%.
- VQ xóa hết signal, hoặc mọi LoRA đều không học được watermark.
- Split local không trùng nghĩa là không xuất hiện trong pretraining.

## 24. Công việc cần làm tiếp để đóng paper

1. Chốt protocol primary: payload, reader, prompt access, kiến trúc/rank student, query budget và quality reference.
2. Calibration clean độc lập cho từng decision rule/group/channel; đo FPR trên clean test riêng.
3. Báo đồng thời BA, exact recovery và acceptance/TPR với nhãn chính xác; sửa legacy aggregate BA.
4. Thêm training seeds và clean-trained matched controls.
5. So Structure/DCT/baselines cùng student/rank/steps/prompts/manipulations, không chọn winner từ test.
6. Tách teacher robustness, tokenizer robustness và student learning thành các bảng độc lập.
7. Khóa đúng checkpoint/carrier/hash, không trộn codec1200 với refine600 gốc.
8. Lưu immutable protocol, data hashes, code revision, threshold lock và result snapshot.
9. Giữ negative/canceled results; thêm paired galleries theo sample indices định trước.
10. Giới hạn novelty claim ở giả thuyết và tác dụng có ablation; dùng optimizer/loss chuẩn không tự tạo novelty.

## 25. Giới hạn của bản tổng hợp

Bản này dựa trên lịch sử trao đổi và tài liệu trong workspace đến20/11/2026. Không SSH kiểm tra runtime mới trong lượt tổng hợp. Các số disk, PID, tiến độ và path server theo ngày lịch sử không phải trạng thái thời gian thực.

Một số PDF/ZIP có chi tiết chưa chuyển hết thành bảng. Khi corrected report, JSON/tọa độ và lời giải thích cũ mâu thuẫn, ưu tiên bằng chứng gốc và protocol của đúng run, đồng thời ghi rõ sửa đổi. Một script tồn tại hoặc một bài paper được survey không có nghĩa toàn bộ phương pháp đã được implement và đánh giá thành công.
