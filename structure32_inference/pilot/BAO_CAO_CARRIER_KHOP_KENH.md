# Structure32 không cần train: từ Inject-1 đến carrier khớp kênh

**Báo cáo thực nghiệm — 08/12/2026**

Phạm vi: phương pháp nhúng watermark Structure32 lúc sinh ảnh, không train model, trên SD2.1. Báo cáo gồm lý thuyết, bốn pilot đã chạy (Inject-1+, Broyden, carrier khớp kênh, chéo hoá đồng thời + quét margin) và kết quả. Phụ lục A ghi trạng thái baseline TrustMark trên teacher SD3.5.

---

## Tóm tắt

- **Vấn đề.** Inject-1 (một bước gradient trên latent cuối) chỉ đạt 52–54% ảnh ≥24/32 bit và **0% ảnh đủ 32 bit**. Ba bit 15/16/30 luôn bị đảo dấu, nên gộp bao nhiêu ảnh cũng không khôi phục được khoá. Dưới JPEG50, mọi phương pháp thử trước đây đều về 0%.
- **Chẩn đoán.**
    1. Các bit đan xen nhau qua ma trận Gram G = J Jᵀ của reader (số điều kiện khoảng 30). Ma trận này lại thay đổi mạnh giữa các ảnh.
    2. Carrier PCA cũ nằm trên các hướng mà phép tấn công kéo lệch có hệ thống tới 2,3σ. Không bộ tối ưu nào sửa được độ lệch đó.
- **Ba ý tưởng theo thứ tự.**
    1. Gauss–Newton (GN) khấu hao với mục tiêu biên theo từng bit, có cập nhật secant (BFGS) theo từng ảnh. Mỗi bước vẫn chỉ tốn 1 forward + 1 backward.
    2. **Carrier khớp kênh.** Chọn 32 hướng đặc trưng bằng bài toán trị riêng suy rộng, tối đa hoá tỉ số giữa độ lợi kênh (decode → tấn công → encode → reader) và nhiễu (biến thiên tự nhiên cộng biến thiên do tấn công).
    3. **Chéo hoá đồng thời** Gram của từng ảnh, tối ưu trên đa tạp Stiefel.
- **Kết quả chính** (ảnh validation chưa thấy):

| Cấu hình | Thời gian thêm | LPIPS | Đủ 32 bit / ảnh | JPEG50 ≥24/32 | Blur ≥24/32 |
|---|---|---|---|---|---|
| Inject-1 cũ | +12% | 0,006 | 0% | 10–13% | 6–10% |
| GN chính xác 3 bước, carrier cũ | +346% | 0,013 | 86% | 17% | 5% |
| **Secant 5 bước, carrier khớp kênh, m = 1** | +31% | **0,008** | **98–99%** | 44% | 68% |
| **Secant 5 bước, carrier khớp kênh, m = 2,5** | +31% | 0,034 | **100%** | **91%** | **99%** |
| *EOT 40 bước theo từng ảnh (tham chiếu)* | *+9000%* | *0,067* | *98%* | *98%* | *100%* |

- **Chưa đạt.**
    - Ràng buộc "không tăng inference" (1 bước) chỉ cho **đủ khoá khi gộp 16 ảnh: 88%**. Từng ảnh chỉ khoảng 3% đủ 32 bit.
    - Nhiễu Gaussian và JPEG30 dưới 90% khi LPIPS < 0,03.
    - Crop90 hỏng hoàn toàn.

---

## 1. Bối cảnh và mục tiêu

Structure32 nhúng khoá 32 bit vào không gian đặc trưng ngữ nghĩa của một reader đóng băng. Biến thể **không cần train** (Inject-K) chỉ sửa latent cuối z₀ của SD2.1 sạch trước khi decode, mọi trọng số giữ nguyên. Báo cáo trước đã cho thấy Inject-1 nhúng được "điểm" (TPR theo ngưỡng τ khoảng 98%) nhưng **không mang được khoá**, vì 3 bit bị đảo dấu một cách hệ thống.

Yêu cầu của mentor:
1. Cách sửa phải **tổng quát**, tức không tối ưu nặng theo từng ảnh.
2. **Không tăng chi phí inference** so với Inject-1.
3. Chạy nhanh mà vẫn **đúng đủ bit**.

## 2. Thiết lập chung

| Thành phần | Mô tả |
|---|---|
| Sinh ảnh | SD2.1 sạch, PNDM 50 bước, CFG 7,5, 512 px, FP16. Seed = 1e6·seed + image_id. Mất 0,30 s/ảnh với batch 16 trên H200. |
| Reader | UNet SD2.1 sạch (FP32) tại t = 0, có điều kiện prompt. Lấy output mid-block rồi global average pooling, được f ∈ ℝ¹²⁸⁰. |
| Carrier cũ | q = (f − μ)·B / σ, với B là 32 thành phần PCA. Khoá s ∈ {±1}³². Bit j đúng khi s_j·q_j > 0. |
| Verifier | PNG → RGB → VAE encode (posterior mean) → reader → q |
| Chỉ số | ≥24/32 (tỉ lệ ảnh đúng ít nhất 24 bit). **Đủ 32 bit** (tỉ lệ ảnh đúng cả 32 bit). **FKR_g** (khôi phục đủ khoá khi lấy trung bình q của g ảnh rồi giải dấu). LPIPS (alex) so với ảnh sạch cùng prompt và seed. Thời gian thêm so với 50 bước denoise. |
| Tấn công | JPEG50, JPEG30, Gaussian blur bán kính 2, resize 50%, nhiễu Gaussian σ = 0,05, brightness ×1,3, crop 90% rồi resize lại. Tất cả qua PIL, áp lên ảnh RGB8. |
| Dữ liệu | Thiết kế trên prompt train. Ḡ ước lượng trên validation 160–199 (hoặc 160–191). Đánh giá trên validation 0–95 hoặc 0–159. Tập test không dùng. |

## 3. Lý thuyết

### 3.1 Mô hình tuyến tính hoá và đan xen giữa các bit

Gọi J = ∂q/∂z ∈ ℝ^{32×d} là Jacobian của carrier theo latent (d = 4·64·64). Với bước δz = Jᵀw (mọi bước gradient đều có dạng này), ta có

  Δq ≈ J δz = J Jᵀ w = G w,  G = J Jᵀ ∈ ℝ^{32×32}.

Inject-1 yêu cầu dịch đều theo khoá (w ∝ s), nên phản hồi là s ⊙ (G s). Khi G có phần ngoài đường chéo lớn, một số bit nhận phản hồi **âm**. Ḡ dự đoán đúng các bit âm 15/16/30, tương quan 0,96 với độ dịch quan sát được. Đây là nguyên nhân Inject-1 không bao giờ khôi phục được khoá.

### 3.2 Mục tiêu biên theo từng bit

Thay vì dịch đều, chỉ yêu cầu những bit chưa đạt biên m:

  r = s ⊙ max(m − s ⊙ q, 0).

Bit đã an toàn không bị đẩy thêm, nên đỡ tốn ngân sách biến đổi ảnh.

### 3.3 Gauss–Newton khấu hao với bước tự chuẩn hoá

GN chính xác giải w = (G_i + λḡI)⁻¹ r. Việc này cần G_i của **từng ảnh**, tức 32 lần backward. Bản khấu hao dùng Ḡ trung bình tính sẵn:

  w = (Ḡ + λḡI)⁻¹ r,  g = Jᵀw  (1 lần backward của (q·w)),  α = wᵀr / ‖g‖².

Độ dài bước α là chính xác theo hướng w mà không tốn thêm pass nào, nhờ đẳng thức

  wᵀ G\_i w = wᵀ J Jᵀ w = ‖g‖².

### 3.4 Cập nhật secant (BFGS) theo từng ảnh

Ở bước k > 1, lần forward vốn phải làm cho ta q mới. Hiệu y = q_k − q_{k−1} chính là phản hồi thật của ảnh đó với bước trước, s = α_{k−1} w_{k−1}, vì y ≈ J δz = G_i s. Cặp (s, y) cho phép cập nhật ước lượng B_i của G_i bằng BFGS, giữ được tính xác định dương:

  B ← B − (Bs)(Bs)ᵀ / (sᵀBs) + y yᵀ / (yᵀs)  (chỉ khi yᵀs > 0).

Ở bước 1, B được nhân thêm hệ số ‖g‖² / (wᵀBw) để khớp độ cong chính xác theo hướng w. Ước lượng B_i vì thế tiến dần từ Ḡ tới G_i mà **không tốn thêm pass nào**: mỗi bước vẫn là 1 forward + 1 backward.

### 3.5 Carrier khớp kênh

Ba mục trên chỉ sửa bộ tối ưu. Pilot Broyden (mục 5.2) cho thấy nút thắt nằm ở **carrier**: dưới JPEG50, toạ độ của **ảnh sạch** đã bị lệch có hệ thống tới 2,3σ. Vì đây là sai lệch cố định chứ không phải nhiễu, thêm bước tối ưu hay gộp thêm ảnh đều vô ích.

Ta coi chuỗi z → decode → RGB8 → tấn công A → VAE encode → reader → f là một **kênh truyền**, tuyến tính hoá quanh từng ảnh: f(z + δ) ≈ f(z) + J_{f,A} δ + nhiễu. Đo ba ma trận 1280×1280 trên 512 ảnh train:

- **Nhiễu tự nhiên** S_nat = Cov(f(ảnh sạch)).
- **Nhiễu do tấn công** S_att = E[(f_A − f_none)(f_A − f_none)ᵀ] với A ∈ {JPEG50, blur, resize, noise}. Ma trận này chứa cả độ lệch hệ thống lẫn phần ngẫu nhiên.
- **Độ lợi kênh** Γ = d · E_{A,u}[(J_{f,A}u)(J_{f,A}u)ᵀ]. Ước lượng bằng sai phân hữu hạn theo 8 hướng latent ngẫu nhiên u (biên độ 3,5% của ‖z₀‖) trên 256 ảnh, qua 5 kênh (không tấn công và 4 tấn công). Phần dư JPEG và nhiễu được giữ cố định cho mỗi ảnh để sai phân có nghĩa. Ý tưởng EOT vì thế được thực hiện một lần offline, không lặp lại khi sinh ảnh.

Carrier là 32 nghiệm của **bài toán trị riêng suy rộng**:

  max\_w  wᵀ Γ w / wᵀ (S\_nat + S\_att + ρI) w,

giải trong không gian con 256 thành phần PCA đầu của S_nat (ρ = 0,05 × trung bình đường chéo). Đây là precoding tối ưu tỉ số tín hiệu trên nhiễu của viễn thông: hướng nào bị tấn công kéo lệch có mẫu số lớn nên tự bị loại, hướng nào dễ đẩy và còn sống qua tấn công thì có tử số lớn. Khoá mới gồm 32 dấu ngẫu nhiên (seed 0).

### 3.6 Chéo hoá đồng thời

Để một bước GN đủ dùng, G_i của **mọi ảnh** cần gần chéo trong cơ sở carrier. Tính chính xác K̃_i = Uᵀ J_i J_iᵀ U trong không gian con 256 chiều (256 lần backward mỗi ảnh, 64 ảnh train). Sau đó, với W = U L⁻ᵀ V (L Lᵀ = Uᵀ(S_nat + S_att)U + ρI, V ∈ Stiefel(256, 32)), tối ưu

  max\_V  mean\_j log (VᵀΓ̃V)\_jj − β · mean\_i mean\_{j≠k} C\_ijk² / (C\_ijj C\_ikk),  C\_i = Vᵀ C̃\_i V.

Số hạng đầu giữ độ lợi **cho từng bit**. Số hạng sau phạt phần ngoài đường chéo, chuẩn hoá để không phụ thuộc thang đo. β = 0 cho lại nghiệm trị riêng của mục 3.5, dùng làm điểm khởi tạo. Tối ưu bằng Adam qua phép rút gọn QR, 3000 vòng.

## 4. Các thực nghiệm

| Pilot | Server / GPU | Câu hỏi | Ảnh đánh giá |
|---|---|---|---|
| P3 Inject-1+ | .23 / H200 | Với ngân sách 1 pass, GN-1, mẫu phổ quát U học offline bằng EOT, hay U + GN-1 có đạt đủ bit? | 96 validation |
| P4 Broyden | .21 / H200 | Cập nhật secant có đưa GN khấu hao tới mức GN chính xác không? | 160 validation |
| P5 Carrier khớp kênh | .21 / H200 | Carrier mới có tăng độ lợi, giảm độ lệch do tấn công, cải thiện nhúng? | 96 validation |
| P6 Chéo hoá + quét margin | .21 / H200 | β có giúp GN 1 bước? Margin bao nhiêu thì bền dưới 7 tấn công với LPIPS < 0,03? | 96 validation |

Trong P5 và P6, việc nhúng tối ưu trên **đường latent** (reader đọc trực tiếp latent), còn việc đánh giá luôn đi qua **kênh thật**: decode, RGB8, tấn công PIL, encode, reader. P5 ước lượng Ḡ trên 48 ảnh nằm trong tập đánh giá (lạc quan nhẹ, như nhau cho cả hai carrier). P6 sửa lại: dùng ảnh validation 160–191, tách hẳn khỏi tập đánh giá.

## 5. Kết quả

### 5.1 P3: ngân sách 1 pass với carrier cũ

| Biến thể | Thời gian thêm | LPIPS | ≥24/32 / đủ 32 | JPEG50 | Blur | Resize | Noise |
|---|---|---|---|---|---|---|---|
| Inject-1 (η = 4) | 0,036 s | 0,006 | 52% / 0% | 13% | 6% | 50% | 2% |
| GN-1, m 1,5 | 0,026 s | 0,010 | 57% / 0% | 8% | 4% | 37% | 1% |
| U phổ quát (300 vòng EOT offline) | ≈ 0 s | 0,105 | 71% / 0% | 38% | 71% | 80% | 31% |
| U200 + GN-1 | 0,026 s | 0,075 | 92% / 2% | 38% | 60% | 84% | 22% |

Một bước GN với Ḡ chung không hơn Inject-1, vì G_i lệch khoảng 66% so với Ḡ. Mẫu phổ quát U thì tổng quát hoá được sang prompt chưa thấy, nhưng cần chuẩn khoảng 17% chuẩn latent (LPIPS khoảng 0,1) mà vẫn không đạt đủ bit.

### 5.2 P4: GN khấu hao với cập nhật secant (carrier cũ, 160 ảnh)

| Biến thể | Thời gian thêm | ≥24/32 | Đủ 32 | LPIPS | FKR₄ | FKR₁₆ | JPEG50 ≥24 |
|---|---|---|---|---|---|---|---|
| Inject-1 | +0,036 s (12%) | 53% | 0% | 0,006 | 0% | 0% | 10% |
| Không secant, 3 bước | ≈+0,055 s (18%) | 96% | 8% | 0,011 | 46% | 97% | 15% |
| **BFGS, 3 bước** | ≈+0,055 s (18%) | 98% | 12% | 0,012 | 61% | 95% | 19% |
| **BFGS, 5 bước** | +0,092 s (31%) | 100% | 61% | 0,015 | 99% | 100% | 19% |
| GN chính xác, 3 bước | +1,03 s (346%) | 100% | 86% | 0,013 | 100% | 100% | 17% |

Phần dư trung bình sau 5 bước là 0,147 khi có BFGS và 0,209 khi không, ở cùng chi phí. Secant giảm phần dư khoảng 30% và tăng tỉ lệ đủ 32 bit từ 35% lên 61%. **Dưới JPEG50, mọi biến thể kể cả GN chính xác đều có FKR = 0 với mọi cỡ nhóm.** Toạ độ của ảnh sạch bị JPEG kéo lệch có hệ thống, có bit tới −2,35σ.

### 5.3 P5: carrier khớp kênh

**Thiết kế.** Tỉ số độ lợi trên nhiễu của carrier mới cao hơn carrier cũ **7,7 lần** trung bình và 5,7 lần ở bit yếu nhất. Số điều kiện của Ḡ giảm từ 28,7 xuống 8,4.

**Độ lệch hệ thống của toạ độ ảnh sạch khi bị tấn công** (đơn vị σ của ảnh sạch):

| Tấn công | Cũ: trung bình / bit tệ nhất | **Mới: trung bình / bit tệ nhất** | Nhiễu theo ảnh, cũ → mới |
|---|---|---|---|
| JPEG50 | 0,75 / 2,32 | **0,12 / 0,44** | 0,92 → 1,19 |
| Blur | 1,00 / 2,29 | **0,11 / 0,22** | 0,89 → 0,99 |
| Resize | 0,43 / 1,38 | **0,08 / 0,23** | 0,70 → 0,77 |
| Noise | 0,30 / 1,03 | **0,10 / 0,37** | 0,73 → 0,91 |

**Nhúng, cùng code, margin 1:**

| Biến thể | Carrier | LPIPS | ≥24/32 | Đủ 32 | FKR₁₆ |
|---|---|---|---|---|---|
| Gradient 1 bước (η = 4) | cũ / mới | 0,006 / 0,006 | 54% / **85%** | 0% / 0% | 0% / 0% |
| GN-1 | cũ / mới | 0,007 / **0,004** | 45% / **88%** | 0% / 1% | 8% / **87%** |
| Secant 3 bước | cũ / mới | 0,012 / **0,007** | 99% / 100% | 16% / **74%** | 99% / 100% |
| Secant 5 bước | cũ / mới | 0,015 / **0,008** | 100% / 100% | 60% / **98%** | 100% / 100% |

Với carrier mới, secant 5 bước có 98% ảnh đúng đủ 32 bit. Mức này cao hơn GN chính xác trên carrier cũ (86%), với LPIPS thấp hơn (0,008 so với 0,013) và chi phí chỉ khoảng 1/11.

### 5.4 P6: chéo hoá đồng thời và quét margin

**Chéo hoá đồng thời** (Gram chính xác trên 48 ảnh đánh giá; GN-1 dùng Ḡ từ validation 160–191, tách khỏi tập đánh giá):

| β | Ngoài đường chéo | Bit không đảo dấu | Độ lợi bit yếu nhất | GN-1, m 1: ≥24 / đủ 32 / FKR₁₆ | LPIPS |
|---|---|---|---|---|---|
| 0 | 0,024 | 87,5% | 1× | 91% / 0% / 48% | 0,004 |
| 1 | 0,015 | 91,1% | 4,0× | 94% / 2% / 51% | 0,005 |
| 3 | 0,013 | 91,9% | 4,1× | 94% / 3% / 85% | 0,004 |
| 10 | **0,009** | **93,4%** | 3,9× | **98% / 3% / 88%** | 0,005 |

**Quét margin, carrier β = 0, secant 3 bước** (≥24/32 trên từng ảnh):

| m | LPIPS | Không tấn công (đủ 32) | JPEG50 | JPEG30 | Blur | Resize | Noise | Brightness | Crop90 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0,007 | 100% (82%) | 35% | 15% | 60% | 98% | 21% | 87% | 4% |
| 1,5 | 0,013 | 100% (80%) | 63% | 31% | 78% | 100% | 35% | 98% | 12% |
| 2 | 0,020 | 100% (82%) | 75% | 42% | 91% | 100% | 50% | 99% | 14% |
| 2,5 | 0,029 | 100% (79%) | 87% | 59% | 95% | 100% | 57% | 99% | 13% |
| 3 | 0,040 | 100% (81%) | 93% | 64% | 97% | 100% | 73% | 100% | 16% |

**Các cấu hình tốt nhất** (ô: ≥24/32 trên từng ảnh; trong ngoặc: FKR₁₆):

| Cấu hình | LPIPS | Đủ 32 | JPEG50 | JPEG30 | Blur | Noise | Resize | Brightness | Crop90 |
|---|---|---|---|---|---|---|---|---|---|
| β 0, secant 5, m 2,5 | 0,034 | 100% | 91% (98%) | 64% (44%) | 99% (55%) | 78% (6%) | 100% | 100% | 18% (0%) |
| β 1, secant 5, m 2 | 0,028 | 98% | 85% (95%) | 56% (36%) | 96% (90%) | 77% (55%) | 100% | 100% | 7% (0%) |
| β 3, secant 5, m 2 | 0,023 | 99% | 74% (91%) | 49% (34%) | 91% (79%) | 69% (86%) | 100% | 100% | 4% (0%) |
| β 3, secant 5, m 2,5 | 0,033 | 99% | 89% (97%) | 67% (82%) | 97% (89%) | 82% (97%) | 100% | 99% | 7% (0%) |
| β 10, secant 5, m 2,5 | 0,034 | 99% | 87% (100%) | 67% (1%) | 98% (88%) | 78% (88%) | 100% | 100% | 10% (0%) |
| *EOT s40 (tham chiếu, 64 ảnh)* | *0,067* | *98%* | *98%* | *75%* | *100%* | *100%* | *100%* | *100%* | *23%* |

## 6. Thảo luận

1. **Đan xen giữa các bit là bài toán của bộ tối ưu, và đã giải được.** Mục tiêu biên cộng secant đưa GN khấu hao tới gần GN chính xác với 1/11 chi phí. Không bit nào còn bị đảo dấu có hệ thống.
2. **Độ bền là bài toán của carrier.** Chỉ cần chọn lại carrier (không đổi bộ tối ưu) đã giảm độ lệch hệ thống dưới tấn công 5–10 lần, tăng độ lợi 7,7 lần và giảm LPIPS. Khi độ lệch hệ thống gần bằng 0, tăng margin làm xác suất lật bit giảm nhanh, điều không làm được với carrier cũ.
3. **Chéo hoá đồng thời có hiệu quả đúng như dự đoán ở mức nhóm.** GN 1 bước khôi phục khoá khi gộp 16 ảnh tăng từ 48% lên 88%, với chi phí bằng Inject-1. Khi gộp, độ bền với noise cũng tăng mạnh (FKR₁₆ dưới noise: 6% với β 0, 97% với β 3). Nhưng **từng ảnh vẫn chỉ khoảng 3% đủ 32 bit sau 1 bước**: reader phi tuyến, nên một bước tuyến tính hoá không đủ, kể cả với G_i chính xác.
4. **Đánh đổi với ràng buộc của mentor.**
    - Đủ khoá ở mức nhóm với 1 pass: đạt (FKR₁₆ 88%).
    - Đủ 32 bit trên từng ảnh: cần 3–5 pass (+18–31% thời gian sinh ảnh).
    - Bền dưới JPEG/blur ở mức khoảng 90%: cần margin khoảng 2,5, khi đó LPIPS khoảng 0,03.
5. **Chưa giải được.**
    - Noise và JPEG30 còn 60–80% trên từng ảnh. Nhiễu theo từng ảnh do các tấn công này gây ra vẫn khoảng 1σ.
    - Crop90 dưới 20%, vì crop không có trong kênh khi thiết kế carrier.

## 7. Giới hạn

- Đánh giá trên 96–160 ảnh validation. Chưa dùng tập test, chưa có khoảng tin cậy.
- Carrier khớp kênh thay khoá và verifier: kết quả không so trực tiếp được với teacher twophase hay các student dùng carrier Structure32 đóng băng.
- Nhúng tối ưu trên đường latent. Kênh tấn công chỉ được dùng khi thiết kế carrier và khi đánh giá, không dùng lúc nhúng.
- Chưa đo **radioactivity** (student học từ ảnh nhúng bằng carrier mới), cũng chưa đo FPR trên ảnh sạch với ngưỡng τ mới. Ảnh sạch có FKR = 0, nhưng τ của carrier mới chưa được calibrate.
- Hướng có độ lợi lớn nhất (trị riêng khoảng 5400, gấp khoảng 9 lần hướng thứ hai) cần được kiểm tra xem có tương ứng với một biến đổi dễ thấy bằng mắt hoặc dễ bị xoá hay không.
- Độ mới (novelty) so với các công trình đã công bố chưa được rà soát tài liệu đầy đủ.

## 8. Hướng tiếp theo

1. Đưa crop/xoay nhẹ và nhiễu mạnh hơn vào kênh khi ước lượng Γ và S_att. Thêm ràng buộc bất biến hình học (đặc trưng đã được pooling toàn cục nên có lợi thế tự nhiên).
2. Nhúng có ý thức kênh với chi phí thấp: dùng Γ để định hướng bước (preconditioner theo kênh) thay cho Jacobian thuần trên đường latent.
3. Mã hoá kênh: trải 32 bit lên N > 32 toạ độ (mã tuyến tính + giải mã mềm) để từng ảnh đạt đủ khoá mà không cần thêm bước.
4. Calibrate τ trên 5000 ảnh sạch, đo FPR, chạy bộ 7–18 tấn công trên tập test, rồi thử radioactivity với student SD1.4 LoRA r4.

---

## Phụ lục A. Baseline TrustMark trên teacher SD3.5 (server .21)

- **Teacher.**
    - SD3.5 Medium (revision b940f670) được host trên GPU1 của .21. Ảnh sinh trên prompt structure32 với cùng setting teacher SD3.5 của ta: BF16, 40 bước, CFG 4,5, 512 px, seed = image_id.
    - **Đối chiếu sha256 với ảnh sạch trên .23: 11.000/11.000 ảnh trùng từng bit** (train 5000, test 1000, calibration 5000).
- **Watermark.** Code tác giả và checkpoint Q gốc đã dùng cho luồng SD2.1: ECC tắt, khoá 100 bit default_rng(0), `encode(…, MODE='binary')` với độ mạnh mặc định 1,0, nhúng hậu xử lý.
- **Chấm teacher.**
    - Ngưỡng phát hiện: khớp trên 60/100 bit, ứng với FPR 0,58% trên 5000 ảnh calibration sạch và 0,6% trên 1000 ảnh test sạch.
    - Trên 1000 ảnh test có watermark: bit acc 99,97%, khớp đủ 100 bit 97,8%, phát hiện 100%. LPIPS so với ảnh sạch 0,0016.
- **Student (đang chạy).** Janus-Pro-1B, BK-SDM-Small, SANA-0.6B, mỗi model × {full FT, LoRA r4, r16, r32}, 12500 bước. Chấm bằng decoder TrustMark: bit acc 100 bit, TPR@1%FPR với ngưỡng 60, TPR tại 1% FPR của chính student gốc. Kết quả ghi vào `metrics_trustmark.csv`.

## Phụ lục B. Code và dữ liệu

| Nội dung | File |
|---|---|
| Inject-K gốc, verifier, chất lượng | `structure32_inference/method.py` |
| P3 Inject-1+ | `structure32_inference/pilot/inject1plus.py` |
| P4 Broyden | `structure32_inference/pilot/broyden.py` (kết quả: `.21:/var/lib/structure32_inference_broyden/broyden.json`) |
| P5 carrier khớp kênh | `structure32_inference/pilot/cm.py` (`cm/cm.json`, `cm/carrier_new.pt`) |
| P6 chéo hoá + margin | `structure32_inference/pilot/cm2.py` (`cm2/cm2.json`, `cm2/carriers.pt`, `cm2/design_stats.pt`, `cm2/subspace_grams.pt`) |
| Teacher TrustMark SD3.5 | `structure32_sd35/trustmark21/gen_trustmark.py` (`.21:/var/lib/sd35_trustmark`) |
| Student 12 luồng | `radioactive_students/` (`VERIFIER=trustmark`) |
