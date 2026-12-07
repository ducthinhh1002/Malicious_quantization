# Báo cáo pilot: sửa lỗi đảo bit khi chèn Structure32 vào latent (mục tiêu biên từng bit + Gauss–Newton)

Ngày chạy: 06/12/2026, server `.23`, GPU 0. Đây là **pilot thăm dò**, chạy một lần (một seed), trên **96 prompt validation** (chỉ số 0–95). Ma trận Gram được ước lượng trên 40 prompt validation khác (chỉ số 160–199). Tập test không được dùng để chọn hay tinh chỉnh bất cứ thứ gì. Twophase là ngoại lệ duy nhất: nó chỉ là mốc tham chiếu, đo trên 96 ảnh test có sẵn của nó.

Code và kết quả nằm trong `/var/lib/structure32_inference/pilot` trên `.23`: `pilot.py`, `pilot.log`, `pilot.json`, `att2.py`, `att2.json`, cùng ảnh và cache điểm. Bản sao code local: `structure32_inference/pilot/`.

## 1. Bối cảnh và vấn đề

Phương pháp không train "Inject-K" (báo cáo `BAO_CAO_STRUCTURE32_INFERENCE`) hoạt động như sau. Sau 50 bước khử nhiễu của SD2.1, latent cuối z₀ được đẩy theo gradient của loss MSE tới mục tiêu `q_target = q₀ + a·s`. Trong đó:

- q là 32 toạ độ PCA (đã chuẩn hoá) của đặc trưng reader;
- s ∈ {±1}³² là khoá;
- a là độ dịch cần thiết để điểm đạt τ + σ.

Kết quả của Inject-1 (η = 4):

- điểm liên tục đạt ngưỡng ở 95,9% ảnh;
- nhưng bit TPR (≥ 24/32 bit đúng) chỉ 55,8%;
- và gộp ảnh **không bao giờ khôi phục được khoá**, vì bit 13, 16 và 30 có trung bình bị đẩy **ngược dấu** một cách có hệ thống.

Pilot này kiểm tra hai câu hỏi:

1. Vì sao có bit bị đẩy ngược?
2. Sửa thế nào?

## 2. Thiết lập chung

| Thành phần | Mô tả |
|---|---|
| Sinh ảnh | SD2.1 sạch, PNDM 50 bước, CFG 7,5, 512 px, FP16; seed = 1e6·seed + image_id (giống mọi thí nghiệm trước) |
| Reader | UNet SD2.1 sạch (FP32) tại t = 0, có điều kiện prompt; lấy output mid-block, rồi global average pooling. Không train. |
| Carrier | `q = (f − μ) B / σ`, 32 hướng PCA; khoá s; bit j đúng khi `s_j·q_j > 0` |
| Verifier | PNG → RGB → VAE encode (posterior mean) → reader → q. Cùng carrier, ngưỡng τ = 0,4628. |
| Chỉ số | Bit acc; **bit TPR** = tỉ lệ ảnh có ≥ 24/32 bit đúng; tỉ lệ ảnh đúng cả 32 bit; trung bình theo từng bit của `s_j·q_j` (bit yếu nhất, số bit có trung bình âm); LPIPS (alex) và PSNR so với ảnh clean cùng prompt và seed |
| Mọi biến thể | Chỉ thay đổi latent cuối z₀; mọi trọng số đều đóng băng; decode bằng VAE gốc |

## 3. Chẩn đoán: nhiễu chéo giữa các bit qua ma trận Gram

### 3.1 Lập luận

Quanh z, xấp xỉ tuyến tính cho `δq ≈ J δz`, với J = ∂q/∂z có kích thước 32 × (4·64·64).

Mọi bước theo gradient của một loss trên q đều có dạng `δz ∝ Jᵀ c`, với c là vector "yêu cầu" trên 32 toạ độ. Khi đó toạ độ thực sự thay đổi theo:

```
δq ≈ J Jᵀ c = G c,        G = J Jᵀ  (ma trận Gram 32×32)
```

Nếu G không chéo, yêu cầu tăng đều mọi bit (c = s) sẽ cho phản hồi `s ⊙ (G s)`. Thành phần nào của phản hồi âm là bit bị **đẩy ngược**, dù đi đúng hướng gradient. Như vậy lỗi đảo bit là thuộc tính hình học của reader, không phải do bước quá lớn.

### 3.2 Đo G

J được tính chính xác bằng 32 lần backward tại z₀ của 40 ảnh validation (chỉ số 160–199).

| Đại lượng | Giá trị |
|---|---|
| Trị riêng của Ḡ (trung bình 40 ảnh) | 1,18 → 37,8; **số điều kiện ≈ 32** |
| Đường chéo của Ḡ (độ nhạy riêng từng bit) | 4,6 → 13,9 (bit dễ nhất nhạy gấp khoảng 3 lần bit khó nhất) |
| Bit có phản hồi âm khi yêu cầu dịch đều, dự đoán từ Ḡ | **15, 16, 30** |
| Tương quan giữa phản hồi dự đoán và độ dịch quan sát ở Inject-1 η = 0,25 (32 bit) | **0,96** |
| Phản hồi chuẩn hoá của bit 15 / 16 / 30 (trung bình 1,0) | −0,56 / −0,03 / −1,18 |
| Tỉ lệ ảnh có phản hồi âm ở bit 13 / 15 / 16 / 30 | 20% / 50% / 45% / 83% |
| Độ biến thiên của G giữa các ảnh: tỉ lệ cường độ G_i so với Ḡ | 0,18 → 2,9 (phân vị 0–100%) |
| Sai lệch tương đối của G_i so với Ḡ sau khi chỉnh cường độ | 0,66 |

Ở η = 0,25 (bước rất nhỏ, vùng gần tuyến tính), Inject-1 quan sát được đúng ba bit âm là 15, 16 và 30. Ở η = 4, bit 13 cũng bị đảo (+0,07 thành −0,34) vì phi tuyến. Chẩn đoán bằng G giải thích được phần lỗi tuyến tính. Bước cố định cỡ lớn thì làm lỗi nặng thêm: loss tăng từ 0,43 lên 1,99 sau bước đầu.

### 3.3 Nút thắt thứ hai: mục tiêu cộng

Mục tiêu `q₀ + a·s` chỉ cộng thêm a ≈ 0,64σ vào toạ độ gốc của từng bit. Bit nào gốc đang sai với biên lớn hơn a thì vẫn sai, kể cả khi tối ưu hoàn hảo.

Với toạ độ gốc xấp xỉ N(0, 1), trần bit acc là Φ(0,64) ≈ 0,74. Inject-1 η = 4 đo được 0,739 trong latent, tức đã chạm trần này.

## 4. Phương pháp đề xuất

### 4.1 Mục tiêu theo biên từng bit (thay mục tiêu cộng)

```
q*_j = s_j · max(s_j q_j, m)        phần dư:  r = s ⊙ max(m − s ⊙ q, 0)
```

Bit đã đúng với biên ≥ m thì không bị động tới; chỉ bit sai hoặc yếu mới bị đẩy, đến biên m. Pilot thử m = 0,5 và m = 1,0 (đơn vị σ của toạ độ).

### 4.2 Bước Gauss–Newton có giảm chấn (thay gradient chuẩn hoá)

```
δz = Jᵀ (G + λ ḡ I)⁻¹ r,       λ = 0,05,  ḡ = trung bình đường chéo của G
```

Theo xấp xỉ tuyến tính, δq ≈ G (G + λḡI)⁻¹ r ≈ r: mỗi bit nhận đúng độ dịch nó cần, không còn nhiễu chéo. Ba biến thể:

- **GN chính xác:** tính J của từng ảnh tại mỗi bước (32 backward), rồi giải hệ 32 × 32.
- **GN khấu hao:** dùng Ḡ ước lượng trước trên 40 ảnh khác. Cotangent `w = (Ḡ + λI)⁻¹ r`, và `δz = ∇_z (q · w)`, nên chỉ cần 1 backward mỗi bước như Inject-1.
- **GN khấu hao + line-search:** thêm 1 lần forward để tính `d = q(z + δz) − q(z)`, rồi nhân δz với `α = clip(⟨r, d⟩ / ‖d‖², 0, 1)`.

### 4.3 Metric thông thấp (thử để tăng độ bền)

Với K là lọc Gauss trong latent (σ = 2), bước được thay bằng:

```
δz = K Kᵀ Jᵀ (J K Kᵀ Jᵀ + λI)⁻¹ r
```

Nhiễu loạn bị ép vào tần số thấp, với hy vọng sống sót tốt hơn qua JPEG và blur.

### 4.4 Các biến thể so sánh

| Tên | Mục tiêu | Bước | Số bước |
|---|---|---|---|
| Inject-1 (cũ, η = 4) | cộng | gradient chuẩn hoá | 1 |
| Cộng + GN chính xác | cộng | GN chính xác | 3 |
| Biên 0,5 + gradient | biên 0,5 | gradient chuẩn hoá, η = 0,5 | 5 |
| Biên 0,5 + GN khấu hao + LS | biên 0,5 | GN khấu hao + line-search | 1 / 3 / 5 |
| Biên 0,5 + GN chính xác | biên 0,5 | GN chính xác | 1 / 2 / 3 |
| Biên 1,0 + GN chính xác | biên 1,0 | GN chính xác | 3 |
| Biên 0,5 / 1,0 + GN thông thấp | biên 0,5 / 1,0 | GN chính xác, metric thông thấp σ = 2 | 3 |

## 5. Kết quả

### 5.1 Verifier PNG, không tấn công (96 prompt validation)

| Biến thể | Bit acc | Bit TPR ≥24/32 | Đúng cả 32 bit | TPR điểm ≥ τ | Bit yếu nhất (TB) | Số bit âm | LPIPS | PSNR | ‖δz‖/‖z₀‖ |
|---|---|---|---|---|---|---|---|---|---|
| Clean | 0,497 | 1,0% | 0% | 0% | — | — | — | — | — |
| Inject-1 η = 4 (cũ) | 0,745 | 52,1% | 0% | 97,9% | −0,42 | 3 | 0,0064 | 40,7 | 3,5% |
| Cộng + GN chính xác (3) | 0,720 | 42,7% | 0% | 92,7% | +0,34 | 0 | 0,0035 | 43,8 | 2,0% |
| Biên 0,5 + gradient (5) | 0,806 | 84,4% | 1,0% | 72,9% | −0,04 | 1 | 0,0020 | 46,1 | 1,6% |
| Biên 0,5 + GN khấu hao + LS (1) | 0,649 | 16,7% | 0% | 14,6% | +0,12 | 0 | 0,0020 | 46,8 | 1,5% |
| Biên 0,5 + GN khấu hao + LS (3) | 0,796 | 78,1% | 0% | 51,0% | +0,20 | 0 | 0,0034 | 44,0 | 2,0% |
| Biên 0,5 + GN khấu hao + LS (5) | 0,868 | 91,7% | 5,2% | 80,2% | +0,28 | 0 | 0,0042 | 42,9 | 2,3% |
| Biên 0,5 + GN chính xác (1) | 0,778 | 67,7% | 0% | 44,8% | +0,13 | 0 | 0,0048 | 42,6 | 2,4% |
| Biên 0,5 + GN chính xác (2) | 0,927 | 99,0% | 18,8% | 91,7% | +0,31 | 0 | 0,0064 | 41,1 | 2,8% |
| Biên 0,5 + GN chính xác (3) | 0,957 | 99,0% | 36,5% | 95,8% | +0,36 | 0 | 0,0070 | 40,6 | 3,0% |
| **Biên 1,0 + GN chính xác (3)** | **0,991** | **100%** | **84,4%** | **100%** | **+0,60** | **0** | 0,0126 | 37,6 | 4,3% |
| Biên 0,5 + GN thông thấp (3) | 0,816 | 81,3% | 1,0% | 47,9% | +0,13 | 0 | 0,0693 | 26,2 | 17,5% |
| Biên 1,0 + GN thông thấp (3) | 0,858 | 89,6% | 5,2% | 82,3% | +0,14 | 0 | 0,1267 | 22,7 | 26,4% |
| *Twophase (tham chiếu, 96 prompt test)* | *0,802* | *83,3%* | *0%* | *99,0%* | *+0,21* | *0* | *0,37* | *15,8* | — |

LPIPS và PSNR của twophase lấy từ đánh giá đầy đủ trên 1.000 ảnh test.

Trong latent (chưa qua decode → PNG → encode), cả hai bản GN chính xác 3 bước (biên 0,5 và biên 1,0) đều đạt bit acc 1,000 và đúng cả 32 bit ở **100% ảnh**. Phần mất mát khi qua PNG là do nhiễu decode/encode. Vì thế biên 1,0 (lớn hơn nhiễu này) cho kết quả PNG tốt hơn hẳn biên 0,5.

### 5.2 Hội tụ: ‖r‖² trung bình ở đầu mỗi bước

| Biến thể | Bước 1 | Bước 2 | Bước 3 | Bước 4 | Bước 5 |
|---|---|---|---|---|---|
| Cộng + GN chính xác | 0,421 | 0,085 | 0,0095 | | |
| Biên 0,5 + GN chính xác | 1,005 | 0,155 | 0,0136 | | |
| Biên 1,0 + GN chính xác | 1,877 | 0,475 | 0,077 | | |
| Biên 0,5 + GN khấu hao + LS | 1,005 | 0,368 | 0,182 | 0,108 | 0,070 |
| Biên 0,5 + GN thông thấp | 1,005 | 0,487 | 0,185 | | |
| Biên 1,0 + GN thông thấp | 1,877 | 1,170 | 0,599 | | |

GN chính xác giảm phần dư khoảng 7–10 lần mỗi bước, tức gần hội tụ bậc hai. Inject-1 cũ thì loss **tăng** từ 0,43 lên 1,99 sau bước đầu.

Với GN khấu hao, bán kính phổ của `I − G_i Ḡ⁻¹` trên ảnh ngoài mẫu có trung bình 4,6 (lớn nhất 42,7), lớn hơn 1. Nghĩa là không có line-search thì bước khấu hao phân kỳ; có line-search thì hội tụ nhưng chậm.

### 5.3 Độ bền: 4 phép tấn công tự chọn (không phải bộ 18 attack)

Bốn phép tấn công:

- JPEG chất lượng 50 (PIL);
- Gaussian blur bán kính 2 (PIL);
- resize 512 → 256 → 512 (bicubic);
- nhiễu Gauss cộng σ = 0,05 (thang [0, 1]).

Twophase đo trên 96 ảnh test của nó; các biến thể khác đo trên 96 ảnh validation.

**Bit TPR (≥ 24/32):**

| Ảnh | Không tấn công | JPEG 50 | Blur r=2 | Resize 50% | Nhiễu 0,05 |
|---|---|---|---|---|---|
| Clean | 1,0% | 0% | 0% | 0% | 0% |
| Inject-1 η = 4 (cũ) | 52,1% | 13,5% | 6,2% | 51,0% | 2,1% |
| Biên 0,5 + GN chính xác | 99,0% | 10,4% | 0% | 39,6% | 2,1% |
| Biên 1,0 + GN chính xác | 100% | 21,9% | 5,2% | 77,1% | 12,5% |
| Biên 0,5 + GN thông thấp | 81,3% | 6,2% | 1,0% | 12,5% | 0% |
| Biên 1,0 + GN thông thấp | 89,6% | 11,5% | 3,1% | 33,3% | 1,0% |
| Twophase | 83,3% | 12,5% | 20,8% | 71,9% | 28,1% |

**Bit acc / TPR điểm ≥ τ:**

| Ảnh | JPEG 50 | Blur r=2 | Resize 50% | Nhiễu 0,05 |
|---|---|---|---|---|
| Clean | 0,473 / 0% | 0,519 / 1,0% | 0,524 / 2,1% | 0,468 / 0% |
| Inject-1 η = 4 (cũ) | 0,565 / 28,1% | 0,622 / 53,1% | 0,736 / 92,7% | 0,557 / 10,4% |
| Biên 1,0 + GN chính xác | 0,590 / 26,0% | 0,624 / 58,3% | 0,802 / 97,9% | 0,595 / 6,2% |
| Twophase | 0,591 / 30,2% | 0,680 / 93,8% | 0,769 / 100% | 0,686 / 40,6% |

**Chính phép tấn công làm lệch toạ độ của ảnh clean bao nhiêu** (96 ảnh test clean, đơn vị σ):

| Tấn công | Độ lệch hệ thống TB theo bit (trị tuyệt đối của trung bình Δq_j) | Nhiễu theo từng ảnh (độ lệch chuẩn Δq_j) |
|---|---|---|
| JPEG 50 | 0,72 | 0,92 |
| Blur r=2 | 0,94 | 0,92 |
| Resize 50% | 0,49 | 0,71 |
| Nhiễu 0,05 | 0,28 | 0,74 |

Phép tấn công tự nó dịch toạ độ của reader một lượng ngang hoặc lớn hơn biên của watermark (0,5–1,0σ), cả lệch hệ thống lẫn nhiễu. Vì vậy mọi phương pháp dùng verifier hiện tại đều sụp dưới JPEG, blur và nhiễu, kể cả twophase đã train.

## 6. Nhận xét

1. **Chẩn đoán đúng.** Lỗi đảo bit của Inject-K là nhiễu chéo qua ma trận Gram của reader: G dự đoán đúng các bit âm, tương quan 0,96. Lỗi này không sửa được bằng cách chỉnh η.
2. **Cần cả hai thành phần.** Chỉ sửa bước (cộng + GN) thì hết bit âm nhưng bit TPR vẫn bị trần Φ(a) giới hạn (42,7%). Chỉ sửa mục tiêu (biên + gradient) thì vẫn còn 1 bit âm (84,4%). Biên + GN chính xác đạt 99–100%.
3. **Biên 1,0 + GN chính xác 3 bước** vượt twophase về mọi chỉ số fingerprint khi không tấn công: bit TPR 100% so với 83%, đúng cả khoá 84% so với 0%. Chất lượng ảnh tốt hơn khoảng 30 lần theo LPIPS (0,013 so với 0,37), và không cần train.
4. **GN khấu hao không thay được GN chính xác**, vì G thay đổi mạnh theo từng ảnh. GN chính xác cần 32 backward mỗi bước. Theo ước tính thô (chưa benchmark), 3 bước tốn khoảng 1–1,5 giây mỗi ảnh, so với 0,1 giây của Inject-1.
5. **Metric thông thấp thất bại:** chất lượng giảm mạnh (LPIPS 0,07–0,13), không hội tụ trong 3 bước, và không bền hơn.
6. **Độ bền chưa đạt.** Phương pháp không làm watermark bền hơn twophase dưới JPEG, blur và nhiễu. Nguyên nhân chính là verifier: chính phép tấn công đã làm lệch toạ độ khoảng 0,3–0,9σ.

## 7. Giới hạn

- Một lần chạy, 96 prompt validation, một seed. Chưa có khoảng tin cậy.
- Twophase được đo trên 96 prompt test, khác bộ prompt với các biến thể còn lại.
- Bốn phép tấn công là phép tự chọn, chưa phải bộ 18 attack chuẩn.
- Thời gian chạy của GN chính xác chưa được benchmark.
- Chưa thử tính truyền sang student (radioactivity).

## 8. Hướng tiếp theo đề xuất

- Đưa kênh tấn công vào chính bước chèn: tính biên và Jacobian sau chuỗi decode → tấn công khả vi → encode, lấy kỳ vọng trên nhiều phép tấn công.
- Hoặc chọn lại các hướng PCA bất biến với tấn công. Cách này đổi carrier và verifier, nên phải train lại twophase.
- Thử tính truyền sang student với phương pháp chèn tốt nhất.
