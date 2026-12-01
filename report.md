# Báo cáo Day 17 · Viết và kiểm thử MLP, CNN (và Diffusion)

**Môi trường thực nghiệm:** CPU (`torch 2.15.0+cpu`), `n_train = 55,000` ảnh MNIST, `epochs = 2` cho toàn bộ thí nghiệm phân loại (`results.csv`).

---

## 1. So sánh MLP và CNN: Tham số, Độ chính xác và Vai trò của Weight Sharing

| Model | Config | Params | `val_acc` (3 seed) | `test_acc` (3 seed) | `train_s` (TB) | `p95_ms` (TB) |
|---|---|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.23 ± 0.41% | 95.83 ± 0.34% | 2.3 s | 0.091 ms |
| `cnn` | `w8-flatten` | 9,098 | 98.09 ± 0.12% | 98.47 ± 0.11% | 23.6 s | 0.436 ms |

- **Kết quả:** `cnn` (`w8-flatten`) chỉ dùng **9,098 tham số** — ít hơn **5.59 lần** so với `raw_mlp` (50,890 tham số), nhưng đạt `val_acc` cao hơn **+2.86 điểm phần trăm** (`98.09%` vs `95.23%`) và `test_acc` cao hơn **+2.64 điểm phần trăm** (`98.47%` vs `95.83%`), đồng thời có phương sai giữa các seed nhỏ hơn rõ rệt (`±0.12%` vs `±0.41%`).
- **Vai trò của dùng chung kernel (weight sharing):**
  - `raw_mlp` duỗi ảnh 28×28 thành vector 784 phần tử và cấp một trọng số riêng cho từng pixel ở từng vị trí; nếu một nét ngang hay nét cong xuất hiện ở góc khác nhau, MLP phải học lại từ đầu.
  - `cnn` dùng cùng một bộ lọc 3×3 trượt qua mọi vị trí của ảnh (`F.unfold` + nhân ma trận chung). Nhờ **dùng chung trọng số** và **tính cục bộ (locality)**, số tham số giảm mạnh nhưng mỗi bộ lọc nhận tín hiệu học từ toàn bộ các vùng ảnh, giúp tổng quát hóa tốt hơn và kháng dịch chuyển ban đầu tốt hơn (`val_shift4`: `60.33%` so với `27.96%` của MLP).

---

## 2. Kiểm thử xáo pixel (`--permute`) ở Seed 0

| Model | Config | `val_acc` (gốc) | `val_acc` (xáo) | Chênh lệch `val_acc` | `test_acc` (gốc) | `test_acc` (xáo) | Chênh lệch `test_acc` |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 94.82% | 95.28% | +0.46 pp | 95.52% | 95.86% | +0.34 pp |
| `cnn` | `w8-flatten` | 98.18% | 94.56% | **-3.62 pp** | 98.48% | 94.92% | **-3.56 pp** |

- **Giải thích ảnh hưởng của vị trí tương đối giữa các pixel:**
  - Với `raw_mlp`, phép hoán vị cố định trên 784 pixel chỉ tương đương đổi thứ tự các hàng của ma trận trọng số `W1`. MLP hoàn toàn **bất biến với thứ tự pixel** (permutation-invariant), nên độ chính xác hầu như không đổi (chênh lệch nhẹ `+0.46 pp` do ngẫu nhiên khởi tạo/thứ tự batch).
  - Ngược lại, `cnn` dựa mạnh vào **thiên kiến quy nạp không gian** (spatial inductive bias): các pixel kề nhau tạo thành cạnh và nét trong cửa sổ 3×3. Khi xáo pixel, cấu trúc lân cận bị phá vỡ hoàn toàn, làm các kernel 3×3 mất ý nghĩa hình học; `val_acc` của CNN tụt **3.62 điểm phần trăm** (`98.18% → 94.56%`), thậm chí xuống thấp hơn cả MLP trên ảnh xáo (`94.56%` vs `95.28%`).

---

## 3. So sánh các thay đổi ở Bước 3 (Seed 0) và Đánh đổi kiến trúc

CNN gốc (`cnn w8-flatten`, seed 0) có `val_acc = 98.18%` (`0.9818`) → ngưỡng giữ lại là `val_acc ≥ 97.68%` (giảm tối đa 0.5 điểm phần trăm).

| Model | Config | Thay đổi | Params | `val_acc` | `val_shift4` | Đạt ngưỡng? | `p95_ms` | `train_s` | `test_acc` | `shift4_acc` |
|---|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `cnn` | `w8-flatten` | Baseline gốc | 9,098 | 98.18% | 61.40% | Baseline | 0.468 ms | 24.1 s | 98.48% | 62.90% |
| `cnn` | `w8-flatten-aug2` | `--augment 2` | 9,098 | 98.02% | **90.94%** | Đạt | 0.417 ms | 24.9 s | 98.58% | 91.72% |
| `cnn` | `w8-flatten-bn` | `--bn` | 9,146 | 98.16% | 64.16% | Đạt | 0.767 ms | 26.9 s | 98.50% | 66.92% |
| `cnn` | `w8-gap` | `--head gap` | 1,418 | 66.14% | 64.86% | Loại | 0.427 ms | 23.6 s | 66.87% | 65.03% |
| `lstm` | `default` | Kiến trúc hồi quy | 24,714 | 96.98% | 49.82% | Loại | 0.670 ms | 11.6 s | 97.52% | 50.87% |
| `cnn_attn` | `default` | CNN + Self-Attention | 15,306 | 97.82% | 86.80% | Đạt | 1.427 ms | 47.2 s | 97.94% | 87.02% |

- **Phân tích các hướng thử nghiệm và đánh đổi:**
  - **`cnn_attn` (`default`) vs `cnn` gốc:** Kết hợp conv stem với 1 block self-attention (49 token 7×7) và global pooling giúp `val_shift4` nhảy vọt lên **86.80%** (+25.40 pp so với CNN gốc) trong khi vẫn giữ `val_acc = 97.82%`. Tuy nhiên đánh đổi rất rõ về tài nguyên: tham số tăng **1.68×** (15,306 vs 9,098), thời gian train gần gấp đôi (**47.2 s** vs 24.1 s) và độ trễ dự đoán `p95_ms` tăng hơn **3×** (**1.427 ms** vs 0.468 ms) do phép tính attention $O(T^2)$.
  - **`lstm` (`default`) vs `cnn` gốc:** Đọc tuần tự 28 hàng (mỗi hàng 28 pixel) huấn luyện nhanh hơn CNN gốc trên CPU (**11.6 s** vs 24.1 s) nhưng cần **2.7×** số tham số (24,714), `val_acc` thấp hơn (`96.98%`) và dễ tổn thương khi dịch ngang 4 pixel (`val_shift4 = 49.82%`) vì mỗi bước nhận nguyên một vector hàng theo tọa độ cột cố định.
  - **`cnn w8-gap`:** Bỏ `flatten` và lấy trung bình toàn ảnh giúp mô hình gần như bất biến dịch chuyển (`val_acc = 66.14%` so với `val_shift4 = 64.86%`, chỉ giảm 1.28 pp) với vỏn vẹn 1,418 tham số, nhưng với `width=8` (chỉ 16 kênh) và bỏ sạch thông tin vị trí tương đối trên–dưới/trái–phải, mô hình không phân biệt đủ tốt các chữ số đối xứng.
  - **`cnn w8-flatten-bn`:** BatchNorm cải thiện nhẹ `val_shift4` (+2.76 pp) nhưng tăng `p95_ms` lên 0.767 ms và chưa giải quyết được gốc rễ việc tầng `flatten` học bám tọa độ cố định.

---

## 4. Cấu hình được chọn, Kết quả 3 Seed và Rủi ro thực tế

- **Cấu hình chọn:** `model = cnn`, `config = w8-flatten-aug2` (`python train.py --model cnn --augment 2`).
- **Lý do chọn (theo tập validation):** Trong 3 cấu hình đạt ngưỡng `val_acc ≥ 97.68%` ở seed 0 (`w8-flatten-aug2`, `w8-flatten-bn`, `cnn_attn`), `cnn w8-flatten-aug2` có **`val_shift4` cao nhất (`90.94%`)**, vượt `cnn_attn` (+4.14 pp) và `w8-flatten-bn` (+26.78 pp), đồng thời giữ nguyên 9,098 tham số và không làm tăng độ trễ suy luận.

### Đối chiếu qua 3 seed (`seed = 0, 1, 2`)

| Chỉ số | `cnn w8-flatten` (gốc) | `cnn w8-flatten-aug2` (chọn) | Chênh lệch |
|---|---:|---:|---:|
| Params | 9,098 | 9,098 | 0 |
| `val_acc` | 98.09 ± 0.12% | 97.91 ± 0.10% | -0.18 pp |
| `val_shift4` | 60.33 ± 1.40% | **90.11 ± 0.74%** | **+29.78 pp** |
| `test_acc` | 98.47 ± 0.11% | **98.50 ± 0.08%** | +0.03 pp |
| `shift2_acc` | 95.29 ± 0.66% | **97.73 ± 0.09%** | +2.44 pp |
| `shift4_acc` | 62.82 ± 1.45% | **91.05 ± 0.60%** | **+28.23 pp** |
| `train_s` | 23.6 ± 0.4 s | 24.7 ± 0.5 s | +1.1 s |
| `p95_ms` | 0.436 ± 0.059 ms | 0.585 ± 0.150 ms | +0.149 ms |

Trên tập test qua 3 seed, `cnn w8-flatten-aug2` giữ nguyên độ chính xác ảnh gốc (`98.50 ± 0.08%` vs `98.47 ± 0.11%`), nâng `shift2_acc` lên `97.73 ± 0.09%`, và đặc biệt nâng `shift4_acc` từ `62.82 ± 1.45%` lên **`91.05 ± 0.60%`** (tăng +28.23 điểm phần trăm, vượt xa độ lệch chuẩn).

- **Một rủi ro khi dùng thực tế:** Augmentation `--augment 2` chỉ dịch ảnh trong phạm vi `[-2, +2]` pixel trên nền đồng nhất; tầng đầu ra vẫn là `flatten` (gắn với lưới 7×7 cố định). Do đó nếu dữ liệu thực tế có chữ số bị **dịch lệch lớn hơn (> 4–6 pixel)**, **xoay/nghiêng góc mạnh**, **co giãn tỉ lệ**, hoặc **nền nhiễu/bóng đổ**, độ chính xác vẫn sẽ suy giảm mạnh vì mô hình mới chỉ học bù dịch chuyển nhỏ từ dữ liệu tăng cường chứ chưa thực sự bất biến hình học.

---

## 5. Bước 4 (Bonus) · Tiny DDPM Diffusion

Huấn luyện `TinyUNet` (349,633 tham số, có self-attention tại độ phân giải 7×7) với `python diffuse.py --epochs 3 --n-train 20000` trên CPU (`train_s = 478.8 s`, loss giảm từ `0.2101` → `0.0542` → `0.0445`). Kết quả lấy mẫu 64 ảnh (`ddim_eta1`, `diffusion.csv`):

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | Thời gian / lần gọi (`ms_per_call`) | Ảnh mẫu |
|---:|---:|---:|---|
| 200 | 17.30 s | 86.5 ms | `samples_200.png` |
| 20 | 1.91 s | 95.3 ms | `samples_20.png` |
| 5 | 0.42 s | 83.6 ms | `samples_5.png` |

- **Nhận xét:** Thời gian sinh ảnh tỉ lệ gần như tuyến tính với số lần gọi mạng (`17.30 s → 1.91 s → 0.42 s`, mỗi lượt forward 64 ảnh ổn định quanh ~84–95 ms). Giảm từ 200 xuống 20 bước giúp tăng tốc **~9.1×** trong khi vẫn giữ được nét chữ số nhận diện được; giảm tiếp xuống 5 bước tăng tốc **~41×** nhưng bước nhảy quá thô khiến nhiều mẫu bị mờ, đứt nét hoặc còn nhiễu.
