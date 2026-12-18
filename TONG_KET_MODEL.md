# Tổng kết model nhận diện dơi *Hipposideros* (gửi team)

> Cập nhật: 03/11/2026. Chi tiết mọi thí nghiệm: [KET_QUA_THI_NGHIEM.md](KET_QUA_THI_NGHIEM.md). Số liệu gốc: `reports/final_v4/`.

## 1. Hệ thống gồm gì
- **Detector YOLOv8n**: tìm mặt và tai trong ảnh (mAP50 0.984).
- **Classifier 2 nhánh** (ảnh mặt + ảnh cặp tai, ảnh đầu vào 224×224): đoán loài.
  - Nếu ảnh không thấy tai, model chỉ dùng nhánh mặt.
  - Nếu độ tin cậy thấp, app báo "Không xác định" (có thể là loài khác).
- Mọi model ở dạng ONNX, **chỉ cần CPU**, chạy được trên Raspberry Pi 4 (OS 64-bit).

## 2. Sáu model trong gói (chọn ngay trong app)

| Tên trong app | Loài | Backbone | File | Ngưỡng "chắc chắn" |
|---|---|---|---|---|
| 3 loài · Large | *armiger, gentillis, poutensis* | MobileNetV3-Large, 40 epoch | 27 MB | 70% |
| **4 loài · Large** (mặc định) | + *scutinares* | MobileNetV3-Large, 40 epoch | 27 MB | 70% |
| 5 loài · Large | + *cineraceus* | MobileNetV3-Large, 40 epoch | 27 MB | 70% |
| 3 loài · Small | *armiger, gentillis, poutensis* | MobileNetV3-Small, 25 epoch | 10 MB | 70% |
| 4 loài · Small | + *scutinares* | MobileNetV3-Small, 25 epoch | 10 MB | 70% |
| 5 loài · Small | + *cineraceus* | MobileNetV3-Small, 25 epoch | 10 MB | 70% |

Detector dùng chung cho mọi model (12 MB). Model cuối được train trên **toàn bộ** dữ liệu (730 ảnh, 75 cá thể của 5 loài + 7 loài khác).

## 3. Bảng so sánh kết quả
Đánh giá bằng **cross-validation 5 fold chia theo cá thể**: ảnh test luôn thuộc cá thể chưa thấy khi train. Mỗi số là trung bình của 3 lần train (seed khác nhau), cùng một cách chia. "Hold-out" là thêm một tập test riêng gồm 9–12 cá thể.

### 3.1. Nếu app luôn trả lời (bỏ qua ngưỡng)

| | 3 loài Small | 3 loài **Large** | 4 loài Small | 4 loài **Large** | 5 loài Small | 5 loài **Large** |
|---|---|---|---|---|---|---|
| **Tỉ lệ ảnh đoán sai** (CV) | 4.2% | **3.1%** | 12.0% | **7.8%** | 17.2% | **11.9%** |
| Accuracy (CV) | 0.958 | **0.969** | 0.880 | **0.922** | 0.828 | **0.881** |
| Macro-F1 (CV) | 0.953 | **0.962** | 0.872 | **0.914** | 0.801 | **0.843** |
| Accuracy trên 3 loài chung (CV) | 0.958 | **0.969** | 0.898 | **0.939** | 0.859 | **0.922** |
| Cá thể bị đoán sai (CV, bỏ phiếu theo ảnh) | 0 / 58 | 0.7 / 58 | 2.3 / 69 | 1 / 69 | 5.7 / 75 | 3.3 / 75 |
| Tỉ lệ ảnh đoán sai (hold-out) | 16.0% | **11.4%** | 23.1% | **11.7%** | 25.6% | **17.2%** |

### 3.2. Khi app dùng ngưỡng 70% (cách app đang chạy)

| CV | 3 loài Small | 3 loài **Large** | 4 loài Small | 4 loài **Large** | 5 loài Small | 5 loài **Large** |
|---|---|---|---|---|---|---|
| Ảnh được trả lời "chắc chắn" | 79.2% | **83.5%** | 70.5% | **72.3%** | 64.0% | **67.9%** |
| **Sai trong số ảnh đã trả lời** | 0.7% | **0.0%** | 4.6% | **0.3%** | 5.4% | **3.9%** |
| Ảnh báo "cần chuyên gia xác nhận" | 20.8% | 16.5% | 29.5% | 27.7% | 36.0% | 32.1% |
| Ảnh loài khác lọt qua thành loài đã học | 41.6% | **24.6%** | 49.1% | **44.4%** | 29.3% | **25.3%** |

### 3.3. Tỉ lệ ảnh bị đoán sai theo từng loài (CV)

| Loài | 3 Small | 3 Large | 4 Small | 4 Large | 5 Small | 5 Large |
|---|---|---|---|---|---|---|
| *gentillis* | 3.1% | 1.0% | 8.2% | 3.6% | 14.9% | 5.6% |
| *armiger* | 10.0% | 3.3% | 15.6% | 6.7% | 14.4% | 6.7% |
| *poutensis* | 4.2% | 4.2% | 11.9% | 7.6% | 11.9% | 11.0% |
| *scutinares* | – | – | 18.3% | 13.5% | 22.2% | 13.5% |
| *cineraceus* | – | – | – | – | 30.2% | **46.5%** |

Cặp hay nhầm: *scutinares* ↔ *poutensis*; *cineraceus* ↔ *gentillis*. *cineraceus* chỉ có 6 cá thể nên còn rất yếu.

### 3.4. Tốc độ (PC, CPU, trung vị mỗi ảnh)
- Cả pipeline: khoảng 150–170 ms (detect khoảng 85 ms + crop khoảng 50 ms + classify).
- Classify: Small khoảng 9 ms, Large khoảng 15–17 ms.
- Raspberry Pi 4 chậm hơn PC nhiều lần. Nhóm điền số đo trên Pi vào đây: `__________`.

## 4. Chọn model nào?
- **4 loài · Large (mặc định):** cân bằng tốt nhất. Khi trả lời "chắc chắn" thì đúng 99.7%; khoảng 28% ảnh sẽ báo cần chuyên gia.
- **3 loài · Large:** chắc chắn nhất (gần như không sai), nhưng *scutinares* và *cineraceus* sẽ bị báo "Không xác định" hoặc nhầm.
- **5 loài · Large:** nhận được cả *cineraceus*, nhưng **là bản thử nghiệm**: gần một nửa ảnh *cineraceus* bị nhầm sang *gentillis*, và sai 3.9% ngay cả khi trả lời "chắc chắn".
- **Bản Small:** nhẹ hơn (10 MB) và nhanh hơn một chút, nhưng sai nhiều hơn rõ, nhất là ở 4 và 5 loài. Chỉ dùng khi máy quá yếu.
- Muốn bản 4–5 loài tốt hơn thì cần **thêm cá thể** (*cineraceus* 6, *armiger* 9, *scutinares* 11; mục tiêu 30). Các cách chỉnh model khác đã thử đều không giúp thêm (xem KET_QUA_THI_NGHIEM.md).

## 5. Hướng dẫn chạy

### Raspberry Pi / Linux
1. Chép cả thư mục `bat_app` sang Pi (USB, scp...). Pi phải cài **Raspberry Pi OS 64-bit**.
2. Cài đặt lần đầu (cần Internet):
   ```bash
   cd bat_app
   bash setup.sh
   ```
   Lệnh này tạo `.venv`, cài thư viện, rồi chạy thử trên ảnh mẫu.
3. Mở app: `bash run.sh`.
4. Trên điện thoại hoặc laptop cùng mạng, mở `http://<IP-của-Pi>:7860`. Xem IP của Pi bằng `hostname -I`.

### Windows
1. Nháy đúp `setup.bat` (lần đầu).
2. Nháy đúp `run.bat`, trình duyệt sẽ mở `http://127.0.0.1:7860`.

### Dùng app
- Chọn model ở ô **"Model (số loài)"**. Đổi model chỉ mất khoảng 1 giây, không cần khởi động lại.
- Tải ảnh lên, hoặc trên điện thoại chọn "Chụp ảnh". Chụp **cận mặt, thấy rõ lá mũi**; có tai càng tốt.
- Đọc kết quả:
  - **≥ 70%**: tên loài (chắc chắn).
  - **50–70%**: "Có thể là …", cần chuyên gia xác nhận.
  - **< 50%**: "Không xác định", có thể là loài khác ngoài các loài của model.
  - **Không thấy mặt**: chụp lại gần hơn.
- App hiện thêm khung mặt/tai detector tìm được, ảnh mặt và tai đưa vào model, xác suất từng loài và thời gian từng bước.

### Chạy không giao diện (đo tốc độ, chạy hàng loạt)
```bash
python bat_pipeline.py --list                        # xem các model
python bat_pipeline.py examples/*.jpg                # model mặc định (4 loài Large)
python bat_pipeline.py --model 3-small examples/*.jpg
python bat_pipeline.py --model 5-large anh1.jpg anh2.jpg
```
Mỗi ảnh in kết quả và thời gian detect / crop / classify. **Hãy chạy lệnh thứ hai trên Pi và gửi output** để đưa vào báo cáo.

## 6. Giới hạn cần biết
- **Loài gần nhưng chưa được học dễ lọt qua** thành loài giống nhất: *griffini* → *armiger*; *alongensis*, *galeritus*, *lylei* → *poutensis*.
- **Ảnh cũ hoặc chụp kém** (bộ Dakrong 2007, Phong Nha-Kẻ Bàng 2009) bị sai nhiều hơn ảnh mới.
- **Số cá thể còn ít**, nên kết quả hold-out dao động mạnh: sai 1 cá thể là tỉ lệ đổi vài điểm.

## 7. Model mới: 3 backbone (MobileNetV3 / VGG16-CBAM / CLIP), cập nhật 28/11/2026

Bổ sung 3 model mới vào app, train trên bộ dữ liệu mở rộng hơn (1095 ảnh, 142 cá thể,
5 loài cốt lõi + 7 loài hiếm gộp "other" — khác bộ 730 ảnh/75 cá thể dùng cho 6 model
cũ ở trên). Chi tiết đầy đủ 24 cấu hình thực nghiệm: báo cáo chính `BaoCao_PhanLoaiLoaiDoi.docx`.

| Backbone | Kiến trúc | File (ONNX) | Ngưỡng "chắc chắn" |
|---|---|---|---|
| MobileNetV3-Large | CNN, fine-tune toàn bộ | 12,8 MB | 40% |
| VGG16-CBAM | CNN + attention (tái lập Cao et al., 2024) | 92,4 MB | 40% |
| CLIP ViT-B/32 | Vision Transformer, linear-probe (backbone đóng băng) | 336 MB | 75% |

**Khác biệt quan trọng so với 6 model cũ:**
- **Crop "toàn bộ mặt" (1 ảnh), không phải 2 nhánh mặt+tai riêng.** App vẫn phát hiện
  và hiển thị khung tai nếu có (để tham khảo), nhưng ảnh đưa vào model là khung hình
  gộp (union) của mặt + tai, không tách riêng — đơn giản hơn, không bắt buộc phải
  chụp thấy tai.
- **Chỉ có bản 4 loài** (armiger, gentillis, poutensis, scutinares) — **chưa có
  cineraceus** cho 3 backbone này, vì không có checkpoint 5 lớp nào được lưu lại khi
  train (xem bên dưới).
- **Chia theo ảnh (image split)**, không phải theo cá thể — số liệu đánh giá gốc
  trong báo cáo có thể bị rò rỉ dữ liệu làm tăng ảo một phần (mục 5.3 của báo cáo);
  dùng được để demo/thực hành nhưng không coi là con số đánh giá cuối cùng.
- **Chưa có bản "mặt + tai riêng, có gate học được"** cho 3 backbone này: mã train
  tương ứng (`train_classifier_faceear.py`) chỉ lưu lại file dự đoán (CSV) để tính
  chỉ số, không lưu trọng số model (`.pt`) — nên không có gì để export sang ONNX cho
  đúng kiến trúc 2 nhánh + gate đã mô tả trong báo cáo (mục 4.3). Nếu muốn có bản
  này, cần sửa script để lưu checkpoint rồi train lại trên máy có GPU.

**Chọn backbone nào?** MobileNetV3-Large và VGG16-CBAM cho độ chính xác gần như
nhau và đều rất nhanh/nhẹ — ưu tiên hai backbone này, nhất là trên Raspberry Pi.
CLIP ViT-B/32 chậm hơn, nặng hơn nhiều (336 MB) và kém chính xác hơn hẳn trên bộ
dữ liệu này (xem báo cáo mục 5.2) — chỉ nên dùng trên PC để tham khảo/so sánh,
không khuyến nghị cho Raspberry Pi.
