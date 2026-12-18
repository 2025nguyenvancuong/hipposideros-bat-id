---
title: Nhan Dien Doi La Mui Hipposideros
emoji: 🦇
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
license: mit
---

# Nhận diện dơi lá mũi (Hipposideros)

Ứng dụng demo phân loại loài dơi lá mũi (*Hipposideros*) từ ảnh mặt, dùng 3 kiến trúc
backbone (MobileNetV3-Large, VGG16-CBAM, CLIP ViT-B/32), suy luận bằng ONNX Runtime.

Tải ảnh mặt dơi (cận cảnh, thấy rõ lá mũi) lên, hoặc dùng ảnh mẫu có sẵn, rồi bấm
**Nhận diện**. Có thể đổi model ở ô dropdown để so sánh các cấu hình (số loài, kiểu ảnh,
backbone).

Đồ án môn Thị giác máy tính — Cao học UIT.
