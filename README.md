# Day 16 · Đề A · Tìm ảnh có người nhỏ bị Faster R-CNN bỏ sót

Với ngân sách kiểm tra 20 ảnh trong kho 200 ảnh COCO val2017, phương pháp đề xuất tìm được **5 ảnh có lỗi**, chọn ngẫu nhiên tìm được **0 ảnh**. [Kết quả từng ảnh](evidence/selected.csv) · [Cấu hình](submission.json)

### Vấn đề và nghiên cứu

Giả thuyết là các dự đoán người nhỏ có điểm thấp giúp tìm thêm ảnh có người nhỏ bị bỏ sót. Faster R-CNN ResNet-50 FPN v2 trả về khung bao, lớp và điểm từng đối tượng, phù hợp để thử giả thuyết này. Dùng trọng số COCO_V1, không huấn luyện thêm. [Tài liệu kỹ thuật Torchvision](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)

### Dữ liệu và quyền sử dụng

COCO val2017 có ảnh thật và khung bao người để đối chiếu. Lấy ngẫu nhiên 220 ID từ danh sách ID đã sắp xếp bằng seed 1617, trước khi lọc theo bất kỳ nhãn nào. 20 ảnh đầu dành cho dev, 200 ảnh sau là pool. Tách theo ID ảnh. COCO không cung cấp mã cảnh cho phép chia này nên manifest ghi unknown. Chưa kiểm tra các cảnh gần trùng. Các ngưỡng được ấn định cho lần chạy này. Báo cáo chưa có so sánh các ngưỡng trên dev.

[Manifest](data_manifest.csv) ghi nguồn, quyền dùng cho lab phi thương mại và SHA-256 từng ảnh. Ảnh gốc và trọng số tải vào bộ nhớ đệm cục bộ. Ba ảnh minh họa bên dưới đã đối chiếu giấy phép trên trang tác giả. Nhãn do COCO cung cấp theo CC BY 4.0. Mã thư viện Torchvision dùng BSD-3-Clause, trọng số lấy từ bản phát hành chính thức. [Điều khoản COCO](https://cocodataset.org/#termsofuse) · [Torchvision](https://github.com/pytorch/vision)

### Cài đặt và chạy lại

Đã chạy bằng Python 3.14.10, torch 2.14.1+cu126, torchvision 0.29.1+cu126, Pillow 13.0.0 trên RTX 3050 Laptop 4 GB. Cài bản PyTorch phù hợp CPU/CUDA. Từ thư mục chứa README chạy:

```powershell
python -m pip install torch==2.14.1 torchvision==0.29.1 Pillow==13.0.0
python coco_lab.py
```

Lần đầu cần mạng để tải chỉ mục COCO, ảnh và trọng số. Chương trình lưu [dự đoán](evidence/predictions.json) và [danh sách đã khóa](evidence/locked.json) rồi mới dùng nhãn pool để xác minh. Hàm xếp hạng chỉ nhận kết quả suy luận. Tệp COCO trong evidence/ dùng ID số của ảnh.

### Đối chứng và kết quả

Người nhỏ có khung nhãn cao dưới 32 px trên ảnh gốc. Bỏ qua nhãn iscrowd=1. Ghép lần lượt dự đoán person có điểm ≥0,30 theo điểm giảm dần với nhãn người chưa ghép có IoU lớn nhất, chấp nhận IoU ≥0,50. Một ảnh có lỗi khi còn ít nhất một người nhỏ chưa ghép.

| Cách chọn từ cùng pool | Ảnh có lỗi / đã chọn | Tỷ lệ |
|---|---:|---:|
| Ngẫu nhiên không hoàn lại, seed 16 | 0/20 | 0% |
| Đếm khung person cao <32 px có điểm từ 0,05 đến dưới 0,30, xếp số lượng giảm dần rồi ID tăng dần | 5/20 | 25% |

Chênh lệch **+25 điểm phần trăm**. Khung đỏ đánh dấu người nhỏ bị bỏ sót. Xanh dương là dự đoán person đạt ngưỡng vận hành.

![COCO 364884](evidence/photo-364884.jpg)

**364884 · Hạng 1.** Có 43 khung yếu và 6 người nhỏ bị bỏ sót. Khi tính tỷ lệ, đây là 1 ảnh có lỗi. [Catching air — bryangeek](https://www.flickr.com/photos/bryangeek/102170614/) · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Bản thêm khung dùng cùng giấy phép.

![COCO 549390](evidence/photo-549390.jpg)

**549390 · Hạng 3.** Ba người nhỏ bị bỏ sót cao khoảng 26,1 px, 19,1 px và 8,8 px. [Brompton World Championships 2009 — johnspooner](https://www.flickr.com/photos/johnspooner/3980730371/) · [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/). Đã thêm khung.

![COCO 190923](evidence/photo-190923.jpg)

**190923 · Hạng 5.** Ảnh có 12 khung yếu nhưng tất cả người nhỏ có nhãn hợp lệ đều được phát hiện. [IMG_0118 — tara_siuk](https://www.flickr.com/photos/tara_siuk/3706332805/) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Đã thêm khung.

**Kiểm tra bổ sung sau khi khóa danh sách.** Áp dụng cùng quy tắc ghép khung cho toàn bộ 200 ảnh cho thấy 10 ảnh có lỗi mục tiêu. Trong 20 ảnh ưu tiên, phương pháp tìm được 5 trong tổng số 10 ảnh lỗi. Khi lấy ngẫu nhiên 20 ảnh không hoàn lại, số ảnh lỗi kỳ vọng là 20 × 10/200 = 1. Xác suất chọn trúng 0 ảnh lỗi là C(190,20)/C(200,20), khoảng 34%.

### Phân tích lỗi và bước tiếp theo

Ca 190923 cho thấy một ảnh có thể có nhiều khung yếu và đồng thời có đủ khung mạnh để phát hiện hết người nhỏ. Ngược lại, người không tạo ra dự đoán nào cũng có thể bị cách xếp hạng này bỏ qua. Chỉ có một pool, một seed đối chứng và K=20. Lần sau có thể khóa trước nhiều seed hoặc thử bất đồng giữa hai detector trên dev.

### Demo và đóng góp

**Nhóm 03210** phân công mỗi thành viên một phần kiểm tra, một ảnh minh họa và khoảng một phút trình bày.

| Thành viên | Phần phụ trách | Minh chứng và phần demo |
|---|---|---|
| Nguyễn Nhật Minh · 2A202603210 | Dữ liệu và thiết kế thí nghiệm. Đối chiếu cách chia 20 ảnh dev, 200 ảnh pool và nguồn của ảnh minh họa trong manifest. | Mở ảnh **549390**, chỉ ba người nhỏ bị bỏ sót và giải thích vì sao chỉ tính một ảnh có lỗi. |
| Nguyễn Hữu Thịnh · 2A202603308 | Mô hình và chọn ảnh. Đối chiếu ngưỡng điểm, cách đếm khung nhỏ và thứ hạng trong danh sách đã khóa. | Mở ảnh **364884**, giải thích vì sao 43 khung yếu đưa ảnh lên hạng 1 và vì sao phải chờ nhãn để xác minh. |
| Đinh Hữu Thái An · 2A202603283 | Xác minh và kết quả. Đối chiếu cột verified, đếm số ảnh có lỗi của từng cách và kiểm tra mức chênh lệch. | Mở [bản xác minh ảnh 190923](evidence/190923.json), giải thích vì sao hạng 5 có missed rỗng, rồi trình bày kết quả 5/20 so với 0/20. |

Codex hỗ trợ viết mã, chạy suy luận, đối chiếu tự động và tổng hợp báo cáo. Bảng trên ghi trách nhiệm được giao cho buổi kiểm tra và demo của nhóm.
