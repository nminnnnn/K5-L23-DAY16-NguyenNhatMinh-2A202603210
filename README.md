# Day 16 · Đề A · Tìm ảnh có người nhỏ bị bỏ sót

Trên 200 cảnh mô phỏng, ưu tiên ảnh có nhiều dự đoán nhỏ dưới ngưỡng phát hiện tìm được 13/20 ảnh có lỗi. Lấy mẫu ngẫu nhiên tìm được 11/20.

### Vấn đề và nghiên cứu

Khi chỉ đủ thời gian kiểm tra 20 ảnh, đếm các vùng nhỏ có hình dáng gần người có giúp tìm thêm ca bỏ sót? Bộ thí nghiệm dùng [tài liệu Pillow về mặt nạ và khung bao](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.getbbox) để trích khung từ pixel. Phép thử dựa trên giả thuyết rằng dự đoán yếu vẫn mang thông tin về người ở xa.

### Dữ liệu và quyền sử dụng

<a id="rights"></a>

[Chương trình](experiment.py) tự vẽ 220 cảnh 200 × 96 px, mỗi cảnh có 1–4 hình người hoặc biển báo, với kích thước và sắc độ thay đổi. Mỗi cảnh có seed riêng và một ảnh. 20 cảnh đầu dùng tạo mẫu hình người. 200 cảnh tiếp theo tạo kho ứng viên. Ảnh, nhãn hình học và mẫu detector đều do chương trình tạo tại chỗ cho phép dùng và chia sẻ trong bài lab. Không có dữ liệu cá nhân hay trọng số tải ngoài. [Manifest](data_manifest.csv) ghi nguồn và SHA-256 từng ảnh.

### Cài đặt và chạy lại

Đã chạy với Python 3.13.17 và Pillow 13.0.0. Từ thư mục chứa README, chạy hai lệnh sau. Lệnh thứ hai tạo lại dữ liệu và ghi lại các bảng minh chứng.

```powershell
python -m pip install Pillow==13.0.0
python experiment.py
```

Detector v1 tách tiền cảnh theo độ sáng <160, gom các cột có pixel tiền cảnh liền nhau rồi cắt khung bao. Mỗi vùng được chuẩn hóa về 10 × 20 pixel và so với mẫu trung bình từ người có nhãn ở dev. Điểm bằng (1 − sai số tuyệt đối trung bình/255) × min(1, chiều cao/32). Điểm ≥0,75 là một phát hiện. Hệ số chiều cao mô phỏng một detector yếu với người nhỏ. Điểm là độ tương tự theo quy tắc của thí nghiệm.

### Đối chứng và kết quả

Cùng kho và ngân sách K=20. Baseline lấy mẫu không hoàn lại, seed 16. Proposed đếm các khung cao dưới 32 px có điểm từ 0,30 đến dưới 0,75, xếp giảm dần theo số khung rồi tăng dần theo ID. Đoạn xếp hạng chỉ nhận dự đoán từ ảnh. Chương trình [lưu hai danh sách](evidence/locked.json) trước khi đọc lại nhãn để xác minh.

Một ảnh có lỗi nếu có ít nhất một người cao dưới 32 px trên ảnh gốc và mọi phát hiện đều có IoU với người đó dưới 0,50. Các đối tượng trong bộ mô phỏng nằm ở các vùng ngang riêng biệt.

| Cách chọn | Ảnh có lỗi / ảnh chọn | Tỷ lệ |
|---|---:|---:|
| Ngẫu nhiên | 11/20 | 55% |
| Ưu tiên dự đoán yếu | 13/20 | 65% |

Chênh lệch **+10 điểm phần trăm**, tương ứng thêm 2 ảnh ở cùng ngân sách. [Kết quả từng lượt chọn và đường dẫn minh chứng](evidence/selected.csv). Khung đỏ là người nhỏ bị bỏ sót, xanh lá là nhãn người còn lại, xanh dương là phát hiện của detector.

![Cảnh 021 có người cao 16 px bị bỏ sót](evidence/images/scene-021.png)

![Cảnh 071 có hai người nhỏ, tính một ảnh có lỗi](evidence/images/scene-071.png)

![Cảnh 188 chỉ có biển báo nhưng được ưu tiên](evidence/images/scene-188.png)

### Phân tích lỗi và bước tiếp theo

Cảnh 188 đứng thứ 7 trong danh sách proposed dù chỉ có biển báo. Dáng biển hẹp và phần trụ tạo ra nhiều vùng nhỏ có điểm trong khoảng ưu tiên. Trong thử nghiệm tiếp theo có thể học thêm mẫu biển báo từ dev để phân biệt hai dạng. Kết quả hiện phụ thuộc vào quy tắc phạt chiều cao, nền đơn giản và một lần lấy mẫu. Để đánh giá khả năng áp dụng ngoài mô phỏng, cần lặp trên ảnh thực có quyền dùng và detector độc lập với bộ sinh dữ liệu.

### Demo và đóng góp

Codex đã triển khai bộ sinh dữ liệu, detector, hai phương pháp chọn ảnh, bước xác minh và báo cáo. Bước đã chạy là tái tạo toàn bộ phép thử bằng lệnh trên. Khi demo, mở cảnh 188, chỉ ra biển báo và đối chiếu dòng proposed tương ứng trong CSV. Nhóm bổ sung tên, công việc từng thành viên thực sự thực hiện và mã nhóm chính thức trước khi gửi Lab Coach.
