# Lan truyền ngược trong mạng nơ-ron tích chập (CNN) — cài đặt bằng NumPy

Mã nguồn đồ án môn **Toán cho Khoa học Máy tính (CS115)**, Trường ĐH Công nghệ Thông tin – ĐHQG TP.HCM.

Một CNN nhỏ (Conv → ReLU → MaxPool → Flatten → Dense → Softmax) được viết từ đầu bằng NumPy,
**không dùng autograd**: mỗi lớp tự cài lượt xuôi (`forward`) và lượt ngược (`backward`) theo
các công thức lan truyền ngược dẫn trong báo cáo:

| Gradient | Công thức |
|---|---|
| theo bias | tổng mọi phần tử của δ |
| theo kernel | X ⋆ δ (tương quan chéo giữa đầu vào và δ) |
| theo đầu vào | δ (đệm 0) ⋆ kernel xoay 180° (full convolution) |

## Cấu trúc

```
cnn_numpy.py              # các lớp Conv2D, ReLU, MaxPool2D, Flatten, Dense, softmax + cross-entropy, Net
chu_so/                   # Thực nghiệm 1: kiểm chứng gradient + nhận dạng chữ số viết tay 8×8
viem_phoi/                # Thực nghiệm 2 (ứng dụng): phân loại viêm phổi trên X-quang ngực 28×28
requirements.txt
```

## Cài đặt

```bash
pip install -r requirements.txt
```

Python 3.10 trở lên. PyTorch chỉ dùng để đối chiếu gradient trong `chu_so/`; không có PyTorch thì
bước đó tự bỏ qua.

## Kết quả tóm tắt

| Thực nghiệm | Dữ liệu | Kết quả |
|---|---|---|
| [chu_so](chu_so/) | `digits` của scikit-learn (1 797 ảnh 8×8, 10 lớp) | gradient checking ε < 10⁻⁵; lệch so với PyTorch ≈ 10⁻¹⁶; độ chính xác test **96,9%** |
| [viem_phoi](viem_phoi/) | PneumoniaMNIST (5 856 ảnh X-quang 28×28, 2 lớp) | độ chính xác test **86,7%**, độ nhạy 93,1%, độ đặc hiệu 76,1%, AUC 0,917 |

Kết quả lặp lại được nhờ cố định hạt giống ngẫu nhiên (`seed = 0`); số đo thời gian phụ thuộc máy.

> Mô hình viêm phổi chỉ nhằm minh họa thuật toán lan truyền ngược, **không có giá trị chẩn đoán lâm sàng**.
