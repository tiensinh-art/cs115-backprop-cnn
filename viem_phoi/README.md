# Thực nghiệm 2 (ứng dụng): Phân loại viêm phổi trên ảnh X-quang ngực

## Bài toán

Cho một ảnh X-quang ngực của trẻ em, dự đoán **bình thường** hay **viêm phổi**.

Dữ liệu gốc là bộ [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
trên Kaggle (Kermany et al., *Cell*, 2018). Vì ảnh gốc quá lớn cho CNN viết bằng NumPy, ta dùng
**PneumoniaMNIST** — phiên bản chuẩn hóa 28×28 của chính bộ này trong bộ chuẩn
[MedMNIST v2](https://medmnist.com/) (Yang et al., *Scientific Data*, 2023), với cách chia có sẵn:

| Tập | Bình thường | Viêm phổi | Tổng |
|---|---:|---:|---:|
| Huấn luyện | 1 214 | 3 494 | 4 708 |
| Kiểm định | 135 | 389 | 524 |
| Kiểm tra | 234 | 390 | 624 |

![Ảnh mẫu](ketqua/viem_phoi_mau.png)

## Chạy

```bash
cd viem_phoi
python thuc_nghiem_viem_phoi.py
```

Lần chạy đầu, chương trình tự tải `pneumoniamnist.npz` (~4 MB, giấy phép CC BY 4.0) từ
[Zenodo](https://zenodo.org/records/10519652) vào `data/`. Huấn luyện mất khoảng 2–3 phút trên CPU.

Thiết lập: Conv 3×3 (8 bộ lọc) → ReLU → MaxPool → Flatten (1 352) → Dense → Softmax (2 lớp),
khoảng 2,8 nghìn tham số; Gradient Descent mini-batch, η = 0,05, batch 32, 20 epoch; chọn mô hình
theo AUC trên tập kiểm định, đánh giá tập kiểm tra một lần.

## Kết quả trên tập kiểm tra

| Mô hình | Độ chính xác | Độ nhạy | Độ đặc hiệu | AUC |
|---|---:|---:|---:|---:|
| CNN NumPy (~2,8 nghìn tham số) | **86,7%** | 93,1% | 76,1% | 0,917 |
| ResNet-18 28×28 (MedMNIST v2, ~11 triệu tham số) | 85,4% | – | – | 0,944 |

Ma trận nhầm lẫn: TP = 363, FN = 27, FP = 56, TN = 178.
Gradient checking trên ảnh X-quang thật: sai số tương đối 1,1·10⁻⁸.

![Quá trình huấn luyện](ketqua/viem_phoi.png)

Độ đặc hiệu thấp hơn độ nhạy vì dữ liệu mất cân bằng (74% ảnh huấn luyện là viêm phổi).

> Mô hình chỉ nhằm minh họa thuật toán lan truyền ngược, **không có giá trị chẩn đoán lâm sàng**.
