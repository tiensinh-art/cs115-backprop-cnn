# Thực nghiệm 1: Kiểm chứng lan truyền ngược và nhận dạng chữ số viết tay

## Bài toán

Cho một ảnh chữ số viết tay, dự đoán đó là chữ số nào (0–9). Dữ liệu là tập `digits` có sẵn
trong scikit-learn (không cần tải): 1 797 ảnh xám 8×8, chia 80% huấn luyện (1 437 ảnh) và
20% kiểm tra (360 ảnh) có phân tầng theo nhãn.

Mạng: ảnh 1×8×8 → Conv 3×3 (8 bộ lọc) → ReLU → MaxPool 2×2 → Flatten (72) → Dense → Softmax (10 lớp).

## Chạy

```bash
cd chu_so
python thuc_nghiem.py          # chạy cả 5 bước
python thuc_nghiem.py 1 3      # chỉ chạy bước 1 và 3
```

| Bước | Nội dung |
|---|---|
| 0 | Tính lại các ví dụ tính tay trong báo cáo (mục 5.4, 5.8) |
| 1 | Gradient checking: so lan truyền ngược với đạo hàm số (sai phân trung tâm) |
| 2 | Đối chiếu gradient với PyTorch autograd |
| 3 | Huấn luyện 20 epoch bằng Gradient Descent mini-batch (η = 0,1, batch 32) |
| 4 | Đo tốc độ một lượt xuôi + ngược, NumPy so với PyTorch |

Kết quả được lưu trong `ketqua/` (`huan_luyen.csv`, `huan_luyen.png`).

## Kết quả

| Kiểm tra | Kết quả |
|---|---|
| Gradient checking (sai số tương đối lớn nhất) | kernel 1,2·10⁻⁶; bias 2,0·10⁻⁷; trọng số FC 3,3·10⁻⁶; bias FC 3,0·10⁻⁷ |
| ∂L/∂X với padding, nhiều kênh | 2,3·10⁻⁹ |
| Chênh lệch với PyTorch | ≈ 10⁻¹⁶ (sai số làm tròn float64) |
| Huấn luyện 20 epoch | loss 1,82 → 0,11; độ chính xác test **96,9%** |
| Tốc độ (batch 32) | NumPy ≈ 2,1 ms, PyTorch ≈ 0,5 ms |

![Quá trình huấn luyện](ketqua/huan_luyen.png)
