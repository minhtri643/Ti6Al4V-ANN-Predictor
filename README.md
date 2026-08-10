# Dự án DOE ANN - Dự đoán độ nhám bề mặt hợp kim Ti6Al4V

Dự án này triển khai một Mạng Nơ-ron Nhân tạo (ANN) được xây dựng tùy chỉnh (custom-built) để dự đoán độ nhám bề mặt (Ra) trong quá trình phay mặt đầu hợp kim Ti6Al4V sử dụng dao phủ PVD trong điều kiện cắt gọt khô.

## Cấu trúc Dự án

- `app.py`: Ứng dụng giao diện Streamlit để dự đoán độ nhám Ra dựa trên thông số người dùng nhập.
- `data/`: Chứa dữ liệu thô (`table8_original.csv`) và dữ liệu đã qua tiền xử lý.
- `Libs_ANN/`: Thư viện mạng nơ-ron tự xây dựng từ đầu, chỉ sử dụng toán học ma trận của NumPy.
- `src/`: Các script Python cốt lõi.
  - `custom_ann_regressor.py`: Khởi tạo kiến trúc mạng ANN.
  - `data_loader.py`: Xử lý nạp dữ liệu và quản lý các bộ chuẩn hóa (scalers).
  - `evaluate_ann.py`: Tính toán các chỉ số đánh giá và vẽ biểu đồ hiệu suất mô hình.
  - `experiment_hidden_neurons.py`: Chạy khảo sát các kiến trúc nơ-ron ẩn (từ 3-1-1 đến 3-20-1) trên nhiều hạt giống ngẫu nhiên (seeds).
  - `model_io.py`: Tiện ích lưu và tải trọng số (weights) của mô hình.
  - `plotting.py`: Tiện ích vẽ biểu đồ bằng Matplotlib.
  - `train_ann.py`: Quy trình huấn luyện mô hình kết hợp dừng sớm (early stopping).
- `artifacts/`: Chứa mô hình đã lưu, các chỉ số đánh giá (metrics), và các biểu đồ (plots).

## Yêu cầu Hệ thống

Dự án sử dụng các thư viện tiêu chuẩn kèm theo `matplotlib`/`pandas`/`scikit-learn` để xử lý dữ liệu, đánh giá, và `streamlit` cho giao diện UI. Hoàn toàn KHÔNG sử dụng các Framework Deep Learning có sẵn (như TensorFlow, PyTorch, Keras).

## Cách sử dụng

### 1. Huấn luyện Mô hình Cơ sở (3-2-1)
Để huấn luyện mô hình cơ sở (3 đầu vào, 2 nơ-ron ẩn, 1 đầu ra):
```bash
python -m src.train_ann
```

### 2. Đánh giá Mô hình
Để tính toán các chỉ số (MSE, RMSE, MAE, R-squared, Pearson R) và tạo biểu đồ đánh giá:
```bash
python -m src.evaluate_ann
```
Các biểu đồ được lưu tại `artifacts/plots/` và các chỉ số tại `artifacts/metrics/`.

### 3. Khảo sát Số lượng Nơ-ron Ẩn
Để thử nghiệm với nhiều kích thước lớp ẩn khác nhau (từ 1 đến 20 nơ-ron, mỗi cấu trúc lặp lại 20 lần ngẫu nhiên):
```bash
python -m src.experiment_hidden_neurons
```
Kết quả được lưu vào `artifacts/metrics/hidden_neurons_experiment.csv`.

### 4. Chạy Ứng dụng Giao diện Streamlit
Để khởi động ứng dụng dự đoán trực quan:
```bash
streamlit run app.py
```

## Chi tiết Kiến trúc & Hạn chế

- **Hàm tối ưu (Optimizer):** Adam
- **Hàm kích hoạt (Activation):** Tanh (ở lớp ẩn) và Linear (ở lớp đầu ra).
- **Khởi tạo Trọng số:** Xavier Normalization.
- **Dừng sớm (Early Stopping):** Quá trình huấn luyện sẽ dừng lại nếu sai số trên tập Validation không cải thiện trong vòng 6 epochs. Bộ trọng số tốt nhất sẽ tự động được khôi phục.
- **Dạng lô (Batching):** Mô hình sử dụng phương pháp huấn luyện toàn tập (Full-Batch).

### Hạn chế:
- Thư viện `Libs_ANN` được thiết lập ưu tiên sử dụng `cupy-cuda12x` để tăng tốc độ trên GPU; nếu không có, nó sẽ tự động chuyển sang chạy trên CPU thông qua `numpy` (đồng thời xuất ra một cảnh báo). Điều này không ảnh hưởng đến độ chính xác của mô hình.
- Tập dữ liệu vô cùng nhỏ (19 mẫu huấn luyện, 4 validation, 4 kiểm thử). Mặc dù quá trình huấn luyện diễn ra suôn sẻ, các mô hình học trên tập dữ liệu quá nhỏ như vậy sẽ khó khái quát hóa chính xác nếu các thông số nằm ngoài khoảng được cho:
  - Tốc độ cắt (Cutting Speed): 50 - 105 m/min
  - Lượng chạy dao (Feed Rate): 0.1 - 0.2 mm/tooth
  - Chiều sâu cắt (Depth of Cut): 1.0 - 2.0 mm
