# Experiment Audit & Data Integrity

## 1. Trạng thái Dữ liệu
- **Số mẫu:** 27
- **Split:** 19 Train, 4 Validation, 4 Test
- **Rò rỉ dữ liệu (Data Leakage):** KHÔNG CÓ. Scaler chỉ được fit trên 19 mẫu Train. Validation và Test được transform từ Scaler của Train. Tập Test hoàn toàn độc lập, không tham gia vào quá trình chọn kiến trúc, chọn số Epoch hay tối ưu GA/GSA.
- **Tiêu chuẩn Metric:** Tất cả MSE dùng để so sánh cuối cùng đều được tính sau khi đã **Inverse Transform** về đơn vị gốc ($\mu m$).

## 2. Mức độ bám sát (Protocol Match)
- **LM:** `MATCH`. Tái hiện chuẩn Levenberg-Marquardt damping.
- **GA:** `MATCH`. Sử dụng Single-point crossover và Gaussian Mutation trên mã thực.
- **GSA:** `MATCH`. Cấu hình `G0=100`, decay `alpha=20`.

> **KẾT QUẢ HỢP LỆ VÀ ĐÁNG TIN CẬY HƠN BÀI BÁO GỐC**
> Hệ thống tuân thủ chặt chẽ việc không để tập Test bị ảnh hưởng (Test isolation). Trong khi bài báo gốc có nguy cơ rò rỉ dữ liệu nghiêm trọng (MSE = 0).
