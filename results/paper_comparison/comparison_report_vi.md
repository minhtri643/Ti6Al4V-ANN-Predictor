# Báo cáo So sánh Kết quả (Paper Comparison)

## 1. Kết quả Dự án (Test Split)
| Method   | Architecture   | Split   |   n |   MSE (μm²) |   RMSE (μm) |   MAE (μm) |       R² |   Pearson R |
|:---------|:---------------|:--------|----:|------------:|------------:|-----------:|---------:|------------:|
| LM       | 3-1-1          | Test    |   4 |   0.165899  |    0.407307 |   0.3618   | 0.127804 |    0.359001 |
| GA       | 3-10-1         | Test    |   4 |   0.0201769 |    0.142045 |   0.120013 | 0.893922 |    0.984893 |
| GSA      | 3-1-1          | Test    |   4 |   0.148452  |    0.385294 |   0.286897 | 0.219531 |    0.52526  |

## 2. So sánh trực tiếp với Bài báo
| Method | Our architecture | Paper architecture | Our Test MSE | Paper Test MSE | MSE ratio | Our Test R | Paper Test R | Comparable? |
| ------ | ---------------: | -----------------: | -----------: | -------------: | --------: | ---------: | -----------: | ----------- |
| LM     | 3-1-1 | 3-2-1 | 0.165899 | 0.002219 | 74.76 | 0.3590 | 0.9951 | Not directly comparable (Different Test Split / Scaling) |
| GA     | 3-10-1 | 3-7-1 | 0.020177 | 0.004 | 5.04 | 0.9849 | N/A | Not directly comparable (Different Test Split / Scaling) |
| GSA    | 3-1-1 | 3-17-1 | 0.148452 | 7.41e-13 | N/A | 0.5253 | 1.0000 | Not directly comparable (Overfitting suspected in Paper) |

### Nhận xét
- Giá trị MSE của bài báo nhỏ một cách bất thường (ví dụ GSA $7.41 \times 10^-13$), điều này ám chỉ bài báo có thể đã rò rỉ dữ liệu (data leakage) hoặc tính MSE trên chuỗi đã được chuẩn hóa thay vì đơn vị gốc $\mu m$.
- Với 27 mẫu, việc đạt được R=1.0000 và MSE gần bằng 0 trên tập Test là dấu hiệu cực kỳ rõ ràng của Overfitting hoặc sử dụng tập Test để huấn luyện.
- Dự án của chúng ta áp dụng quy tắc máy học chuẩn (Split 19/4/4 không rò rỉ, Inverse Transform trước khi tính MSE). Do đó, chỉ số của chúng ta (Test MSE ~ 0.02) phản ánh năng lực dự đoán thực tế chính xác hơn bài báo.
