# ∫ Công cụ Phân tích Tích phân Chuyên nghiệp — Phiên bản Tiếng Việt

Một ứng dụng Python và Streamlit đầy đủ mang tính giáo dục để khám phá phép tính tích phân. Ứng dụng tính nguyên hàm, nguyên hàm lặp, tích phân xác định, diện tích có dấu, diện tích hình học, và các điểm đặc biệt trên đồ thị nguyên hàm, kèm theo lời giải từng bước và đồ thị minh hoạ.

## Tính năng chính

- Chấp nhận cách nhập toán học thân thiện như `3x^2`, `x*sin(x)`, `sin(x**2)*2*x`, và `exp(-x**2)`.
- Tính nguyên hàm lặp bậc một, bậc hai, và bậc ba.
- Nhận diện kỹ thuật phù hợp và hiển thị lời giải từng bước tương ứng: quy tắc luỹ thừa, quy tắc tổng/hiệu, bảng nguyên hàm cơ bản, **đổi biến (đặt u)**, **tích phân từng phần**, **phân thức đơn giản**, và **đổi biến lượng giác** — bốn kỹ thuật nâng cao, mỗi kỹ thuật được tự động phát hiện từ hình dạng của hàm số (ví dụ `1/(x**2-1)` → phân thức đơn giản, `1/sqrt(9-x**2)` → đổi biến lượng giác, `2*x*(x**2+1)**3` → đổi biến, `x*exp(x)` → tích phân từng phần).
- Tính diện tích có dấu và diện tích hình học trên một khoảng được chọn.
- Xử lý nhiều tích phân suy rộng hội tụ và giải thích các trường hợp phân kỳ.
- Tìm cực trị địa phương và điểm uốn của nguyên hàm `F(x)`.
- Vẽ đồ thị `f(x)` và các nguyên hàm của nó, kèm theo tuỳ chọn tải về dưới dạng PNG.
- Hỗ trợ các hàm nâng cao bao gồm `erf`, `erfc`, `erfi`, `gamma`, `zeta`, `Heaviside`, `DiracDelta`, và `sinc`.

## Danh sách tệp

| Tệp | Mục đích |
|---|---|
| `streamlit_app.py` | Ứng dụng web tiếng Việt và điểm vào cho Streamlit Cloud |
| `integral_app.py` | Ứng dụng terminal tiếng Việt |
| `integral_engine.py` | Phân tích biểu thức, tính tích phân ký hiệu, tính diện tích, và lời giải mang tính giáo dục |
| `integral_input_guide.py` | Bảng nhập liệu, ký hiệu, ví dụ, và hướng dẫn hàm đặc biệt |
| `integral_plotting.py` | Toàn bộ phần vẽ đồ thị Matplotlib dùng cho phiên bản terminal |
| `integral_point_analysis.py` | Tìm nghiệm số học và phân loại các điểm đặc biệt |
| `utils.py` | Định dạng toán học dễ đọc và tính toán số học an toàn |
| `requirements.txt` | Các gói Python cần thiết |
| `assets/integration_banner.png` | Banner tích phân |

## Chạy ứng dụng Streamlit trên máy cá nhân

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Streamlit thường sẽ mở ứng dụng tại `http://localhost:8501`.

## Chạy phiên bản terminal

```bash
python integral_app.py
```

## Triển khai với Streamlit Community Cloud

1. Tải toàn bộ tệp và thư mục `assets` lên một kho lưu trữ GitHub.
2. Đăng nhập vào Streamlit Community Cloud.
3. Tạo một ứng dụng mới từ kho lưu trữ đó.
4. Đặt đường dẫn tệp chính là `streamlit_app.py`.
5. Triển khai.

## Ví dụ nhập liệu

```text
x**3 - 3*x
3x^2 + 2x - 5
sin(x)
x*sin(x)
sin(x**2)*2*x
exp(-x**2)
1/x
(x**2)/(x + 1)
```

Dùng `*` cho phép nhân và `**` cho luỹ thừa để nhập liệu đáng tin cậy nhất.
