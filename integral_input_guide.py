"""Bảng hướng dẫn nhập liệu và banner terminal cho công cụ phân tích tích phân."""

from __future__ import annotations

import re

WIDTH = 88


def hr(ch: str = "═") -> str:
    return ch * WIDTH


# ---------------------------------------------------------------------------
# Danh mục hàm đặc biệt  (hiển thị khi người dùng muốn xem hướng dẫn nâng cao)
# ---------------------------------------------------------------------------

SPECIAL_FUNCTIONS: list[dict[str, str]] = [
    {
        "name":    "erf(x)",
        "symbol":  "erf(x)",
        "meaning": "Hàm sai số — đo diện tích dưới một đường cong hình chuông từ 0 đến x.",
        "used_in": "Thống kê, xác suất, và các bảng phân phối chuẩn.",
        "example": "∫e⁻ˣ²dx  =  (√π/2)·erf(x) + C",
    },
    {
        "name":    "erfc(x)",
        "symbol":  "erfc(x)",
        "meaning": "Hàm sai số bù — định nghĩa là 1 − erf(x).",
        "used_in": "Xác suất phần đuôi và các phương trình truyền nhiệt.",
        "example": "erfc(x)  →  xuất hiện khi lấy tích phân e⁻ˣ² trên [x, ∞)",
    },
    {
        "name":    "gamma(x)",
        "symbol":  "Γ(x)",
        "meaning": "Hàm Gamma — mở rộng khái niệm giai thừa cho các giá trị không nguyên. Γ(n) = (n−1)!",
        "used_in": "Giải tích nâng cao, tổ hợp, và vật lý.",
        "example": "gamma(x)  ví dụ Γ(5) = 24",
    },
    {
        "name":    "zeta(x)",
        "symbol":  "ζ(x)",
        "meaning": "Hàm zeta Riemann — tổng của 1/nˢ trên các số nguyên dương.",
        "used_in": "Lý thuyết số và lý thuyết trường lượng tử.",
        "example": "zeta(2)  →  π²/6  ≈ 1.6449",
    },
    {
        "name":    "DiracDelta(x)",
        "symbol":  "δ(x)",
        "meaning": "Hàm Dirac delta — bằng 0 ở mọi nơi trừ tại x = 0, nơi nó mô phỏng một xung lý tưởng.",
        "used_in": "Điện tử học, cơ học lượng tử, và xử lý tín hiệu.",
        "example": "DiracDelta(x)  →  mô phỏng một xung tức thời",
    },
    {
        "name":    "Heaviside(x)",
        "symbol":  "H(x)",
        "meaning": "Hàm bậc thang Heaviside — bằng 0 khi x < 0 và bằng 1 khi x ≥ 0.",
        "used_in": "Hệ thống điều khiển và phân tích mạch điện.",
        "example": "Heaviside(x)  →  chuyển từ tắt sang bật tại x = 0",
    },
    {
        "name":    "sinc(x)",
        "symbol":  "sinc(x)",
        "meaning": "Hàm sinc — định nghĩa là sin(x)/x, với quy ước sinc(0) = 1.",
        "used_in": "Xử lý tín hiệu, phân tích Fourier, và truyền thông.",
        "example": "sinc(x)  →  hình dạng của một xung radio đơn",
    },
]


def special_function_guide() -> str:
    """Trả về hướng dẫn đã định dạng cho các hàm nâng cao / hàm đặc biệt."""
    lines: list[str] = [
        "",
        "HÀM ĐẶC BIỆT  (nâng cao — hầu hết học sinh sẽ không cần dùng đến)",
        "-" * 72,
        "Các hàm này được hỗ trợ nhưng có thể xa lạ với nhiều học sinh.",
        "Bạn vẫn có thể nhập các hàm này — chương trình sẽ tính toán chúng bằng ký hiệu",
        "và giải thích ý nghĩa của chúng trong khung đồ thị.",
        "",
    ]
    for fn in SPECIAL_FUNCTIONS:
        lines.append(f"  {fn['name']:<18}  {fn['symbol']}")
        lines.append(f"  {'':18}  Ý nghĩa      : {fn['meaning']}")
        lines.append(f"  {'':18}  Ứng dụng     : {fn['used_in']}")
        lines.append(f"  {'':18}  Ví dụ        : {fn['example']}")
        lines.append("")
    return "\n".join(lines)


def is_special_function(expr_str: str) -> str | None:
    """Trả về ghi chú tiếng Việt nếu phát hiện một hàm đặc biệt trong expr_str."""
    checks = {
        "erf":        "erf(x) là Hàm sai số (Error Function) — liên quan đến đường cong phân phối chuẩn.",
        "erfc":       "erfc(x) là Hàm sai số bù (Complementary Error Function): erfc(x) = 1 − erf(x).",
        "erfi":       "erfi(x) là Hàm sai số ảo (Imaginary Error Function): erfi(x) = −i·erf(ix).",
        "gamma":      "Γ(x) là Hàm Gamma — một dạng tổng quát hoá của giai thừa.",
        "zeta":       "ζ(x) là Hàm zeta Riemann — quan trọng trong lý thuyết số. Lưu ý: nó không có đạo hàm dạng đóng sơ cấp.",
        "DiracDelta": "δ(x) là hàm Dirac Delta — một xung cực mỏng vô hạn tại x = 0.",
        "Heaviside":  "H(x) là hàm bậc thang Heaviside — bằng 0 khi x < 0, bằng 1 khi x ≥ 0.",
        "sinc":       "sinc(x) = sin(x)/x — một hàm quan trọng trong xử lý tín hiệu.",
    }
    # Kiểm tra khoá dài nhất trước và khớp như một lệnh gọi hàm thực sự, ví dụ
    # "erfc(" — nếu không, một phép kiểm tra chuỗi con đơn thuần sẽ khiến "erf"
    # khớp nhầm bên trong "erfc(x)" hoặc "erfi(x)" và trả về lời giải thích sai.
    for key in sorted(checks, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\(", expr_str):
            return checks[key]
    return None


# ---------------------------------------------------------------------------
# Hướng dẫn ký hiệu / biểu tượng chuẩn
# ---------------------------------------------------------------------------

def input_guide_rows() -> list[dict[str, str]]:
    """Bảng hướng dẫn chuyên nghiệp để giảm lỗi nhập liệu."""
    return [
        {"Mathematical expression": "x²",           "Meaning": "x bình phương",             "Enter as": "x**2"},
        {"Mathematical expression": "x³",           "Meaning": "x lập phương",               "Enter as": "x**3"},
        {"Mathematical expression": "3x",           "Meaning": "3 nhân với x",               "Enter as": "3*x"},
        {"Mathematical expression": "3x²",          "Meaning": "3 nhân với x bình phương",   "Enter as": "3*x**2"},
        {"Mathematical expression": "x² + 3x − 2", "Meaning": "đa thức",                     "Enter as": "x**2 + 3*x - 2"},
        {"Mathematical expression": "sin(x)",       "Meaning": "hàm sin",                     "Enter as": "sin(x)"},
        {"Mathematical expression": "cos(x)",       "Meaning": "hàm cos",                     "Enter as": "cos(x)"},
        {"Mathematical expression": "x sin(x)",     "Meaning": "x nhân với sin(x)",           "Enter as": "x*sin(x)"},
        {"Mathematical expression": "x² sin(x)",    "Meaning": "x² nhân với sin(x)",          "Enter as": "x**2*sin(x)"},
        {"Mathematical expression": "eˣ",           "Meaning": "hàm mũ",                      "Enter as": "exp(x)"},
        {"Mathematical expression": "e²ˣ",          "Meaning": "e mũ 2x",                     "Enter as": "exp(2*x)"},
        {"Mathematical expression": "ln(x)",        "Meaning": "logarit tự nhiên",             "Enter as": "log(x)"},
        {"Mathematical expression": "log₂(x)",      "Meaning": "logarit cơ số 2",              "Enter as": "log(x, 2)"},
        {"Mathematical expression": "√x",           "Meaning": "căn bậc hai",                  "Enter as": "sqrt(x)"},
        {"Mathematical expression": "x² / (x + 1)","Meaning": "phân thức / thương",            "Enter as": "(x**2)/(x + 1)"},
        {"Mathematical expression": "sin(x²)",      "Meaning": "ví dụ dạng quy tắc chuỗi",     "Enter as": "sin(x**2)"},
        {"Mathematical expression": "|x|",          "Meaning": "giá trị tuyệt đối",            "Enter as": "Abs(x)"},
        {"Mathematical expression": "arcsin(x)",    "Meaning": "hàm sin ngược",                "Enter as": "asin(x)"},
        {"Mathematical expression": "arccos(x)",    "Meaning": "hàm cos ngược",                "Enter as": "acos(x)"},
        {"Mathematical expression": "arctan(x)",    "Meaning": "hàm tan ngược",                "Enter as": "atan(x)"},
        {"Mathematical expression": "sinh(x)",      "Meaning": "hàm sin hyperbol",             "Enter as": "sinh(x)"},
        {"Mathematical expression": "cosh(x)",      "Meaning": "hàm cos hyperbol",             "Enter as": "cosh(x)"},
    ]


def symbol_guide_rows() -> list[dict[str, str]]:
    """Bảng hướng dẫn giải thích các ký hiệu dùng trong cú pháp Python/SymPy."""
    return [
        {"Symbol": "x",  "Meaning": "biến x",                    "Example": "x**2 nghĩa là x²"},
        {"Symbol": "*",  "Meaning": "phép nhân",                 "Example": "3*x nghĩa là 3 × x"},
        {"Symbol": "**", "Meaning": "luỹ thừa / số mũ",           "Example": "x**3 nghĩa là x³"},
        {"Symbol": "()", "Meaning": "dấu ngoặc để nhóm",         "Example": "sin(x), (x+1)*(x-2)"},
        {"Symbol": "/",  "Meaning": "phép chia",                  "Example": "(x**2)/(x+1)"},
        {"Symbol": "-",  "Meaning": "dấu trừ / phép trừ",        "Example": "x**2 - 3*x + 1"},
    ]


def example_functions() -> list[dict[str, str]]:
    """Danh sách các ví dụ để thử, được phân theo mức độ khó."""
    return [
        # Cơ bản
        {"Level": "Cơ bản", "Enter as": "x**2",              "Read as": "x²"},
        {"Level": "Cơ bản", "Enter as": "x**3 - 3*x",       "Read as": "x³ − 3x"},
        {"Level": "Cơ bản", "Enter as": "2*x**2 + 5*x - 3", "Read as": "2x² + 5x − 3"},
        # Trung bình
        {"Level": "Trung bình", "Enter as": "sin(x)",          "Read as": "sin(x)"},
        {"Level": "Trung bình", "Enter as": "exp(x)",           "Read as": "eˣ"},
        {"Level": "Trung bình", "Enter as": "log(x)",           "Read as": "ln(x)"},
        {"Level": "Trung bình", "Enter as": "x*sin(x)",         "Read as": "x·sin(x)  [quy tắc tích]"},
        {"Level": "Trung bình", "Enter as": "(x**2)/(x+1)",     "Read as": "x²/(x+1)  [quy tắc thương]"},
        {"Level": "Trung bình", "Enter as": "sin(x**2)",        "Read as": "sin(x²)   [quy tắc chuỗi]"},
        # Nâng cao
        {"Level": "Nâng cao", "Enter as": "exp(-x**2)",          "Read as": "e⁻ˣ²  (dạng hình chuông)"},
        {"Level": "Nâng cao", "Enter as": "x**2 * exp(-x)",      "Read as": "x²eˣ"},
        {"Level": "Nâng cao", "Enter as": "asin(x)",             "Read as": "arcsin(x)"},
        {"Level": "Nâng cao", "Enter as": "sinh(x)",             "Read as": "sinh(x)"},
        {"Level": "Nâng cao", "Enter as": "1/(x**2-1)",          "Read as": "1/(x²−1)  [phân thức đơn giản]"},
        {"Level": "Nâng cao", "Enter as": "1/sqrt(9-x**2)",      "Read as": "1/√(9−x²)  [đổi biến lượng giác]"},
        # Đặc biệt
        {"Level": "Đặc biệt",  "Enter as": "erf(x)",              "Read as": "Hàm sai số"},
        {"Level": "Đặc biệt",  "Enter as": "Heaviside(x)",        "Read as": "Hàm bậc thang"},
    ]


def _table(headers: list[str], rows: list[dict[str, str]], keys: list[str], widths: list[int]) -> list[str]:
    lines = []
    lines.append("  " + "  ".join(f"{h:<{w}}" for h, w in zip(headers, widths)))
    lines.append("  " + "-" * (sum(widths) + 2 * (len(widths) - 1)))
    for row in rows:
        lines.append("  " + "  ".join(f"{row[k]:<{w}}" for k, w in zip(keys, widths)))
    return lines


def banner(show_special: bool = False) -> str:
    """Trả về banner khởi động / trợ giúp chuyên nghiệp.

    Tham số
    ----------
    show_special:
        Khi True, thêm phần tham khảo hàm đặc biệt vào cuối.
    """
    lines: list[str] = [
        hr(),
        f"{'CÔNG CỤ PHÂN TÍCH TÍCH PHÂN CHUYÊN NGHIỆP':^{WIDTH}}",
        f"{'Phiên bản Terminal Tương tác':^{WIDTH}}",
        hr(),
        "",
        "HƯỚNG DẪN NHẬP LIỆU",
        "",
    ]
    lines.extend(
        _table(
            ["Biểu thức toán học", "Ý nghĩa", "Nhập như sau"],
            input_guide_rows(),
            ["Mathematical expression", "Meaning", "Enter as"],
            [16, 38, 24],
        )
    )
    lines.extend(["", "HƯỚNG DẪN KÝ HIỆU", ""])
    lines.extend(
        _table(
            ["Ký hiệu", "Ý nghĩa", "Ví dụ"],
            symbol_guide_rows(),
            ["Symbol", "Meaning", "Example"],
            [10, 28, 36],
        )
    )
    lines.extend(["", "CÁC HÀM VÍ DỤ ĐỂ THỬ", ""])
    lines.extend(
        _table(
            ["Mức độ", "Nhập như sau", "Đọc là"],
            example_functions(),
            ["Level", "Enter as", "Read as"],
            [14, 28, 36],
        )
    )
    lines.extend(
        [
            "",
            "Lệnh:",
            "  help           - hiển thị lại hướng dẫn này",
            "  special        - hiển thị hướng dẫn hàm nâng cao / hàm đặc biệt",
            "  quit  / exit   - đóng chương trình",
            "",
            "Mẹo: x luôn là biến số. Dùng * cho phép nhân, ** cho luỹ thừa.",
            "Mẹo: Ứng dụng chấp nhận nhiều cách viết tự nhiên — hãy thử  3x^2  hoặc  sin x^2.",
        ]
    )
    if show_special:
        lines.append(special_function_guide())
    lines.append(hr())
    return "\n".join(lines)
