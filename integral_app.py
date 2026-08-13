# Tác giả: David Ngo (phiên bản đạo hàm) — chuyển đổi sang tích phân bởi Claude
# Mục đích: Tính nguyên hàm (tích phân bất định) và tích phân xác định
# của các hàm số toán học bằng Python. Đây là phiên bản tích phân tương ứng
# với bộ công cụ đạo hàm gốc và sử dụng cùng phong cách trình bày giáo dục.

"""Ứng dụng dòng lệnh chính cho Công cụ Phân tích Tích phân Chuyên nghiệp."""

from __future__ import annotations

import sys
import time
from typing import Optional

from sympy import symbols

from integral_engine import (
    compute_integrals,
    area_working_lines,
    constant_suffix,
    definite_integral,
    first_integral_working,
    geometric_area,
    integral_label,
    integral_title,
    parse_function,
    readable_integral,
    special_function_note,
)
from integral_input_guide import banner, hr, is_special_function
from integral_plotting import plot_results
from integral_point_analysis import (
    InflectionPoint,
    SpecialPoint,
    find_special_points_of_antiderivative,
)
from utils import (
    C_BOLD, C_CYAN, C_GREEN, C_MAGENTA, C_RESET, C_YELLOW,
    ask_float, ask_int, ask_yes_no, human_math,
)


# ---------------------------------------------------------------------------
# Điểm vào dùng cho lập trình (programmatic entry point)
# ---------------------------------------------------------------------------

def analyse(
    function_text: str,
    order: int = 1,
    x_range: tuple[float, float] = (-6.0, 6.0),
    area_bounds: Optional[tuple[float, float]] = None,
    plot: bool = True,
    save_path: Optional[str] = None,
) -> dict[str, object]:
    """Điểm vào dùng cho lập trình — hữu ích khi import từ một script khác."""
    x = symbols("x")
    expr = parse_function(function_text, x)
    if expr is None:
        raise ValueError(f"Không thể phân tích hàm số: {function_text!r}")
    start = time.perf_counter()
    integrals = compute_integrals(expr, x, order)
    critical_points, inflection_points = find_special_points_of_antiderivative(
        expr, integrals[1], x, *x_range
    )
    area_value = definite_integral(expr, x, *area_bounds) if area_bounds else None
    geometric_area_value = geometric_area(expr, x, *area_bounds) if area_bounds else None
    elapsed = time.perf_counter() - start
    print_results(
        expr, integrals, critical_points, inflection_points,
        area_bounds, area_value, geometric_area_value, elapsed,
    )
    if plot:
        plot_results(
            expr, integrals, critical_points, inflection_points,
            x, order, x_range, area_bounds, save_path,
        )
    return {
        "expr": expr,
        "integrals": integrals,
        "critical_points": critical_points,
        "inflection_points": inflection_points,
        "area_bounds": area_bounds,
        "area_value": area_value,
        "signed_area": area_value,
        "geometric_area": geometric_area_value,
        "elapsed_time": elapsed,
    }


# ---------------------------------------------------------------------------
# Xuất kết quả ra terminal
# ---------------------------------------------------------------------------

def print_results(
    expr,
    integrals,
    critical_points: list[SpecialPoint],
    inflection_points: list[InflectionPoint],
    area_bounds: Optional[tuple[float, float]],
    area_value: Optional[float],
    geometric_area_value: Optional[float],
    elapsed: float,
) -> None:
    """In ra terminal một bản tóm tắt đã được định dạng."""
    print("\n" + hr())

    # --- Hàm số ---
    print(f"\n{C_CYAN}{C_BOLD}HÀM SỐ{C_RESET}")
    print("-" * 88)
    print(f"  f(x) = {C_BOLD}{human_math(expr)}{C_RESET}")

    note = special_function_note(str(expr))
    if note:
        print(f"\n  {C_MAGENTA}ℹ  {note}{C_RESET}")

    # --- Lời giải nguyên hàm từng bước (cho biết kỹ thuật nào được áp dụng:
    #     quy tắc luỹ thừa, quy tắc tổng, bảng nguyên hàm cơ bản, đổi biến,
    #     tích phân từng phần, phân thức đơn giản, hoặc đổi biến lượng giác) ---
    print(f"\n{C_CYAN}{C_BOLD}LỜI GIẢI TỪNG BƯỚC{C_RESET}")
    print("-" * 88)
    for line in first_integral_working(expr, integrals[1], symbols("x")):
        print(f"  {line}")

    # --- Nguyên hàm ---
    for order, integral_expr in integrals.items():
        print(f"\n{C_CYAN}{C_BOLD}{integral_title(order)}{C_RESET}")
        print("-" * 88)
        display_integral = readable_integral(integral_expr, order)
        print(f"  {integral_label(order)} = {C_BOLD}{human_math(display_integral)}  {constant_suffix(order)}{C_RESET}")

    # --- Tích phân xác định: diện tích có dấu và diện tích hình học ---
    if area_bounds:
        a, b = area_bounds
        print(f"\n{C_CYAN}{C_BOLD}KẾT QUẢ TÍCH PHÂN XÁC ĐỊNH VÀ DIỆN TÍCH{C_RESET}")
        print("-" * 88)

        if area_value is None:
            print(f"  {C_YELLOW}Không thể tính tích phân xác định trên [{a}, {b}].{C_RESET}")
        else:
            print(f"  {'DIỆN TÍCH CÓ DẤU':<28} ∫[{a}, {b}] f(x) dx   =  "
                  f"{C_BOLD}{area_value:.6f}{C_RESET}")

        if geometric_area_value is None:
            print(f"  {C_YELLOW}Không thể tính diện tích hình học trên [{a}, {b}].{C_RESET}")
        else:
            print(f"  {'DIỆN TÍCH HÌNH HỌC':<28} ∫[{a}, {b}] |f(x)| dx =  "
                  f"{C_BOLD}{geometric_area_value:.6f}{C_RESET}")

        print(f"\n  {C_YELLOW}{C_BOLD}LỜI GIẢI CHI TIẾT:{C_RESET}")
        for line in area_working_lines(expr, symbols("x"), a, b):
            print(f"  {line}")


    # --- Điểm đặc biệt của F(x) ---
    print(f"\n{C_CYAN}{C_BOLD}ĐIỂM ĐẶC BIỆT CỦA F(x){C_RESET}")
    print("-" * 88)
    total = len(critical_points) + len(inflection_points)
    print(f"  Tổng số điểm đặc biệt khác nhau tìm được: {C_BOLD}{total}{C_RESET}")
    print(f"  (F có cực trị nơi f(x) đổi dấu; F có điểm uốn nơi f′(x) đổi dấu)")

    if critical_points:
        for x_value, y_value, kind in critical_points:
            print(f"  {kind:<24} x = {x_value: .6f},   F(x) = {y_value: .6f}")
    else:
        print(f"  {C_YELLOW}Không tìm thấy cực trị nào của F(x) trong khoảng x này.{C_RESET}")

    if inflection_points:
        for x_value, y_value in inflection_points:
            print(f"  {'Điểm uốn':<24} x = {x_value: .6f},   F(x) = {y_value: .6f}")
    else:
        print(f"  {C_YELLOW}Không tìm thấy điểm uốn nào của F(x) trong khoảng x này.{C_RESET}")

    # --- Thời gian xử lý ---
    print(f"\n{C_CYAN}{C_BOLD}THỜI GIAN XỬ LÝ{C_RESET}")
    print("-" * 88)
    print(f"  {elapsed:.4f} giây")
    print(hr() + "\n")


# ---------------------------------------------------------------------------
# Các câu hỏi tương tác
# ---------------------------------------------------------------------------

def prompt_function(show_special: bool = False):
    """Hỏi người dùng nhập f(x), hỗ trợ trợ giúp / hàm đặc biệt / thoát."""
    x = symbols("x")
    while True:
        try:
            raw = input(f"{C_GREEN}Nhập f(x): {C_RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nĐã huỷ.")
            sys.exit(0)

        lower = raw.lower()

        if lower in {"quit", "exit", "thoat", "thoát"}:
            print(f"\n{C_CYAN}Tạm biệt!{C_RESET}\n")
            sys.exit(0)

        if lower in {"help", "trogiup"}:
            print(banner(show_special=show_special))
            continue

        if lower in {"special", "dacbiet"}:
            from integral_input_guide import special_function_guide
            print(special_function_guide())
            continue

        if not raw:
            print(f"{C_YELLOW}Vui lòng nhập một biểu thức. Gõ 'help' để xem ví dụ.{C_RESET}")
            continue

        expr = parse_function(raw, x)
        if expr is not None:
            note = is_special_function(raw)
            if note:
                print(f"\n  {C_MAGENTA}ℹ  {note}{C_RESET}\n")
            return expr, raw

        print(f"{C_YELLOW}Không thể phân tích biểu thức này.{C_RESET}")
        print(f"{C_YELLOW}Ví dụ: x**3 - 2*x + 1,  sin(x**2),  x*sin(x),  exp(-x**2){C_RESET}")
        print(f"{C_YELLOW}Gõ 'help' để xem hướng dẫn nhập liệu đầy đủ.{C_RESET}")


def _prompt_x_range() -> tuple[float, float]:
    """Hỏi giá trị x_min / x_max, có kiểm tra hợp lệ."""
    while True:
        x_min = ask_float("Giới hạn trái của đồ thị x_min", default=-6.0)
        x_max = ask_float("Giới hạn phải của đồ thị x_max", default=6.0)
        if x_min < x_max:
            return x_min, x_max
        print(f"{C_YELLOW}x_min phải nhỏ hơn x_max. Vui lòng thử lại.{C_RESET}")


def _prompt_area_bounds(x_min: float, x_max: float) -> Optional[tuple[float, float]]:
    """Hỏi xem người dùng có muốn tính tích phân xác định (diện tích) không, và trên khoảng nào."""
    if not ask_yes_no("Tính tích phân xác định (diện tích) trên một khoảng?", default=False):
        return None
    while True:
        a = ask_float("Cận dưới a", default=x_min)
        b = ask_float("Cận trên b", default=x_max)
        if a < b:
            return a, b
        print(f"{C_YELLOW}Cận dưới a phải nhỏ hơn cận trên b. Vui lòng thử lại.{C_RESET}")


# ---------------------------------------------------------------------------
# Vòng lặp phiên làm việc chính
# ---------------------------------------------------------------------------

def run_session() -> None:
    """Chạy phiên làm việc tương tác trên terminal."""
    x = symbols("x")

    print(banner(show_special=False))
    print(f"{C_CYAN}Mẹo: gõ 'special' bất cứ lúc nào để xem hướng dẫn hàm nâng cao.{C_RESET}\n")

    show_special = False

    while True:
        expr, raw = prompt_function(show_special=show_special)

        if is_special_function(raw):
            show_special = True

        order = ask_int(
            "Tính bao nhiêu lần nguyên hàm lặp? (1 = ∫f dx, 2 = ∫∫f dx dx, 3 = ∫∫∫f dx dx dx)",
            default=1, minimum=1, maximum=3,
        )
        x_min, x_max = _prompt_x_range()
        area_bounds = _prompt_area_bounds(x_min, x_max)

        print(f"\n{C_CYAN}Đang tính toán …{C_RESET}\n")
        start = time.perf_counter()
        integrals = compute_integrals(expr, x, order)
        critical_points, inflection_points = find_special_points_of_antiderivative(
            expr, integrals[1], x, x_min, x_max
        )
        area_value = definite_integral(expr, x, *area_bounds) if area_bounds else None
        geometric_area_value = geometric_area(expr, x, *area_bounds) if area_bounds else None
        elapsed = time.perf_counter() - start

        print_results(
            expr, integrals, critical_points, inflection_points,
            area_bounds, area_value, geometric_area_value, elapsed,
        )

        save_path: Optional[str] = None
        if ask_yes_no("Lưu đồ thị vào một tệp?", default=False):
            save_path = (
                input(f"{C_GREEN}Đường dẫn tệp (ví dụ: result.png hoặc result.pdf): {C_RESET}").strip()
                or None
            )

        plot_results(
            expr, integrals, critical_points, inflection_points,
            x, order, (x_min, x_max), area_bounds, save_path,
        )

        if not ask_yes_no("Phân tích một hàm số khác?", default=True):
            print(f"\n{C_CYAN}Phiên làm việc đã kết thúc.  Tạm biệt!{C_RESET}\n")
            break


if __name__ == "__main__":
    run_session()
