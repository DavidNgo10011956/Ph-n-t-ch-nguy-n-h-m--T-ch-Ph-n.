"""Phân tích biểu thức, tính tích phân, và trình bày lời giải từng bước.

Mô-đun này tính tích phân bất định và tích phân xác định, đồng thời cung cấp
các lời giải thích mang tính giáo dục.
"""

from __future__ import annotations

import re
from typing import Optional

from sympy import (
    E,
    Expr,
    Integer,
    Integral,
    Mul,
    Pow,
    Rational,
    Symbol,
    Wild,
    apart,
    cos,
    degree,
    diff,
    exp,
    expand,
    factor,
    integrate,
    log,
    nan,
    oo,
    pi,
    simplify,
    sin,
    sqrt,
    sympify,
    tan,
    zoo,
    sinh,
    cosh,
    tanh,
    asin,
    acos,
    atan,
    Abs,
    singularities,
    limit,
    together,
    fraction,
)

from utils import C_RED, C_RESET, C_YELLOW, human_math, to_superscript

SYMPY_LOCALS: dict[str, object] = {
    "sin": sin,   "cos": cos,   "tan": tan,
    "sinh": sinh, "cosh": cosh, "tanh": tanh,
    "asin": asin, "acos": acos, "atan": atan,
    "exp": exp,   "log": log,   "sqrt": sqrt,
    "Abs": Abs,
    "pi": pi,     "E": E,
}


def _load_specials() -> dict[str, object]:
    specials: dict[str, object] = {}
    try:
        from sympy import erf, erfc, erfi, gamma, zeta, LambertW
        from sympy.functions.special.gamma_functions import digamma
        specials.update({
            "erf": erf, "erfc": erfc, "erfi": erfi,
            "gamma": gamma, "zeta": zeta, "LambertW": LambertW,
            "digamma": digamma,
        })
    except ImportError:
        pass
    try:
        from sympy.functions.special.delta_functions import Heaviside, DiracDelta
        specials.update({"Heaviside": Heaviside, "DiracDelta": DiracDelta})
    except ImportError:
        pass
    try:
        from sympy import sinc
        specials["sinc"] = sinc
    except ImportError:
        pass
    return specials


SYMPY_LOCALS.update(_load_specials())


# ---------------------------------------------------------------------------
# Ghi chú tiếng Việt khi kết quả xuất hiện một hàm đặc biệt
# ---------------------------------------------------------------------------

SPECIAL_FUNCTION_NOTES: dict[str, str] = {
    "erf":        "Lưu ý: erf là Hàm sai số (Error Function). ∫e⁻ˣ²dx không có nguyên hàm sơ cấp; nó được biểu diễn dưới dạng (√π/2)·erf(x) + C.",
    "erfc":       "Lưu ý: erfc là Hàm sai số bù (Complementary Error Function), erfc(x) = 1 − erf(x), thường xuất hiện trong các tích phân đuôi của phân phối Gauss.",
    "erfi":       "Lưu ý: erfi là Hàm sai số ảo (Imaginary Error Function) và xuất hiện khi lấy tích phân của eˣ².",
    "gamma":      "Lưu ý: Γ là Hàm Gamma: ∫₀^∞ tˣ⁻¹e⁻ᵗdt = Γ(x), một tích phân suy rộng kinh điển.",
    "zeta":       "Lưu ý: ζ là Hàm zeta Riemann và nhìn chung không có nguyên hàm sơ cấp.",
    "DiracDelta": "Lưu ý: δ(x) là hàm Dirac delta. Nguyên hàm của nó là hàm bậc thang Heaviside H(x).",
    "Heaviside":  "Lưu ý: H(x) là hàm bậc thang Heaviside. ∫H(x)dx = x·H(x), bằng 0 khi x<0 và bằng x khi x≥0.",
    "sinc":       "Lưu ý: sinc(x) = sin(x)/x; nguyên hàm của nó liên quan đến Si(x), tích phân sin không sơ cấp.",
    "LambertW":   "Lưu ý: W(x) là hàm Lambert W.",
}

_SPECIAL_NOTE_KEYS_BY_LENGTH: list[str] = sorted(SPECIAL_FUNCTION_NOTES, key=len, reverse=True)


def special_function_note(expr_str: str) -> str | None:
    """Trả về ghi chú tiếng Việt đầu tiên khi một hàm đặc biệt xuất hiện."""
    for key in _SPECIAL_NOTE_KEYS_BY_LENGTH:
        if re.search(rf"\b{re.escape(key)}\(", expr_str):
            return SPECIAL_FUNCTION_NOTES[key]
    return None


def special_function_notes_for_expr(expr: Expr) -> list[str]:
    """Trả về ghi chú cho mọi hàm đặc biệt xuất hiện trong biểu thức."""
    text = str(expr)
    notes: list[str] = []
    for key in _SPECIAL_NOTE_KEYS_BY_LENGTH:
        if re.search(rf"\b{re.escape(key)}\(", text):
            notes.append(SPECIAL_FUNCTION_NOTES[key])
    return notes


# ---------------------------------------------------------------------------
# Chuẩn hoá dữ liệu đầu vào (cùng cách tiếp cận như phiên bản đạo hàm)
# ---------------------------------------------------------------------------

def normalise_input(raw: str) -> str:
    """Chuyển ký hiệu toán học thông dụng thành cú pháp Python/SymPy hợp lệ."""
    text = raw.strip()
    text = text.replace("×", "*")
    text = text.replace("^", "**")
    text = re.sub(r"\bX\b", "x", text)

    replacements = {
        "Sin": "sin", "Cos": "cos", "Tan": "tan", "Exp": "exp",
        "Log": "log", "Ln": "log", "Sqrt": "sqrt",
        "SIN": "sin", "COS": "cos", "TAN": "tan", "EXP": "exp",
        "LOG": "log", "LN": "log", "SQRT": "sqrt",
        "Sinh": "sinh", "Cosh": "cosh", "Tanh": "tanh",
        "SINH": "sinh", "COSH": "cosh", "TANH": "tanh",
        "Asin": "asin", "Acos": "acos", "Atan": "atan",
        "ASIN": "asin", "ACOS": "acos", "ATAN": "atan",
        "arcsin": "asin", "arccos": "acos", "arctan": "atan",
        "ArcSin": "asin", "ArcCos": "acos", "ArcTan": "atan",
        "Erf": "erf", "Erfc": "erfc", "Erfi": "erfi",
        "Gamma": "gamma", "Zeta": "zeta", "Sinc": "sinc",
        "H": "Heaviside", "Step": "Heaviside",
        "Delta": "DiracDelta", "Diracdelta": "DiracDelta",
        "lambertw": "LambertW", "Lambertw": "LambertW",
        "Abs": "Abs", "abs": "Abs",
    }
    for old, new in replacements.items():
        text = re.sub(rf"\b{old}\b", new, text)

    text = re.sub(r"(\d)(x)", r"\1*\2", text)
    text = re.sub(r"(\d)\(", r"\1*(", text)
    text = re.sub(r"(x)\(", r"\1*(", text)
    known_function_names = "|".join(sorted(map(re.escape, SYMPY_LOCALS), key=len, reverse=True))
    text = re.sub(rf"(\d)({known_function_names})", r"\1*\2", text)
    text = re.sub(r"(?<![A-Za-z0-9_])x(\d)", r"x*\1", text)

    return text


# ---------------------------------------------------------------------------
# Phân tích biểu thức
# ---------------------------------------------------------------------------

def parse_function(raw: str, x: Symbol) -> Optional[Expr]:
    """Phân tích chuỗi nhập vào thành một biểu thức SymPy hợp lệ chỉ chứa x."""
    try:
        expr = sympify(normalise_input(raw), locals={"x": x, **SYMPY_LOCALS})
        if expr in (oo, -oo, zoo, nan):
            print(f"{C_RED}Lỗi nhập liệu: biểu thức không xác định.{C_RESET}")
            return None
        unknown_symbols = expr.free_symbols - {x}
        if unknown_symbols:
            names = ", ".join(sorted(str(s) for s in unknown_symbols))
            print(f"{C_RED}Lỗi nhập liệu: (các) biến không xác định: {names}.  Chỉ được dùng biến 'x'.{C_RESET}")
            looks_like_x_plus_digits = any(re.match(r"^x\d+$", str(s)) for s in unknown_symbols)
            if looks_like_x_plus_digits:
                print(f"{C_YELLOW}Gợi ý: '{names}' trông giống biến x viết liền ngay trước một con số. "
                      f"Nếu ý bạn là x nhân với số đó, hãy thêm dấu * — "
                      f"ví dụ viết x*2 thay vì x2.{C_RESET}")
            else:
                print(f"{C_YELLOW}Gợi ý: kiểm tra xem bạn có dùng nhầm chữ hoa không (ví dụ X thay vì x), "
                      f"hoặc thiếu dấu * cho phép nhân (ví dụ 2*x thay vì 2x).{C_RESET}")
            return None
        # Kiểm tra nhanh — thử tính tích phân ký hiệu (có thể vẫn ở dạng
        # chưa tính đối với các hàm thực sự không sơ cấp như zeta, điều đó
        # là bình thường).
        integrate(expr, x)
        return expr
    except Exception as err:
        print(f"{C_RED}Lỗi nhập liệu: {err}{C_RESET}")
        print(f"{C_YELLOW}Gợi ý: gõ 'help' để xem các ví dụ nhập liệu.{C_RESET}")
        return None


# ---------------------------------------------------------------------------
# Tính nguyên hàm lặp và tích phân xác định
# ---------------------------------------------------------------------------

def compute_integrals(expr: Expr, x: Symbol, order: int) -> dict[int, Expr]:
    """Tính các nguyên hàm lặp từ bậc 1 đến bậc được yêu cầu.

    order=1  → F(x)  = ∫ f(x) dx
    order=2  → F2(x) = ∫ F(x) dx   (nguyên hàm của nguyên hàm)
    order=3  → F3(x) = ∫ F2(x) dx
    (Các hằng số tích phân được thêm riêng khi hiển thị — xem
    `constant_suffix`.)
    """
    integrals: dict[int, Expr] = {}
    current = expr
    for n in range(1, order + 1):
        current = simplify(integrate(current, x))
        integrals[n] = current
    return integrals


def constant_suffix(order: int) -> str:
    """Trả về hậu tố hằng số tích phân phù hợp với bậc lặp `order`.

    Bậc 1: '+ C'
    Bậc 2: '+ C₁x + C₂'
    Bậc 3: '+ C₁x²/2 + C₂x + C₃'   (dạng thuần nhất tổng quát)
    """
    if order <= 1:
        return "+ C"
    # Xây dựng C1*x^(order-1)/(order-1)! + ... + C_order
    from math import factorial
    parts = []
    for i in range(order - 1, 0, -1):
        idx = order - i
        coeff = f"C{to_subscript_idx(idx)}"
        if i == 1:
            parts.append(f"{coeff}x")
        else:
            denom = factorial(i)
            denom_str = "" if denom == 1 else f"/{denom}"
            power_str = to_superscript(str(i))
            parts.append(f"{coeff}x{power_str}{denom_str}")
    parts.append(f"C{to_subscript_idx(order)}")
    return "+ " + " + ".join(parts)


def to_subscript_idx(n: int) -> str:
    from utils import to_subscript
    return to_subscript(n)


def _finite_real_float(value) -> Optional[float]:
    """Chuyển kết quả SymPy thành một số thực hữu hạn; trả về None nếu phân kỳ."""
    try:
        numeric = complex(value.evalf())
        if abs(numeric.imag) > 1e-7:
            return None
        real = float(numeric.real)
        import math
        return real if math.isfinite(real) else None
    except Exception:
        return None


def singular_points_in_interval(expr: Expr, x: Symbol, a: float, b: float) -> list[Expr]:
    """Tìm các điểm mà f(x) không xác định trên đoạn đóng [a, b]."""
    low, high = sorted((float(a), float(b)))
    try:
        points = singularities(expr, x)
        found: list[Expr] = []
        for point in points:
            if point.is_real is False or point.is_finite is False:
                continue
            try:
                value = float(point.evalf())
            except Exception:
                continue
            if low - 1e-12 <= value <= high + 1e-12:
                found.append(point)
        return sorted(found, key=lambda p: float(p.evalf()))
    except Exception:
        return []


def _improper_integral_value(expr: Expr, x: Symbol, a: float, b: float) -> Optional[float]:
    """Tính một tích phân suy rộng bằng cách tách tại mỗi điểm gián đoạn.

    Mỗi phần phải hội tụ độc lập. Do đó, các giá trị vô cực trái dấu không
    được phép triệt tiêu lẫn nhau thông qua giá trị chính Cauchy.
    """
    reverse = b < a
    low, high = (b, a) if reverse else (a, b)
    points = singular_points_in_interval(expr, x, low, high)
    cuts = [low, *points, high]
    total = 0.0

    for left, right in zip(cuts, cuts[1:]):
        if left == right:
            continue
        try:
            piece = integrate(expr, (x, left, right))
            value = _finite_real_float(piece)
        except Exception:
            value = None
        if value is None:
            return None
        total += value

    return -total if reverse else total


def definite_integral(expr: Expr, x: Symbol, a: float, b: float) -> Optional[float]:
    """Tính diện tích có dấu ∫ₐᵇf(x)dx, kể cả các tích phân suy rộng hội tụ."""
    value = _improper_integral_value(expr, x, a, b)
    if value is not None:
        return value

    # Chỉ dùng tích phân số khi không có điểm kỳ dị nào trong khoảng.
    if singular_points_in_interval(expr, x, a, b):
        return None
    try:
        from scipy import integrate as scipy_integrate
        from utils import safe_lambdify
        f = safe_lambdify(x, expr)
        value, _ = scipy_integrate.quad(lambda v: float(f(v)), a, b, limit=300)
        import math
        return float(value) if math.isfinite(value) else None
    except Exception:
        return None


def geometric_area(expr: Expr, x: Symbol, a: float, b: float) -> Optional[float]:
    """Tính diện tích hình học ∫ₐᵇ|f(x)|dx, kể cả các tích phân suy rộng hội tụ."""
    value = _improper_integral_value(Abs(expr), x, a, b)
    if value is not None:
        return abs(value)

    if singular_points_in_interval(expr, x, a, b):
        return None
    try:
        from scipy import integrate as scipy_integrate
        from utils import safe_lambdify
        f = safe_lambdify(x, expr)
        value, _ = scipy_integrate.quad(lambda v: abs(float(f(v))), a, b, limit=400)
        import math
        return float(abs(value)) if math.isfinite(value) else None
    except Exception:
        return None


def area_education_lines(expr: Expr, x: Symbol, a: float, b: float) -> list[str]:
    """Giải thích ngắn gọn tại sao diện tích có thể hoặc không thể tính được."""
    signed = definite_integral(expr, x, a, b)
    geometric = geometric_area(expr, x, a, b)
    points = singular_points_in_interval(expr, x, a, b)
    lines: list[str] = []

    if points:
        shown = ", ".join(human_math(p) for p in points)
        lines.append(f"Hàm số gián đoạn trong khoảng này tại x = {shown}.")

        # Giải thích khi nào mẫu số bằng 0, khi điều này có thể xác định được.
        try:
            _, denominator = fraction(together(expr))
            zero_points = [p for p in points if simplify(denominator.subs(x, p)) == 0]
            if zero_points:
                lines.append("Tại điểm này mẫu số bằng 0, nên hàm số không xác định.")
        except Exception:
            pass

        asymptotes: list[str] = []
        for p in points:
            try:
                left_lim = limit(expr, x, p, dir="-")
                right_lim = limit(expr, x, p, dir="+")
                if left_lim in (oo, -oo) or right_lim in (oo, -oo):
                    asymptotes.append(human_math(p))
            except Exception:
                continue
        if asymptotes:
            lines.append(f"Đồ thị có tiệm cận đứng tại x = {', '.join(asymptotes)}.")
        lines.append("Tích phân phải được tách tại mỗi điểm gián đoạn và tính bằng giới hạn một phía.")

    if signed is None:
        lines.append("Diện tích có dấu không có giá trị hữu hạn vì tích phân suy rộng này phân kỳ.")
    else:
        lines.append("Tích phân có dấu hội tụ về một giá trị hữu hạn.")

    if geometric is None:
        lines.append("Diện tích hình học là vô hạn hoặc phân kỳ vì ∫|f(x)|dx không hội tụ.")
    else:
        lines.append("Diện tích hình học hội tụ; mọi vùng đều được tính dương thông qua ∫|f(x)|dx.")

    if not points and signed is None:
        lines.append("Hàm số có thể tăng quá nhanh, có miền xác định phức tạp, hoặc phương pháp số có thể không hội tụ.")
    return lines



def area_working_lines(expr: Expr, x: Symbol, a: float, b: float) -> list[str]:
    """Tạo lời giải từng bước cho diện tích có dấu và diện tích hình học.

    - Diện tích có dấu dùng Định lý cơ bản của giải tích: F(b) - F(a).
    - Diện tích hình học tách khoảng tại các nghiệm của f(x), sau đó cộng
      giá trị tuyệt đối của tích phân trên mỗi khoảng con.
    - Nếu có điểm kỳ dị hoặc phân kỳ, trả về lời giải thích về tích phân suy rộng.
    """
    lines: list[str] = []
    signed = definite_integral(expr, x, a, b)
    geometric = geometric_area(expr, x, a, b)
    singular_points = singular_points_in_interval(expr, x, a, b)

    lines.append("A. LỜI GIẢI DIỆN TÍCH CÓ DẤU")
    lines.append(f"   I = ∫[{a:g}, {b:g}] f(x) dx")

    if singular_points:
        shown = ", ".join(human_math(point) for point in singular_points)
        lines.append(f"   Bước 1: Hàm số gián đoạn tại x = {shown}.")
        lines.append("   Bước 2: Tách tích phân tại mỗi điểm gián đoạn và tính giới hạn một phía.")
        for text in area_education_lines(expr, x, a, b):
            lines.append(f"   • {text}")
        if signed is None:
            lines.append("   Kết luận: diện tích có dấu không tồn tại dưới dạng một số hữu hạn.")
        else:
            lines.append(f"   Kết luận: tích phân suy rộng hội tụ, I = {signed:.6f}.")
    else:
        try:
            F = simplify(integrate(expr, x))
            Fa = simplify(F.subs(x, a))
            Fb = simplify(F.subs(x, b))
            lines.append(f"   Bước 1: Tìm một nguyên hàm F(x) = {human_math(F)}.")
            lines.append("   Bước 2: Áp dụng Định lý cơ bản của giải tích:")
            lines.append(f"            I = F({b:g}) − F({a:g})")
            lines.append(f"              = ({human_math(Fb)}) − ({human_math(Fa)})")
            if signed is not None:
                lines.append(f"              = {signed:.6f}")
                if signed > 1e-9:
                    lines.append("   Kết luận: kết quả có dấu dương, nên diện tích phía trên trục hoành lớn hơn.")
                elif signed < -1e-9:
                    lines.append("   Kết luận: kết quả có dấu âm, nên diện tích phía dưới trục hoành lớn hơn về độ lớn.")
                else:
                    lines.append("   Kết luận: phần đóng góp dương và âm triệt tiêu nhau chính xác.")
            else:
                lines.append("   Kết luận: không thu được giá trị hữu hạn.")
        except Exception:
            if signed is not None:
                lines.append(f"   Tính trực tiếp bằng ký hiệu/số học: I = {signed:.6f}.")
            else:
                lines.append("   Không thể tính được một giá trị hữu hạn.")

    lines.append("")
    lines.append("B. LỜI GIẢI DIỆN TÍCH HÌNH HỌC")
    lines.append(f"   A = ∫[{a:g}, {b:g}] |f(x)| dx")

    if geometric is None:
        if singular_points:
            lines.append("   Vì ∫|f(x)|dx không hội tụ, diện tích hình học là vô hạn hoặc không xác định.")
        else:
            lines.append("   Không thể xác định một diện tích hình học hữu hạn trên khoảng đã chọn.")
        return lines

    # Tìm các nghiệm nằm hẳn bên trong khoảng để có thể tách diện tích hình học.
    roots: list[float] = []
    try:
        from integral_point_analysis import numerical_roots
        roots = [r for r in numerical_roots(expr, x, min(a, b), max(a, b))
                 if min(a, b) + 1e-8 < r < max(a, b) - 1e-8]
    except Exception:
        roots = []

    points = [float(a)] + sorted(roots) + [float(b)]
    if roots:
        roots_text = ", ".join(f"{r:.6g}" for r in roots)
        lines.append(f"   Bước 1: Tìm các giao điểm với trục hoành trong khoảng: x = {roots_text}.")
        lines.append("   Bước 2: Tách khoảng tại các giao điểm với trục hoành và xác định dấu của f(x).")
        total = 0.0
        for idx, (left, right) in enumerate(zip(points[:-1], points[1:]), start=1):
            mid = (left + right) / 2
            try:
                sign_value = float(expr.subs(x, mid).evalf())
            except Exception:
                sign_value = 0.0
            piece = definite_integral(expr, x, left, right)
            if piece is None:
                lines.append(f"   Khoảng {idx}: [{left:.6g}, {right:.6g}] không thể tính được.")
                continue
            area_piece = abs(piece)
            total += area_piece
            sign_text = "dương" if sign_value >= 0 else "âm"
            operation = "giữ nguyên dấu" if piece >= 0 else "đổi dấu"
            lines.append(
                f"   Khoảng {idx}: [{left:.6g}, {right:.6g}], f(x) {sign_text}; "
                f"∫f(x)dx = {piece:.6f} → {operation} → diện tích = {area_piece:.6f}."
            )
        lines.append("   Bước 3: Cộng tất cả các phần diện tích dương:")
        pieces = []
        for left, right in zip(points[:-1], points[1:]):
            value = definite_integral(expr, x, left, right)
            if value is not None:
                pieces.append(f"{abs(value):.6f}")
        if pieces:
            lines.append(f"            A = {' + '.join(pieces)}")
        lines.append(f"              = {geometric:.6f}")
    else:
        lines.append("   Bước 1: f(x) không đổi dấu trên khoảng (không có nghiệm nằm bên trong).")
        if signed is not None and signed >= 0:
            lines.append("   Bước 2: f(x) ≥ 0 trên khoảng, nên |f(x)| = f(x).")
        elif signed is not None:
            lines.append("   Bước 2: f(x) ≤ 0 trên khoảng, nên |f(x)| = −f(x).")
        else:
            lines.append("   Bước 2: Lấy giá trị tuyệt đối của hàm số trên toàn bộ khoảng.")
        lines.append(f"   Bước 3: A = ∫[{a:g}, {b:g}] |f(x)|dx = {geometric:.6f}.")

    lines.append("   Kết luận: diện tích hình học luôn không âm vì mọi vùng đều được cộng dương.")
    return lines

def integral_label(order: int) -> str:
    labels = {1: "F(x)", 2: "F₂(x)", 3: "F₃(x)"}
    return labels.get(order, f"F₍{order}₎(x)")


def integral_title(order: int) -> str:
    titles = {
        1: "NGUYÊN HÀM (TÍCH PHÂN BẤT ĐỊNH)",
        2: "NGUYÊN HÀM LẶP BẬC HAI  (∫∫ f dx dx)",
        3: "NGUYÊN HÀM LẶP BẬC BA   (∫∫∫ f dx dx dx)",
    }
    return titles.get(order, f"NGUYÊN HÀM LẶP, BẬC {order}")


def readable_integral(expr: Expr, order: int = 1) -> Expr:
    """Khai triển nguyên hàm bậc một để dễ đọc hơn."""
    return expand(expr) if order == 1 else expr


# ---------------------------------------------------------------------------
# Các bước giải nguyên hàm bậc một dành cho học sinh mới bắt đầu
# ---------------------------------------------------------------------------

def _verification_lines(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str]:
    """Chứng minh rằng lấy đạo hàm của nguyên hàm đề xuất sẽ cho lại f(x)."""
    try:
        derivative_check = simplify(diff(antiderivative, x))
        difference = simplify(derivative_check - expr)
        check_text = "Đã kiểm chứng: đạo hàm bằng đúng hàm số ban đầu." if difference == 0 else (
            "Phép kiểm tra ký hiệu không rút gọn chính xác về 0; hãy so sánh kỹ hai biểu thức."
        )
        return [
            "",
            "Kiểm chứng — lấy đạo hàm của kết quả:",
            f"  d/dx [{human_math(_safe_expand(antiderivative))}] = {human_math(_safe_expand(derivative_check))}",
            f"  Hàm số ban đầu: f(x) = {human_math(expr)}",
            f"  {check_text}",
            "",
            "Vì sao cần cộng thêm + C:",
            "  Đạo hàm của mọi hằng số đều bằng 0, nên mọi hàm F(x) + C đều có cùng đạo hàm f(x).",
        ]
    except Exception:
        return [
            "",
            "Kiểm chứng:",
            "  Lấy đạo hàm của nguyên hàm đề xuất. Kết quả phải cho lại đúng hàm số ban đầu f(x).",
            "",
            "Vì sao cần cộng thêm + C:",
            "  Đạo hàm của mọi hằng số đều bằng 0, nên tích phân bất định biểu diễn cả một họ hàm F(x) + C.",
        ]


def first_integral_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str]:
    """Trả về lời giải nguyên hàm rõ ràng, phù hợp cho người mới bắt đầu."""
    learning_notes = special_function_notes_for_expr(expr)

    if expr.is_Add:
        lines = _sum_rule_working(expr, antiderivative, x)
    elif expr.is_Pow and expr.base == x and expr.exp.is_number:
        lines = _power_rule_working(expr, antiderivative, x)
    elif _is_simple_table_lookup(expr, x):
        lines = _table_lookup_working(expr, antiderivative, x)
    else:
        # Thử hai kỹ thuật "nhận dạng theo hình dạng ở bất kỳ đâu trong cây
        # biểu thức" trước — đổi biến lượng giác (mẫu hình căn thức) và phân
        # thức đơn giản (hàm hữu tỉ) — trước khi chuyển sang cách phân loại
        # theo Mul/dạng-chuỗi dùng cho phép đổi biến và tích phân từng phần.
        trig_lines = _trig_substitution_working(expr, antiderivative, x)
        pf_lines = None if trig_lines else _partial_fractions_working(expr, antiderivative, x)

        if trig_lines:
            lines = trig_lines
        elif pf_lines:
            lines = pf_lines
        elif expr.is_Mul:
            u_sub_lines = _substitution_working(expr, antiderivative, x)
            if u_sub_lines:
                lines = u_sub_lines
            else:
                parts_lines = _by_parts_working(expr, antiderivative, x)
                lines = parts_lines if parts_lines else _generic_working(expr, antiderivative)
        elif _is_chain_like(expr, x):
            u_sub_lines = _substitution_working(expr, antiderivative, x)
            lines = u_sub_lines if u_sub_lines else _generic_working(expr, antiderivative)
        else:
            lines = _generic_working(expr, antiderivative)

    lines.extend(_verification_lines(expr, antiderivative, x))

    if learning_notes:
        lines.extend(["", "Thông tin thêm về hàm nâng cao / hàm đặc biệt:", ""])
        lines.extend(learning_notes)
    return lines


def _safe_expand(expr: Expr) -> Expr:
    try:
        return expand(expr)
    except Exception:
        return expr


# --- Quy tắc tổng / hiệu --------------------------------------------------

def _sum_rule_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str]:
    terms = list(expr.as_ordered_terms())
    lines = [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: QUY TẮC TỔNG / HIỆU",
        "",
        "Công thức:",
        "  ∫[u(x) ± v(x)] dx = ∫u(x) dx ± ∫v(x) dx",
        "",
        "Quy tắc này cho phép lấy tích phân một đa thức hoặc tổng các hàm số từng số hạng một.",
        "",
        f"Đề bài: f(x) = {human_math(expr)}",
        "",
        "Bước 1 — Tách tích phân thành các số hạng riêng biệt:",
        "  ∫f(x)dx = " + " + ".join(f"∫({human_math(t)})dx" for t in terms).replace("+ ∫(-", "− ∫("),
        "",
        "Bước 2 — Áp dụng quy tắc nguyên hàm phù hợp cho từng số hạng:",
    ]
    integrated_terms = []
    for i, term in enumerate(terms, start=1):
        F_term = simplify(integrate(term, x))
        integrated_terms.append(F_term)
        coeff, power_part = term.as_coeff_Mul()
        if power_part == x:
            rule = "quy tắc hằng số nhân và quy tắc luỹ thừa với n = 1"
        elif power_part.is_Pow and power_part.base == x and power_part.exp.is_number:
            rule = f"quy tắc hằng số nhân và quy tắc luỹ thừa với n = {human_math(power_part.exp)}"
        elif term.is_number:
            rule = "quy tắc hằng số: ∫k dx = kx"
        elif _is_simple_table_lookup(term, x):
            rule = "bảng nguyên hàm cơ bản"
        else:
            rule = "quy tắc tích phân chuẩn phù hợp"
        lines.extend([
            f"  Số hạng {i}: ∫({human_math(term)})dx",
            f"          Phương pháp: {rule}",
            f"          Kết quả: {human_math(_safe_expand(F_term))}",
        ])
    combined = simplify(sum(integrated_terms))
    lines.extend([
        "",
        "Bước 3 — Kết hợp các nguyên hàm lại:",
        f"  ∫f(x)dx = {human_math(_safe_expand(combined))}",
        "",
        "Bước 4 — Thêm hằng số tích phân:",
        f"  Kết quả cuối cùng: ∫f(x)dx = {human_math(_safe_expand(antiderivative))} + C",
    ])
    return lines


# --- Quy tắc luỹ thừa -------------------------------------------------------

def _power_rule_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str]:
    power = expr.exp
    final_answer = human_math(_safe_expand(antiderivative))

    if power == -1:
        return [
            "Lời giải nguyên hàm:",
            "Quy tắc áp dụng: TRƯỜNG HỢP ĐẶC BIỆT n = −1",
            "",
            "Công thức:  ∫x⁻¹dx = ∫(1/x)dx = ln|x| + C",
            "(Không thể dùng quy tắc luỹ thừa thông thường vì n + 1 = 0.)",
            "",
            f"Kết quả cuối cùng: ∫f(x)dx = {final_answer} + C",
        ]

    new_power = simplify(power + 1)
    return [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: QUY TẮC LUỸ THỪA CHO TÍCH PHÂN",
        "",
        "Công thức:  ∫xⁿdx = xⁿ⁺¹/(n + 1) + C   (với n ≠ −1)",
        "Tăng số mũ thêm 1, sau đó chia cho số mũ mới.",
        "",
        f"Bước 1 — Xác định số mũ: n = {human_math(power)}",
        "",
        f"Bước 2 — Tăng số mũ thêm 1: n + 1 = {human_math(power)} + 1 = {human_math(new_power)}",
        "",
        f"Bước 3 — Chia cho số mũ mới: ∫f(x)dx = x{to_superscript(str(new_power))} / {human_math(new_power)}",
        "",
        f"Bước 4 — Rút gọn: ∫f(x)dx = {final_answer}",
        "",
        f"Kết quả cuối cùng: ∫f(x)dx = {final_answer} + C",
    ]


# --- Bảng nguyên hàm cơ bản (sin, cos, exp, ...) --------------------------

_TABLE_LOOKUP: dict[str, str] = {
    "sin":  "∫sin(x)dx = −cos(x) + C",
    "cos":  "∫cos(x)dx = sin(x) + C",
    "tan":  "∫tan(x)dx = −ln|cos(x)| + C",
    "exp":  "∫eˣdx = eˣ + C",
    "sinh": "∫sinh(x)dx = cosh(x) + C",
    "cosh": "∫cosh(x)dx = sinh(x) + C",
    "sqrt": "∫√x dx = (2/3)x^(3/2) + C",
}


def _is_simple_table_lookup(expr: Expr, x: Symbol) -> bool:
    return (
        hasattr(expr, "func")
        and len(getattr(expr, "args", ())) == 1
        and expr.args[0] == x
        and expr.func.__name__ in _TABLE_LOOKUP
    )


def _table_lookup_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str]:
    func_name = expr.func.__name__
    formula = _TABLE_LOOKUP[func_name]
    final_answer = human_math(_safe_expand(antiderivative))
    return [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: BẢNG NGUYÊN HÀM CƠ BẢN",
        "",
        f"f(x) = {human_math(expr)} là một hàm số cơ bản có nguyên hàm đã biết:",
        "",
        f"  {formula}",
        "",
        f"Kết quả cuối cùng: ∫f(x)dx = {final_answer} + C",
    ]


# --- Đổi biến số (u-substitution / quy tắc chuỗi đảo ngược) ----------------

def _is_chain_like(expr: Expr, x: Symbol) -> bool:
    # Lệnh gọi hàm có tên với đối số không tầm thường, ví dụ sin(g(x)), exp(g(x)).
    if (
        hasattr(expr, "func")
        and len(getattr(expr, "args", ())) == 1
        and expr.args[0] != x
        and expr.args[0].has(x)
    ):
        return True
    # g(x)**n với n là một số cố định, ví dụ (x**2+1)**3 — quy tắc chuỗi đảo
    # ngược d/dx[g(x)**n] = n·g(x)**(n-1)·g'(x) vẫn áp dụng y hệt, chỉ là nó
    # được viết bằng Pow thay vì một lệnh gọi hàm có tên.
    if expr.is_Pow and expr.exp.is_number and expr.base != x and expr.base.has(x):
        return True
    return False


def _substitution_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str] | None:
    """Phát hiện các biểu thức dạng f(g(x))·g'(x), nơi đặt u = g(x) giúp đơn giản hoá."""
    # Trường hợp A: chính expr là h(g(x)) với g(x) != x (thuần dạng chuỗi,
    # không có thừa số nhân thêm — ví dụ chỉ riêng sin(x**2) KHÔNG thể giải
    # bằng phép đổi biến nếu thiếu thừa số g'(x) tương ứng, nhưng ta vẫn hiển
    # thị ý tưởng đổi biến khi g là hàm bậc nhất (ax+b), vì đây là mẫu hình
    # rất phổ biến của học sinh với một hệ số hằng ẩn.
    candidates: list[Expr] = []
    if expr.is_Mul:
        factors = list(expr.args)
        for i, factor in enumerate(factors):
            if _is_chain_like(factor, x):
                inside = factor.args[0]
                rest = Mul(*[f for j, f in enumerate(factors) if j != i]) if len(factors) > 1 else Integer(1)
                candidates.append((factor, inside, rest))
    elif _is_chain_like(expr, x):
        inside = expr.args[0]
        if inside.is_Add or (inside.is_Mul and inside.has(x)):
            # ví dụ sin(3*x + 1) — bên trong là bậc nhất theo x
            candidates.append((expr, inside, Integer(1)))

    for factor, inside, rest in candidates:
        inside_derivative = simplify(diff(inside, x))
        if inside_derivative == 0:
            continue
        # Kiểm tra xem `rest` có phải là bội hằng số của inside_derivative không
        ratio = simplify(rest / inside_derivative) if inside_derivative != 0 else None
        if ratio is not None and ratio.is_number:
            return _build_substitution_lines(expr, antiderivative, x, factor, inside, inside_derivative, rest, ratio)
    return None


def _build_substitution_lines(expr, antiderivative, x, factor, inside, inside_derivative, rest, ratio) -> list[str]:
    u_str = human_math(inside)
    du_str = human_math(inside_derivative)
    final_answer = human_math(_safe_expand(antiderivative))
    u_symbol = Symbol("u")

    if factor.is_Pow:
        # Dạng g(x)**n — hiển thị là u^n thay vì một lệnh gọi hàm có tên.
        power = factor.exp
        outer_display = f"u{to_superscript(str(power))}"
        outer_u = u_symbol ** power
    else:
        outer_func = factor.func.__name__
        outer_display = f"{outer_func}(u)"
        outer_u = factor.func(u_symbol)

    lines = [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: PHÉP ĐỔI BIẾN (ĐẶT U)",
        "",
        "Dùng phương pháp này khi biểu thức có dạng f(g(x))·g′(x).",
        "",
        f"f(x) = {human_math(expr)}",
        "",
        "Bước 1 — Chọn một phép đổi biến:",
        f"  u = {u_str}",
        "",
        "Bước 2 — Lấy đạo hàm của u theo x:",
        f"  du/dx = {du_str}   ⟹   du = ({du_str}) dx",
        "",
    ]
    if ratio == 1:
        lines.extend([
            "Bước 3 — Nhận ra rằng thừa số còn lại chính là du:",
            f"  f(x)dx  =  {outer_display} du",
        ])
    else:
        lines.extend([
            f"Bước 3 — Thừa số còn lại bằng {human_math(ratio)}·du, do đó:",
            f"  f(x)dx  =  {human_math(ratio)}·{outer_display} du",
        ])
    try:
        outer_integral = simplify(integrate(outer_u, u_symbol))
        transformed_result = simplify(ratio * outer_integral)
        transformed_integral_text = f"{human_math(ratio)} × ∫{human_math(outer_u)} du" if ratio != 1 else f"∫{human_math(outer_u)} du"
        transformed_result_text = human_math(transformed_result)
    except Exception:
        transformed_integral_text = "tích phân đã chuyển đổi theo u"
        transformed_result_text = "nguyên hàm cơ bản tương ứng"

    lines.extend([
        "",
        "Bước 4 — Lấy tích phân theo u bằng công thức chuẩn phù hợp:",
        f"  {transformed_integral_text} = {transformed_result_text}",
        "",
        "Bước 5 — Thay ngược lại và rút gọn:",
        f"  Thay u bằng {u_str}.",
        f"  ∫f(x)dx = {final_answer}",
        "",
        f"Kết quả cuối cùng: ∫f(x)dx = {final_answer} + C",
    ])
    return lines


# --- Tích phân từng phần --------------------------------------------------

def _by_parts_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str] | None:
    factors = [f for f in expr.args if not f.is_number]
    if len(factors) < 2:
        return None
    # Ưu tiên chọn một thừa số đa thức làm "u" (heuristic kiểu LIATE)
    poly_factors = [f for f in factors if f.is_polynomial(x) and not f.is_number]
    if not poly_factors:
        return None
    u = poly_factors[0]
    dv_expr = simplify(expr / u)
    try:
        v = simplify(integrate(dv_expr, x))
        if v.has(Integral):
            return None
    except Exception:
        return None
    du = simplify(diff(u, x))
    remaining = simplify(v * du)
    try:
        remaining_integral = simplify(integrate(remaining, x))
        if remaining_integral.has(Integral):
            return None
    except Exception:
        return None
    final_answer = human_math(_safe_expand(antiderivative))
    return [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: TÍCH PHÂN TỪNG PHẦN",
        "",
        "Công thức:  ∫u dv = uv − ∫v du",
        "Dùng quy tắc này khi hai loại hàm số khác nhau được nhân với nhau",
        "(ví dụ: đa thức × lượng giác, hoặc đa thức × hàm mũ).",
        "",
        "Bước 1 — Chọn u (ưu tiên phần trở nên đơn giản hơn khi lấy đạo hàm) và dv:",
        f"  u  = {human_math(u)}",
        f"  dv = {human_math(dv_expr)} dx",
        "",
        "Bước 2 — Tính du (lấy đạo hàm của u) và v (lấy tích phân của dv):",
        f"  du = {human_math(du)} dx",
        f"  v  = {human_math(v)}",
        "",
        "Bước 3 — Thay vào công thức tích phân từng phần:",
        f"  ∫f(x)dx = ({human_math(u)})({human_math(v)}) − ∫ ({human_math(v)})({human_math(du)}) dx",
        "",
        "Bước 4 — Tính tích phân còn lại:",
        f"  ∫ ({human_math(v)})({human_math(du)}) dx = {human_math(_safe_expand(remaining_integral))}",
        "",
        "Bước 5 — Thay giá trị đó vào công thức và rút gọn:",
        f"  ∫f(x)dx = {human_math(_safe_expand(u*v))} − ({human_math(_safe_expand(remaining_integral))})",
        f"            = {final_answer}",
        "",
        "Bước 6 — Thêm hằng số tích phân:",
        f"  ∫f(x)dx = {final_answer} + C",
        "",
        f"Kết quả cuối cùng: ∫f(x)dx = {final_answer} + C",
    ]


# --- Phân tích thành phân thức đơn giản ------------------------------------

def _is_rational_function_for_pf(expr: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """Trả về (tử số, mẫu số) nếu expr là một hàm hữu tỉ p(x)/q(x)
    với deg(q) >= 2 — ngưỡng mà tại đó phân thức đơn giản thực sự
    tách được thành nhiều hơn một số hạng."""
    try:
        if not expr.is_rational_function(x):
            return None
        numerator, denominator = fraction(together(expr))
        if denominator == 1:
            return None
        if degree(denominator, x) < 2:
            return None
    except Exception:
        return None
    return numerator, denominator


def _partial_fractions_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str] | None:
    """Phát hiện một hàm hữu tỉ có mẫu số phân tích được thành hai thừa số
    trở lên, và trình bày phép phân tích thành phân thức đơn giản từng bước.

    Trả về None (để bộ xử lý khác đảm nhận) khi mẫu số thực sự không phân
    tích được trên tập số hữu tỉ — ví dụ 1/(x**2+1) — vì khi đó apart() sẽ
    để nguyên nó là một số hạng duy nhất và không có gì để tách.
    """
    parts = _is_rational_function_for_pf(expr, x)
    if parts is None:
        return None
    numerator, denominator = parts

    try:
        decomposed = apart(expr, x)
    except Exception:
        return None

    terms = decomposed.as_ordered_terms()
    if len(terms) < 2:
        return None

    try:
        factored_denom = factor(denominator)
    except Exception:
        factored_denom = denominator

    final_answer = human_math(_safe_expand(antiderivative))
    decomposition_text = " + ".join(human_math(t) for t in terms).replace("+ -", "− ")

    lines = [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: PHÂN THỨC ĐƠN GIẢN",
        "",
        "Dùng phương pháp này cho một hàm hữu tỉ p(x)/q(x) khi deg(q) ≥ 2",
        "và q(x) phân tích được thành các phần bậc nhất hoặc bậc hai đơn giản hơn.",
        "",
        f"f(x) = {human_math(expr)}",
        "",
        "Bước 1 — Phân tích mẫu số thành nhân tử:",
        f"  {human_math(denominator)} = {human_math(factored_denom)}",
        "",
        "Bước 2 — Tách thành các phân thức đơn giản:",
        f"  f(x) = {decomposition_text}",
        "",
        "Bước 3 — Lấy tích phân từng phân thức đơn giản riêng biệt:",
    ]
    integrated_terms = []
    for i, term in enumerate(terms, start=1):
        try:
            F_term = simplify(integrate(term, x))
        except Exception:
            return None
        integrated_terms.append(F_term)
        lines.append(f"  Số hạng {i}: ∫({human_math(term)}) dx = {human_math(_safe_expand(F_term))}")

    combined = simplify(sum(integrated_terms))
    lines.extend([
        "",
        "Bước 4 — Kết hợp các kết quả lại:",
        f"  ∫f(x)dx = {human_math(_safe_expand(combined))}",
        "",
        "Bước 5 — Thêm hằng số tích phân:",
        f"  ∫f(x)dx = {final_answer} + C",
        "",
        f"Kết quả cuối cùng: ∫f(x)dx = {final_answer} + C",
    ])
    return lines


# --- Đổi biến lượng giác (trigonometric substitution) -----------------------

def _find_trig_sub_radical(expr: Expr, x: Symbol):
    """Tìm trong expr một thừa số √(a² − x²), √(a² + x²), hoặc √(x² − a²)
    — xuất hiện dưới dạng sqrt(...) hoặc 1/sqrt(...) — trong đó a là một
    hằng số dương. Trả về (node, a_value, kind, exponent) hoặc None."""
    a = Wild("a", exclude=[x, 0])
    patterns = [
        (a ** 2 - x ** 2, "a2-x2"),
        (a ** 2 + x ** 2, "a2+x2"),
        (x ** 2 - a ** 2, "x2-a2"),
    ]
    for node in expr.atoms(Pow):
        exponent = node.exp
        if exponent not in (Rational(1, 2), Rational(-1, 2)):
            continue
        base = node.base
        for pattern, kind in patterns:
            match = base.match(pattern)
            if match:
                a_val = match.get(a)
                if a_val is not None and a_val.is_number and a_val.is_positive:
                    return node, a_val, kind, exponent
    return None


def _trig_substitution_working(expr: Expr, antiderivative: Expr, x: Symbol) -> list[str] | None:
    """Phát hiện một biểu thức dưới dấu tích phân được xây dựng (sai khác một
    thừa số hằng) hoàn toàn từ √(a² − x²), √(a² + x²), hoặc √(x² − a²), và
    trình bày các bước đổi biến lượng giác: chọn x = a·sin/tan/sec(θ), rút
    gọn căn thức bằng một đồng nhất thức Pythagoras, lấy tích phân theo θ,
    rồi chuyển ngược lại theo x.

    Trả về None khi căn thức chỉ là một phần của một tích lớn hơn, trộn lẫn
    với các thừa số phụ thuộc x khác (ví dụ x·√(9−x²)) — mẫu hình đó là phép
    đổi biến thông thường, không phải đổi biến lượng giác, và được để lại
    cho bộ xử lý đó.
    """
    found = _find_trig_sub_radical(expr, x)
    if found is None:
        return None
    node, a_val, kind, exponent = found

    try:
        ratio = simplify(expr / node)
    except Exception:
        return None
    if not ratio.is_number:
        return None

    a_str = human_math(a_val)
    final_answer = human_math(_safe_expand(antiderivative))

    if kind == "a2-x2":
        sub_x = f"{a_str} sin(θ)"
        dx_expr = f"{a_str} cos(θ) dθ"
        radical_before = f"√({a_str}² − x²)"
        radical_after = f"{a_str} cos(θ)"
        identity = "1 − sin²θ = cos²θ"
        inverse = f"θ = arcsin(x / {a_str})"
    elif kind == "a2+x2":
        sub_x = f"{a_str} tan(θ)"
        dx_expr = f"{a_str} sec²(θ) dθ"
        radical_before = f"√({a_str}² + x²)"
        radical_after = f"{a_str} sec(θ)"
        identity = "1 + tan²θ = sec²θ"
        inverse = f"θ = arctan(x / {a_str})"
    else:
        sub_x = f"{a_str} sec(θ)"
        dx_expr = f"{a_str} sec(θ)tan(θ) dθ"
        radical_before = f"√(x² − {a_str}²)"
        radical_after = f"{a_str} tan(θ)"
        identity = "sec²θ − 1 = tan²θ"
        inverse = f"θ = arcsec(x / {a_str})"

    lines = [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: ĐỔI BIẾN LƯỢNG GIÁC",
        "",
        "Dùng phương pháp này khi biểu thức dưới dấu tích phân chứa √(a² − x²), √(a² + x²), hoặc √(x² − a²).",
        "",
        f"f(x) = {human_math(expr)}",
        "",
        "Bước 1 — Chọn phép đổi biến:",
        f"  x = {sub_x}",
        f"  dx = {dx_expr}",
        "",
        "Bước 2 — Rút gọn căn thức bằng một đồng nhất thức Pythagoras:",
        f"  {radical_before} = {radical_after}   (dùng {identity})",
        "",
    ]

    coeff_text = "" if ratio == 1 else f"{human_math(ratio)}·"

    if exponent == Rational(-1, 2):
        lines.extend([
            "Bước 3 — Thay vào; căn thức ở mẫu số triệt tiêu với thừa số tương ứng từ dx:",
            f"  ∫f(x)dx = {coeff_text}∫dθ",
            "",
            "Bước 4 — Lấy tích phân theo θ:",
            f"  {coeff_text}∫dθ = {coeff_text}θ + C",
            "",
            "Bước 5 — Chuyển ngược lại theo x bằng quan hệ ngược:",
            f"  {inverse}",
            f"  ∫f(x)dx = {final_answer}",
        ])
    else:
        dx_no_dtheta = dx_expr.replace(" dθ", "")
        lines.extend([
            "Bước 3 — Thay vào tích phân:",
            f"  ∫f(x)dx = {coeff_text}∫({radical_after})·({dx_no_dtheta}) dθ",
            "",
            "Bước 4 — Khai triển, lấy tích phân bằng đồng nhất thức hạ bậc, rồi chuyển ngược lại theo x:",
            f"  {inverse}",
            f"  ∫f(x)dx = {final_answer}",
        ])

    lines.extend(["", f"Kết quả cuối cùng: ∫f(x)dx = {final_answer} + C"])
    return lines


# --- Trường hợp mặc định ----------------------------------------------------

def _generic_working(expr: Expr, antiderivative: Expr) -> list[str]:
    final_answer = human_math(_safe_expand(antiderivative))
    note = ""
    if antiderivative.has(Integral):
        note = (
            "\nLưu ý: SymPy không tìm được dạng đóng sơ cấp cho tích phân này — "
            "vì vậy kết quả được để lại dưới dạng một đối tượng Integral chưa tính."
        )
    return [
        "Lời giải nguyên hàm:",
        "Quy tắc áp dụng: TÍCH PHÂN KÝ HIỆU TRỰC TIẾP (SymPy)",
        "",
        f"f(x)      = {human_math(expr)}",
        f"∫f(x)dx   = {final_answer} + C{note}",
    ]
