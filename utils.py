"""Các hàm tiện ích chung: mã màu, tính toán số học an toàn, và các hàm hỗ trợ nhập liệu."""

from __future__ import annotations

import re

import numpy as np
import sympy as sp

try:
    import scipy.special as _sc
except ImportError:
    _sc = None

# ---------------------------------------------------------------------------
# Mã màu cho terminal (tự động vô hiệu hoá nếu chưa cài colorama)
# ---------------------------------------------------------------------------

try:
    import colorama
    colorama.init(autoreset=True)
    C_RESET   = colorama.Style.RESET_ALL
    C_BOLD    = colorama.Style.BRIGHT
    C_CYAN    = colorama.Fore.CYAN
    C_GREEN   = colorama.Fore.GREEN
    C_YELLOW  = colorama.Fore.YELLOW
    C_RED     = colorama.Fore.RED
    C_BLUE    = colorama.Fore.BLUE
    C_MAGENTA = colorama.Fore.MAGENTA
except ImportError:
    C_RESET = C_BOLD = C_CYAN = C_GREEN = ""
    C_YELLOW = C_RED = C_BLUE = C_MAGENTA = ""


# ---------------------------------------------------------------------------
# Hàm hỗ trợ chuyển thành chữ số trên/dưới (superscript / subscript)
# ---------------------------------------------------------------------------

_SUPERSCRIPT_MAP = str.maketrans(
    "0123456789-+().abcdefghijklmnopqrstuvwxyz",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾·ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖ𐞥ʳˢᵗᵘᵛʷˣʸᶻ",
)

_SUBSCRIPT_MAP = str.maketrans(
    "0123456789-+().",
    "₀₁₂₃₄₅₆₇₈₉₋₊₍₎.",
)


def to_superscript(value: str | int) -> str:
    """Chuyển các ký tự số / dấu thành dạng chữ số trên (superscript) Unicode."""
    return str(value).translate(_SUPERSCRIPT_MAP)


def to_subscript(value: str | int) -> str:
    """Chuyển các ký tự số / dấu thành dạng chữ số dưới (subscript) Unicode."""
    return str(value).translate(_SUBSCRIPT_MAP)


# ---------------------------------------------------------------------------
# Phân biệt trực quan cho biến x (chỉ dùng trong matplotlib)
# ---------------------------------------------------------------------------
#
# human_math() hiển thị phép nhân bằng dấu "×", nhưng chữ "x" thường (ASCII)
# dùng làm biến vẫn có thể trông giống dấu nhân khi nhìn thoáng qua (cùng độ
# rộng/hình dạng trong nhiều font sans-serif). Một chữ "x" in nghiêng thật sự
# theo chuẩn Unicode ("𝑥", U+1D465) sẽ giải quyết được vấn đề này, nhưng ký tự
# đó không có sẵn trong font mặc định của Matplotlib (DejaVu Sans) và sẽ hiển
# thị thành ô vuông báo lỗi thiếu ký tự (missing-glyph). Vì vậy ta tận dụng
# chính công cụ mathtext của Matplotlib: bọc riêng biến trong $...$ sẽ khiến
# nó hiển thị in nghiêng (quy ước ký hiệu chuẩn cho biến số) bằng font có sẵn
# của Matplotlib, trong khi mọi ký tự khác — kể cả dấu nhân × — vẫn giữ nguyên.
_STANDALONE_X_RE = re.compile(r"(?<![A-Za-z_])x(?![A-Za-z0-9_])")


def italicize_x(text: str) -> str:
    """Bọc mọi biến 'x' đứng độc lập trong $x$ để hiển thị in nghiêng (mathtext).

    Chỉ dùng cho văn bản trong Matplotlib (tiêu đề, nhãn trục, chú giải, chú thích).
    Bỏ qua mọi chữ 'x' nằm trong một từ dài hơn (ví dụ "max", "next") — những
    trường hợp đó được giữ nguyên hoàn toàn.
    """
    return _STANDALONE_X_RE.sub(r"$x$", text)


# ---------------------------------------------------------------------------
# Hàm hỗ trợ nội bộ cho human_math
# ---------------------------------------------------------------------------

def _to_full_superscript(s: str) -> str:
    """Chuyển toàn bộ ký tự của một biểu thức mũ đã rút gọn thành chữ số trên
    (dùng bên trong một số mũ ghép đặt trong ngoặc, vì toàn bộ phần đó đã được
    "nâng lên", nên chữ cái/chữ số/toán tử đều chuyển thành chữ số trên)."""
    s = s.replace("^", "").replace("*", "")
    return "".join(to_superscript(ch) if (ch.isalnum() or ch in "-+().") else ch for ch in s)


def _exp_superscript(exponent: str) -> str:
    """Chuyển đối số của exp(…) thành dạng e^… gọn bằng ký tự Unicode."""
    e = exponent.strip().replace(" ", "").replace("**", "^")

    # Một chữ cái đơn: exp(x) → eˣ
    if re.fullmatch(r"[a-z]", e):
        return "e" + to_superscript(e)

    # Toàn bộ số mũ là một cụm trong ngoặc được nâng lên luỹ thừa,
    # ví dụ (x^2+1)^2  →  e⁽ˣ²⁺¹⁾²   (thường gặp khi lấy đạo hàm của erf/erfc/erfi)
    whole_group = re.fullmatch(r"\((.+)\)\^(-?\d+)", e)
    if whole_group:
        inner_sup = _to_full_superscript(whole_group.group(1))
        power_sup = to_superscript(whole_group.group(2))
        return "e" + "⁽" + inner_sup + "⁾" + power_sup

    # [dấu][hệ số]*chữ cái^số mũ  ví dụ -2*x^2 → ⁻²x²
    def _coeff_var_pow(m):
        sign  = "⁻" if m.group(1) == "-" else (to_superscript(m.group(1)) if m.group(1) else "")
        coeff = to_superscript(m.group(2)) if m.group(2) else ""
        var   = to_superscript(m.group(3))
        power = to_superscript(m.group(4))
        return sign + coeff + var + power

    e = re.sub(r"(-?)(\d*)\*?([a-z])\^-?(\d+)", _coeff_var_pow, e)

    # [dấu][hệ số]*chữ cái (không có số mũ)
    def _coeff_var(m):
        sign  = "⁻" if m.group(1) == "-" else (to_superscript(m.group(1)) if m.group(1) else "")
        coeff = to_superscript(m.group(2)) if m.group(2) else ""
        var   = to_superscript(m.group(3))
        return sign + coeff + var

    e = re.sub(r"(?<![⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺])(-?)(\d*)\*?([a-z])(?!\^)", _coeff_var, e)

    # Nếu số mũ quá phức tạp để chuyển gọn thành chữ số trên (ví dụ một tích
    # của nhiều cụm số hạng như x^2*(x-3)^2), tại đây nó vẫn còn dấu '*' hoặc
    # '^' thô. Khi đó quay về dạng e^(...) thông thường thay vì một hỗn hợp
    # nửa-chuyển-đổi vừa Unicode vừa ký hiệu gốc, khó đọc.
    if "*" in e or "^" in e:
        original = exponent.strip().replace(" ", "").replace("**", "^")
        return f"e^({original})"

    # Các chữ số / dấu / dấu câu còn lại
    def _sup_non_letter(s: str) -> str:
        return "".join(ch if ch.isalpha() else to_superscript(ch) for ch in s)

    parts = e.split("/")
    return "e" + "/".join(_sup_non_letter(p) for p in parts)


def _sympy_log_base(expr) -> str:
    """
    Duyệt qua cây biểu thức SymPy và chuyển các tỉ số log(x)/log(b)
    (cách SymPy lưu nội bộ log(x, b)) thành chuỗi "log(x, b)" để giai
    đoạn regex sau đó có thể định dạng thành log_b(x).
    """
    def _walk(e):
        if e.is_Mul:
            num_logs, den_logs, others = [], [], []
            for arg in e.args:
                if isinstance(arg, sp.log):
                    num_logs.append(arg.args[0])
                elif (arg.is_Pow
                      and isinstance(arg.base, sp.log)
                      and arg.exp == sp.Integer(-1)):
                    den_logs.append(arg.base.args[0])
                else:
                    others.append(arg)
            if len(num_logs) == 1 and len(den_logs) == 1:
                base_str = str(den_logs[0])
                arg_str  = _walk(num_logs[0])
                token = f"log({arg_str}, {base_str})"
                if others:
                    return f"{_walk(sp.Mul(*others))}*{token}"
                return token
        return str(e)

    return _walk(expr)


# ---------------------------------------------------------------------------
# Danh sách tên hàm (tên dài phải đứng trước tiền tố ngắn hơn)
# ---------------------------------------------------------------------------

_TRIG = [
    "sinh", "cosh", "tanh", "sech", "csch", "coth",
    "asinh", "acosh", "atanh",
    "asin", "acos", "atan",
    "sin", "cos", "tan", "sec", "csc", "cot",
]
_LOG_FUNCS = ["log10", "log2", "log", "ln"]
_SPECIAL = ["erfc", "erfi", "erf", "sinc", "gamma", "zeta", "Heaviside", "DiracDelta"]
_ALL_FUNCS = _TRIG + _LOG_FUNCS + _SPECIAL

# Bí danh hiển thị cho hàm lượng giác ngược và hàm đặc biệt
_FUNC_DISPLAY: dict[str, str] = {
    "asin":  "arcsin",  "acos":  "arccos",  "atan":  "arctan",
    "asinh": "arcsinh", "acosh": "arccosh", "atanh": "arctanh",
    "DiracDelta": "δ",
    "Heaviside":  "H",
    "gamma":      "Γ",
    "zeta":       "ζ",
}


# ---------------------------------------------------------------------------
# Hàm hỗ trợ cho các nút Derivative(...) / Subs(Derivative(...), ...) chưa tính
# ---------------------------------------------------------------------------
#
# SymPy giữ nguyên (chưa tính) kết quả của diff() đối với các hàm không có quy
# tắc đạo hàm ký hiệu (hiện chỉ có zeta trong ứng dụng này). Trường hợp đơn
# giản trông như Derivative(zeta(x), x); trường hợp có quy tắc chuỗi (ví dụ
# d/dx zeta(x**2)) trông như Subs(Derivative(zeta(_xi_1), _xi_1), _xi_1, x**2)
# — "đạo hàm của zeta, tính tại x**2". Một regex đơn thuần không thể trích an
# toàn giá trị thay thế ở cuối khi bản thân nó có thể chứa dấu ngoặc, hoặc khi
# nhiều số hạng như vậy xuất hiện cạnh nhau mà không có dấu phẩy ngăn cách
# (ví dụ được kết hợp qua dấu "+"), nên ta phân tích cân bằng dấu ngoặc một
# cách tường minh thay vì dùng regex.

_PRIME_MARKS: dict[int, str] = {1: "′", 2: "″", 3: "‴"}


def _match_parens(s: str, open_index: int) -> int:
    """Trả về chỉ số của dấu ')' khớp với dấu '(' tại s[open_index], hoặc -1."""
    depth = 0
    for i in range(open_index, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _split_top_level(s: str) -> list[str]:
    """Tách theo dấu phẩy không nằm lồng trong dấu ngoặc."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in s:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _render_named_derivative(func_name: str, order: int, arg: str) -> str:
    display_name = _FUNC_DISPLAY.get(func_name, func_name)
    mark = _PRIME_MARKS.get(order, to_superscript(f"({order})"))
    return f"{display_name}{mark}({arg.strip()})"


_DERIVATIVE_INNER_RE = re.compile(
    r"^Derivative\((\w+)\(_xi_\d+\),\s*(?:\(_xi_\d+,\s*(\d+)\)|_xi_\d+)\)$"
)


def _parse_subs_of_derivative(content: str) -> str | None:
    """Phân tích phần bên trong Subs(Derivative(f(_xi_N), ...), _xi_N, VALUE).

    ``content`` là toàn bộ phần giữa 'Subs(' bên ngoài và dấu ')' khớp với nó.
    Trả về chuỗi hiển thị dạng f′(VALUE), hoặc None nếu nội dung không khớp
    với mẫu này (trường hợp đó bên gọi sẽ giữ nguyên không thay đổi).
    """
    parts = _split_top_level(content)
    if len(parts) != 3:
        return None
    deriv_part, _var_part, value_part = (p.strip() for p in parts)
    m = _DERIVATIVE_INNER_RE.match(deriv_part)
    if not m:
        return None
    func_name = m.group(1)
    order = int(m.group(2)) if m.group(2) else 1
    return _render_named_derivative(func_name, order, value_part)


def _replace_subs_derivatives(text: str) -> str:
    """Tìm mọi lệnh gọi Subs(...) ở cấp cao nhất và thay các mẫu
    Subs(Derivative(...)) bằng ký hiệu f′(x) gọn gàng, giữ nguyên phần còn lại."""
    out: list[str] = []
    idx = 0
    while True:
        m = re.search(r"\bSubs\(", text[idx:])
        if not m:
            out.append(text[idx:])
            break
        start = idx + m.start()
        open_paren = idx + m.end() - 1
        close_paren = _match_parens(text, open_paren)
        if close_paren == -1:
            out.append(text[idx:])
            break
        content = text[open_paren + 1:close_paren]
        replacement = _parse_subs_of_derivative(content)
        out.append(text[idx:start])
        out.append(replacement if replacement is not None else text[start:close_paren + 1])
        idx = close_paren + 1
    return "".join(out)


def _wrap_sqrt_radicand(content: str) -> str:
    """Định dạng phần trong dấu căn √, thêm dấu ngoặc khi nội dung là một biểu
    thức ghép (để sqrt(9 - x**2) đọc thành √(9 - x²), thay vì dạng mơ hồ
    √9 - x² — trông giống "√9, trừ đi x²").

    Một biến hoặc số đơn (ví dụ "x", "9") hay một số hạng luỹ thừa đơn
    (ví dụ "x^2") không gây mơ hồ nên được giữ nguyên không ngoặc; dấu trừ đơn
    ở đầu một số hạng đơn giản khác cũng được giữ nguyên không ngoặc
    (ví dụ "-x" → √-x đã rõ ràng — chỉ có một số hạng).
    """
    body = content.strip()
    interior = body[1:] if body.startswith("-") else body
    if any(ch in interior for ch in "+-*/"):
        return f"√({body})"
    return f"√{body}"


# ---------------------------------------------------------------------------
# Hàm chính human_math
# ---------------------------------------------------------------------------

def human_math(expr) -> str:
    """
    Chuyển một biểu thức SymPy (hoặc chuỗi thường) thành văn bản Unicode
    dễ đọc, thân thiện với học sinh.

    Các phép chuyển đổi được hỗ trợ
    -------------------------
    Luỹ thừa        x**4       →  x⁴,   x**(-2)   →  x⁻²
    Hàm mũ          exp(x)     →  eˣ,   exp(2*x)  →  e²ˣ
    Luỹ thừa hàm lượng giác  sin(x)**2  →  sin²(x)
    Căn thức        sqrt(x)    →  √x,   cbrt(x)   →  ∛x
    Cơ số logarit   log(x, 2)  →  log₂(x)
    Giá trị tuyệt đối  Abs(x)  →  |x|
    Hàm lượng giác ngược  asin(x)    →  arcsin(x)
    Hàm đặc biệt    gamma(x)   →  Γ(x),  DiracDelta(x) → δ(x)
    """
    # 1. Chuẩn hoá bằng SymPy; chặn cơ số logarit trước khi gọi str()
    try:
        # Hàm nội bộ chuyển đổi đa thức của sp.cancel() sẽ tự động phân phối
        # exp(a+b) -> e^a * e^b bất cứ khi nào số mũ là một biểu thức ghép
        # (ví dụ exp((x**2+1)**2) -> E*exp(2*x**2)*exp(x**4)), khiến biểu thức
        # khó đọc hơn nhiều so với bản gốc. sp.simplify() vẫn rút gọn được các
        # thừa số hữu tỉ chung nhưng giữ nguyên exp().
        from sympy import exp as _exp_cls
        has_exp = bool(expr.atoms(_exp_cls)) if hasattr(expr, "atoms") else False
        expr = sp.simplify(expr) if has_exp else sp.cancel(expr)
        text = _sympy_log_base(expr)
    except Exception:
        text = str(expr)

    # 1b. Các nút Derivative(...) / Subs(Derivative(...)) chưa tính.
    # SymPy giữ nguyên kết quả diff() đối với các hàm không có quy tắc đạo hàm
    # ký hiệu (ví dụ zeta), nên diff(zeta(x), x) vẫn giữ dạng
    # Derivative(zeta(x), x), còn trường hợp có quy tắc chuỗi (ví dụ
    # d/dx zeta(x**2)) trở thành Subs(Derivative(zeta(_xi_1), _xi_1), _xi_1, x**2).
    # Cả hai được hiển thị dưới dạng ký hiệu gọn ζ′(x) / ζ′(x²) thay vì để lộ
    # cấu trúc nội bộ của SymPy cho người dùng.
    text = _replace_subs_derivatives(text)

    def _format_derivative(match: re.Match) -> str:
        func_name = match.group(1)
        arg = match.group(2).strip()
        order_str = match.group(3) if match.lastindex and match.lastindex >= 3 else None
        order = int(order_str) if order_str else 1
        return _render_named_derivative(func_name, order, arg)

    text = re.sub(
        r"\bDerivative\(([A-Za-z_]+)\(([^()]+)\),\s*\(x,\s*(\d+)\)\)",
        _format_derivative, text,
    )
    text = re.sub(
        r"\bDerivative\(([A-Za-z_]+)\(([^()]+)\),\s*x\)",
        _format_derivative, text,
    )
    # DiracDelta(x, n) là ký hiệu riêng của SymPy cho đạo hàm cấp n của
    # hàm delta (không đi qua lớp bọc Derivative(...)).
    text = re.sub(
        r"\bDiracDelta\(([^,()]+),\s*(\d+)\)",
        lambda m: f"δ{_PRIME_MARKS.get(int(m.group(2)), to_superscript(f'({m.group(2)})'))}({m.group(1).strip()})",
        text,
    )

    text = text.replace("**", "^")

    # 2. exp(…) → eˢᵘᵖ
    text = re.sub(r"\bexp\(((?:[^()]|\([^()]*\))+)\)", lambda m: _exp_superscript(m.group(1)), text)
    text = re.sub(r"\bE\^\(?([^()^]+)\)?", lambda m: _exp_superscript(m.group(1)), text)

    # 3. Căn thức
    text = re.sub(
        r"\broot\(([^,()]+),\s*(\d+)\)",
        lambda m: to_superscript(m.group(2)) + "√" + m.group(1).strip(), text,
    )
    text = re.sub(r"\bcbrt\(([^()]+)\)", lambda m: "∛" + m.group(1).strip(), text)
    text = re.sub(
        r"\bsqrt\(([^()]+)\)\^\(?(-?\d+)\)?",
        lambda m: _wrap_sqrt_radicand(m.group(1)) + to_superscript(m.group(2)), text,
    )
    text = re.sub(r"\bsqrt\(([^()]+)\)", lambda m: _wrap_sqrt_radicand(m.group(1)), text)

    # 4. Logarit có cơ số tường minh: log(x, b) → logᵦ(x)
    text = re.sub(
        r"\blog\(([^,()]+),\s*(\d+)\)",
        lambda m: "log" + to_subscript(m.group(2)) + "(" + m.group(1).strip() + ")", text,
    )
    text = re.sub(r"\blog2\(([^()]+)\)",  lambda m: "log₂(" + m.group(1).strip() + ")", text)
    text = re.sub(r"\blog10\(([^()]+)\)", lambda m: "log₁₀(" + m.group(1).strip() + ")", text)

    # 4b. polygamma(n, x) → ψ(x)  [n=0, digamma]  hoặc  ψ⁽ⁿ⁾(x)  [n>0]
    # Xuất hiện tự động khi SymPy lấy đạo hàm của gamma(x).
    text = re.sub(
        r"\bpolygamma\(0,\s*([^,()]+)\)",
        lambda m: f"ψ({m.group(1).strip()})", text,
    )
    text = re.sub(
        r"\bpolygamma\((\d+),\s*([^,()]+)\)",
        lambda m: f"ψ{to_superscript('(' + m.group(1) + ')')}({m.group(2).strip()})", text,
    )
    text = re.sub(r"\bloggamma\(([^()]+)\)", lambda m: f"lnΓ({m.group(1).strip()})", text)

    # 5. f(x)^n → fⁿ(x)  hoặc  1/f|n|(x) khi số mũ âm
    for func in _ALL_FUNCS:
        display = _FUNC_DISPLAY.get(func, func)
        text = re.sub(
            rf"\b{func}\(([^()]+)\)\^\(?(-?\d+)\)?",
            lambda m, d=display: (
                f"1/{d}{to_superscript(abs(int(m.group(2))))}"
                f"({m.group(1).strip()})"
                if int(m.group(2)) < 0
                else f"{d}{to_superscript(m.group(2))}({m.group(1).strip()})"
            ),
            text,
        )

    # 6. Đổi tên hàm sang dạng hiển thị
    for orig, pretty in _FUNC_DISPLAY.items():
        text = re.sub(rf"\b{re.escape(orig)}\b", pretty, text)

    # 7. Luỹ thừa của biến: x^n, y^n, …
    # LƯU Ý: không dùng \(? … \)? ở đây — sẽ ăn mất dấu ngoặc đóng thuộc về
    # hàm bao ngoài như cos(x^2).
    text = re.sub(r"\bx\^(-?\d+)", lambda m: "x" + to_superscript(m.group(1)), text)
    text = re.sub(r"\b([a-wyzA-Z])\^(-?\d+)",
                  lambda m: m.group(1) + to_superscript(m.group(2)), text)

    # 8. Giá trị tuyệt đối, hàm trần, hàm sàn
    text = re.sub(r"\bAbs\(([^()]+)\)",     lambda m: f"|{m.group(1).strip()}|", text)
    text = re.sub(r"\bceiling\(([^()]+)\)", lambda m: f"⌈{m.group(1).strip()}⌉", text)
    text = re.sub(r"\bfloor\(([^()]+)\)",   lambda m: f"⌊{m.group(1).strip()}⌋", text)

    # 9. Giai thừa, hàm số phức, Max/Min
    text = re.sub(r"\bfactorial\(([^()]+)\)", lambda m: f"{m.group(1).strip()}!", text)
    text = re.sub(r"\bre\(([^()]+)\)",   lambda m: f"Re({m.group(1).strip()})", text)
    text = re.sub(r"\bim\(([^()]+)\)",   lambda m: f"Im({m.group(1).strip()})", text)
    text = re.sub(r"\bconjugate\(([^()]+)\)",
                  lambda m: f"{m.group(1).strip()}\u0305", text)
    text = re.sub(r"\bsign\(([^()]+)\)", lambda m: f"sgn({m.group(1).strip()})", text)
    text = re.sub(r"\bMax\(", "max(", text)
    text = re.sub(r"\bMin\(", "min(", text)

    # 10. Dọn dẹp phép nhân
    text = text.replace("*", " × ")

    # Phép nhân ngầm định: số × chữ cái / hàm / e / √
    text = re.sub(r"(\d) × ([a-zA-Z])", r"\1\2", text)
    func_pattern = "|".join(re.escape(_FUNC_DISPLAY.get(f, f)) for f in _ALL_FUNCS)
    text = re.sub(rf"(\d) × ({func_pattern})\b", r"\1\2", text)
    text = re.sub(r"\) × (e[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ˣ])", r")\1", text)
    text = re.sub(r"([\d⁰¹²³⁴⁵⁶⁷⁸⁹]) × e([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ˣ])", r"\1e\2", text)
    text = re.sub(r"(\d) × e\b", r"\1e", text)
    text = re.sub(r"(\d) × √", r"\1√", text)
    text = re.sub(r"([a-zA-Z⁰¹²³⁴⁵⁶⁷⁸⁹]) × (e[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ˣ])", r"\1\2", text)

    # 10b. Hằng số Hy Lạp / hằng số toán học
    text = re.sub(r"\bpi\b", "π", text)
    # Số e của Euler đứng riêng lẻ (không nằm trong ký hiệu eˣ)
    text = re.sub(r"\bE\b(?![⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ˣ])", "e", text)

    # 11. Dọn dẹp dấu
    text = text.replace("+ -", "- ")
    text = text.replace("- -", "+ ")
    text = text.replace(" × -", " - ")
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Backend tính số cho các hàm đặc biệt (NumPy đơn thuần không hỗ trợ các hàm này)
# ---------------------------------------------------------------------------
#
# lambdify(..., modules=["numpy"]) sẽ lỗi *khi được gọi* (không phải lúc gọi
# lambdify) đối với gamma, zeta, erf, erfi, sinc, Heaviside, DiracDelta và
# polygamma (hàm mà SymPy tự động sinh ra khi lấy đạo hàm của gamma(x)), vì
# không hàm nào trong số này tồn tại trong không gian tên (namespace) của
# numpy. Đây chính là nguyên nhân gây ra lỗi mà người dùng gặp phải mỗi khi
# vẽ đồ thị / tìm nghiệm liên quan đến một hàm đặc biệt. Thay vào đó, ta cung
# cấp các cài đặt tường minh, có vector hoá (vectorised).

def _heaviside_np(value, at_zero=0.5):
    # Heaviside(x, h0) của SymPy nhận một đối số thứ hai tuỳ chọn quy định
    # giá trị của nó chính xác tại x = 0 (mặc định là 1/2).
    return np.heaviside(value, at_zero)


def _diracdelta_np(value, order=0):
    # DiracDelta(x, n) là đạo hàm suy rộng cấp n của hàm delta. Là một hàm
    # suy rộng (distribution), nó bằng 0 ở mọi nơi trừ tại x = 0 (nơi nó
    # không phải một giá trị hữu hạn thông thường), nên với mục đích vẽ đồ
    # thị / tính số, mọi cấp đều được tính là 0 hầu như ở khắp mọi nơi.
    arr = np.asarray(value, dtype=float)
    return np.zeros_like(arr)


def _sinc_np(value):
    # sinc(x) của SymPy = sin(x)/x (không chuẩn hoá). np.sinc của NumPy là
    # dạng *đã chuẩn hoá* sin(pi x)/(pi x), nên không thể dùng trực tiếp.
    arr = np.asarray(value, dtype=float)
    with np.errstate(all="ignore"):
        result = np.sin(arr) / np.where(arr == 0, 1.0, arr)
    return np.where(np.abs(arr) < 1e-12, 1.0, result)


def _zeta_np(value):
    if _sc is None:
        return np.full_like(np.asarray(value, dtype=float), np.nan)
    arr = np.asarray(value, dtype=float)
    with np.errstate(all="ignore"):
        # zeta(x) một đối số của SymPy là hàm zeta Riemann, tương đương với
        # hàm zeta Hurwitz khi q = 1.
        return _sc.zeta(arr, 1)


def _polygamma_np(order, value):
    if _sc is None:
        return np.full_like(np.asarray(value, dtype=float), np.nan)
    return _sc.polygamma(int(order), value)


_SPECIAL_NUMERIC_MAP: dict[str, object] = {
    "sinc":       _sinc_np,
    "Heaviside":  _heaviside_np,
    "DiracDelta": _diracdelta_np,
    "zeta":       _zeta_np,
    "polygamma":  _polygamma_np,
}
if _sc is not None:
    _SPECIAL_NUMERIC_MAP.update({
        "erf":      _sc.erf,
        "erfc":     _sc.erfc,
        "erfi":     _sc.erfi,
        "gamma":    _sc.gamma,
        "loggamma": _sc.gammaln,
    })

# Được truyền thẳng vào tham số `modules=` của sympy.lambdify. Các hàm đặc
# biệt tuỳ chỉnh được thử trước, sau đó mới đến NumPy thông thường cho phần còn lại.
LAMBDIFY_MODULES = [_SPECIAL_NUMERIC_MAP, "numpy"]


def _fd_numeric(base_numeric_func, order: int):
    """Tạo một đạo hàm số học kiểu sai phân hữu hạn (finite-difference) từ
    một hàm tính số cơ sở.

    Dùng làm phương án dự phòng khi SymPy không có quy tắc đạo hàm ký hiệu
    cho một hàm đặc biệt (ví dụ zeta), khi đó kết quả vẫn ở dạng nút
    Derivative(...) chưa tính mà lambdify thông thường không thể chuyển
    thành mã thực thi được.
    """
    def _fd(value):
        arr = np.asarray(value, dtype=float)
        h = 1e-4
        with np.errstate(all="ignore"):
            if order <= 1:
                return (base_numeric_func(arr + h) - base_numeric_func(arr - h)) / (2 * h)
            if order == 2:
                return (
                    base_numeric_func(arr + h) - 2 * base_numeric_func(arr) + base_numeric_func(arr - h)
                ) / (h ** 2)
            # Cấp cao hơn: sai phân trung tâm lặp lại (không mượt về mặt số
            # học nhưng giúp ứng dụng không bị crash; hiếm khi được yêu cầu
            # trong thực tế).
            def _nth(v, n):
                if n == 0:
                    return base_numeric_func(v)
                return (_nth(v + h, n - 1) - _nth(v - h, n - 1)) / (2 * h)
            return _nth(arr, order)
    return _fd


def safe_lambdify(x, expr):
    """lambdify() một biểu thức có hỗ trợ tính số cho các hàm đặc biệt.

    Dùng hàm này ở mọi nơi thay vì gọi trực tiếp sympy.lambdify với
    modules=["numpy"], để gamma(x), zeta(x), erf(x), erfi(x), sinc(x),
    Heaviside(x), DiracDelta(x) và polygamma(...) (xuất hiện khi lấy đạo hàm
    của gamma) đều được tính đúng.

    Một số hàm đặc biệt (đáng chú ý là zeta) không có quy tắc đạo hàm ký hiệu
    trong SymPy, nên diff() để lại một nút Derivative(...) chưa tính. Những
    nút này được thay bằng phương án dự phòng sai phân hữu hạn tại đây để
    việc tính toán vẫn thành công thay vì báo lỗi khi gọi hàm.
    """
    from sympy import Derivative, Function, lambdify

    working_expr = expr
    extra_map: dict[str, object] = {}
    for i, deriv in enumerate(expr.atoms(Derivative)):
        base = deriv.expr
        func_name = getattr(getattr(base, "func", None), "__name__", None)
        base_numeric = _SPECIAL_NUMERIC_MAP.get(func_name)
        if base_numeric is None:
            continue
        order = int(getattr(deriv, "derivative_count", len(deriv.variables)))
        placeholder_name = f"_fd_{func_name}_{order}_{i}"
        placeholder = Function(placeholder_name)(x)
        extra_map[placeholder_name] = _fd_numeric(base_numeric, order)
        working_expr = working_expr.xreplace({deriv: placeholder})

    modules = [extra_map, *LAMBDIFY_MODULES] if extra_map else LAMBDIFY_MODULES
    raw_func = lambdify(x, working_expr, modules=modules)

    # Các hàm đã lambdify dựa trên NumPy có thể hợp lệ gặp phải chia cho 0,
    # logarit không hợp lệ, tràn số, hoặc các giá trị không xác định khác khi
    # chương trình lấy mẫu đồ thị gần một điểm gián đoạn. Những điểm này được
    # xử lý sau đó bởi safe_eval(), hàm sẽ chuyển các giá trị không hữu hạn
    # thành NaN. Ẩn cảnh báo RuntimeWarning cấp thấp tại đây để học sinh nhìn
    # thấy phần giải thích toán học hữu ích thay vì một cảnh báo mã nguồn.
    def warning_safe_func(values):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with np.errstate(all="ignore"):
                return raw_func(values)

    return warning_safe_func


# ---------------------------------------------------------------------------
# Tính toán số học an toàn
# ---------------------------------------------------------------------------

def safe_eval(func, x_values: np.ndarray) -> np.ndarray:
    """Tính giá trị của một hàm đã lambdify một cách an toàn, thay các giá
    trị không hữu hạn bằng NaN.

    Đồng thời cắt bớt các đỉnh nhọn cực đoan (ví dụ gần tiệm cận đứng) để
    trục y của đồ thị luôn hợp lý.
    """
    with np.errstate(all="ignore"):
        y_values = func(x_values)
    if np.isscalar(y_values):
        y_values = np.full_like(x_values, float(y_values), dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    y_values = np.where(np.isfinite(y_values), y_values, np.nan)
    finite = np.isfinite(y_values)
    if finite.sum() > 2:
        median_abs = np.nanmedian(np.abs(y_values))
        if median_abs > 0:
            spike_threshold = max(median_abs * 100, 1e4)
            jumps = np.abs(np.diff(y_values, prepend=y_values[0]))
            y_values[jumps > spike_threshold] = np.nan
    return y_values


# ---------------------------------------------------------------------------
# Hàm hỗ trợ nhập liệu
# ---------------------------------------------------------------------------

def ask_int(prompt: str, default: int, minimum: int, maximum: int) -> int:
    """Hỏi người dùng một số nguyên, có giá trị mặc định và kiểm tra khoảng hợp lệ."""
    while True:
        raw = input(f"{C_GREEN}{prompt} [{default}]: {C_RESET}").strip() or str(default)
        try:
            value = int(raw)
            if minimum <= value <= maximum:
                return value
        except ValueError:
            pass
        print(f"{C_YELLOW}Vui lòng nhập một số nguyên trong khoảng từ {minimum} đến {maximum}.{C_RESET}")


def ask_float(prompt: str, default: float) -> float:
    """Hỏi người dùng một số thực, có giá trị mặc định."""
    while True:
        raw = input(f"{C_GREEN}{prompt} [{default}]: {C_RESET}").strip() or str(default)
        try:
            return float(raw)
        except ValueError:
            print(f"{C_YELLOW}Vui lòng nhập một số hợp lệ (ví dụ: -6, 0, 3.5).{C_RESET}")


def ask_yes_no(prompt: str, default: bool = False) -> bool:
    """Hỏi một câu hỏi có/không và trả về giá trị boolean."""
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        raw = input(f"{C_GREEN}{prompt} {hint}: {C_RESET}").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes", "c", "co", "có"}:
            return True
        if raw in {"n", "no", "k", "khong", "không"}:
            return False
        print(f"{C_YELLOW}Vui lòng nhập y (có) hoặc n (không).{C_RESET}")
