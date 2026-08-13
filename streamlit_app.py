from __future__ import annotations

from io import BytesIO
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp

from integral_engine import (
    area_education_lines,
    area_working_lines,
    compute_integrals,
    constant_suffix,
    definite_integral,
    first_integral_working,
    geometric_area,
    integral_label,
    parse_function,
    readable_integral,
    special_function_notes_for_expr,
)
from integral_input_guide import example_functions, input_guide_rows, symbol_guide_rows
from integral_point_analysis import find_special_points_of_antiderivative
from utils import human_math, safe_eval, safe_lambdify

st.set_page_config(page_title="Công cụ Phân tích Tích phân Chuyên nghiệp", page_icon="∫", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
.hero-title {font-size: 2.2rem; font-weight: 750; margin-bottom: .15rem;}
.hero-subtitle {font-size: 1.05rem; color: #5f6b7a; margin-bottom: 1rem;}
.result-box {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 1rem; margin: .4rem 0 1rem;}
.step-box {border-left: 4px solid #6c5ce7; background: rgba(108,92,231,.06); padding: .8rem 1rem; border-radius: 8px; white-space: pre-wrap;}
.small-note {color: #667085; font-size: .92rem;}
</style>
""", unsafe_allow_html=True)

banner = Path(__file__).parent / "assets" / "integration_banner.png"
if banner.exists():
    st.image(str(banner), use_container_width=True)

st.markdown('<div class="hero-title">∫ Công cụ Phân tích Tích phân Chuyên nghiệp</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Khám phá nguyên hàm, tích phân xác định, diện tích có dấu, diện tích hình học, và cách hàm nguyên hàm biến thiên.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Thiết lập phân tích")
    function_text = st.text_input("Nhập f(x)", value="x**3 - 3*x", help="Dùng * cho phép nhân và ** cho luỹ thừa.")
    order = st.slider("Bậc nguyên hàm lặp", 1, 3, 1)
    st.subheader("Khoảng của đồ thị")
    c1, c2 = st.columns(2)
    with c1:
        x_min = st.number_input("x nhỏ nhất", value=-6.0, step=0.5)
    with c2:
        x_max = st.number_input("x lớn nhất", value=6.0, step=0.5)

    calculate_area = st.checkbox("Tính tích phân xác định", value=True)
    a, b = -2.0, 2.0
    if calculate_area:
        c3, c4 = st.columns(2)
        with c3:
            a = st.number_input("Cận dưới a", value=-2.0, step=0.5)
        with c4:
            b = st.number_input("Cận trên b", value=2.0, step=0.5)

    show_working = st.checkbox("Hiển thị lời giải chi tiết", value=True)
    show_special_points = st.checkbox("Hiển thị điểm đặc biệt của F(x)", value=True)
    analyse_clicked = st.button("Phân tích tích phân", type="primary", use_container_width=True)

    st.divider()
    with st.expander("Hướng dẫn nhập liệu"):
        st.dataframe(pd.DataFrame(input_guide_rows()), hide_index=True, use_container_width=True)
    with st.expander("Ký hiệu và hàm số"):
        st.dataframe(pd.DataFrame(symbol_guide_rows()), hide_index=True, use_container_width=True)
    with st.expander("Ví dụ để thử"):
        for item in example_functions():
            expr = item.get("Enter as", item.get("example", ""))
            meaning = item.get("Meaning", item.get("meaning", ""))
            st.code(expr)
            if meaning:
                st.caption(meaning)

if not analyse_clicked:
    st.info("Nhập một hàm số và chọn **Phân tích tích phân**. Ứng dụng chấp nhận các dạng như `3x^2`, `sin(x)`, `x*sin(x)`, và `exp(-x**2)`.")
    st.stop()

if x_min >= x_max:
    st.error("Giới hạn trái của đồ thị phải nhỏ hơn giới hạn phải.")
    st.stop()
if calculate_area and a >= b:
    st.error("Cận dưới của tích phân phải nhỏ hơn cận trên.")
    st.stop()

x = sp.symbols("x", real=True)
expr = parse_function(function_text, x)
if expr is None:
    st.error("Không thể hiểu được hàm số này. Hãy kiểm tra hướng dẫn nhập liệu và thử lại.")
    st.stop()

start = time.perf_counter()
try:
    integrals = compute_integrals(expr, x, order)
    critical_points, inflection_points = find_special_points_of_antiderivative(
        expr, integrals[1], x, float(x_min), float(x_max)
    )
    signed_area = definite_integral(expr, x, float(a), float(b)) if calculate_area else None
    geom_area = geometric_area(expr, x, float(a), float(b)) if calculate_area else None
except Exception as exc:
    st.exception(exc)
    st.stop()
elapsed = time.perf_counter() - start

st.subheader("Hàm số và nguyên hàm")
st.latex(rf"f(x) = {sp.latex(expr)}")
notes = special_function_notes_for_expr(expr)
for note in notes:
    st.info(note)

cols = st.columns(order)
for n in range(1, order + 1):
    result = readable_integral(integrals[n], n)
    with cols[n - 1]:
        st.markdown(f"**{integral_label(n)}**")
        st.latex(rf"{sp.latex(result)}")
        st.caption(constant_suffix(n))

if calculate_area:
    st.subheader("Tích phân xác định và diện tích")
    m1, m2, m3 = st.columns(3)
    m1.metric("Khoảng", f"[{a:g}, {b:g}]")
    m2.metric("Diện tích có dấu", "Không hữu hạn" if signed_area is None else f"{signed_area:.6f}")
    m3.metric("Diện tích hình học", "Không hữu hạn" if geom_area is None else f"{geom_area:.6f}")
    st.caption("Diện tích có dấu tính các vùng dưới trục hoành là âm. Diện tích hình học cộng giá trị tuyệt đối của mọi vùng.")

left, right = st.columns([1.35, 1])
with left:
    st.subheader("Đồ thị")
    xv = np.linspace(float(x_min), float(x_max), 1800)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    curves = [(expr, "f(x)", 2.5, "-")]
    for n in range(1, order + 1):
        curves.append((integrals[n], integral_label(n), 2.0 if n == 1 else 1.7, "-" if n == 1 else "--"))
    for sym_expr, label, width, style in curves:
        try:
            yv = safe_eval(safe_lambdify(x, sym_expr), xv)
            yv = np.where(np.abs(yv) > 1e4, np.nan, yv)
            ax.plot(xv, yv, linewidth=width, linestyle=style, label=label)
        except Exception:
            pass
    if calculate_area:
        shade_x = np.linspace(max(float(a), float(x_min)), min(float(b), float(x_max)), 900)
        if len(shade_x) > 1 and shade_x[0] < shade_x[-1]:
            try:
                shade_y = safe_eval(safe_lambdify(x, expr), shade_x)
                shade_y = np.where(np.abs(shade_y) > 1e4, np.nan, shade_y)
                ax.fill_between(shade_x, 0, shade_y, alpha=.25, label="Vùng diện tích có dấu")
            except Exception:
                pass
    if show_special_points:
        for px, py, kind in critical_points:
            ax.scatter([px], [py], s=55, zorder=5)
            ax.annotate(f"{kind}\nx={px:.3g}", (px, py), xytext=(7, 8), textcoords="offset points", fontsize=8)
        for px, py in inflection_points:
            ax.scatter([px], [py], s=55, marker="D", zorder=5)
            ax.annotate(f"Điểm uốn\nx={px:.3g}", (px, py), xytext=(7, -22), textcoords="offset points", fontsize=8)
    ax.axhline(0, linewidth=1)
    ax.axvline(0, linewidth=1)
    ax.set_xlim(float(x_min), float(x_max))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Đồ thị hàm số và các nguyên hàm: f(x) = {human_math(expr)}")
    ax.grid(True, alpha=.25)
    ax.legend(loc="best")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=180, bbox_inches="tight")
    image_buffer.seek(0)
    st.download_button("Tải đồ thị dưới dạng PNG", image_buffer, "integral_analysis.png", "image/png", use_container_width=True)
    plt.close(fig)

with right:
    st.subheader("Điểm đặc biệt của F(x)")
    if critical_points:
        rows = [{"Loại": kind, "x": round(px, 6), "F(x)": round(py, 6)} for px, py, kind in critical_points]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.write("Không tìm thấy cực trị hay điểm dừng nào trong khoảng đã chọn.")
    if inflection_points:
        rows = [{"Loại": "Điểm uốn", "x": round(px, 6), "F(x)": round(py, 6)} for px, py in inflection_points]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.write("Không tìm thấy điểm uốn nào trong khoảng đã chọn.")
    st.markdown(r"""
**Cách tìm các điểm này**

Vì \(F'(x)=f(x)\):

- cực trị của \(F\) xuất hiện tại nơi \(f(x)=0\) và đổi dấu;
- điểm uốn của \(F\) xuất hiện tại nơi \(f'(x)=0\) và đổi dấu.
""")

if show_working:
    st.subheader("Lời giải từng bước")
    with st.expander("Lời giải nguyên hàm", expanded=True):
        lines = first_integral_working(expr, integrals[1], x)
        st.markdown('<div class="step-box">' + "\n".join(lines).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") + '</div>', unsafe_allow_html=True)
    if calculate_area:
        with st.expander("Lời giải diện tích có dấu và diện tích hình học", expanded=True):
            lines = area_working_lines(expr, x, float(a), float(b))
            st.markdown('<div class="step-box">' + "\n".join(lines).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") + '</div>', unsafe_allow_html=True)
        with st.expander("Giải thích mang tính giáo dục"):
            for line in area_education_lines(expr, x, float(a), float(b)):
                st.write(line)

st.success(f"Đã hoàn thành phân tích trong {elapsed:.4f} giây.")
