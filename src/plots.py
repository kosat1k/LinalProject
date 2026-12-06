"""
plots.py — визуализация.

Matplotlib используется только для рисования. Вся геометрия (нормали,
отражения, пересечения) считается нашими функциями из vectors.py и
geometry.py.

Запуск:  python src/plots.py
Результат: results/figures/*.png
"""

import json
import os
from math import sqrt, sin, cos, tan, radians, degrees, pi, exp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from vectors import add, sub, scale, dot, cross, norm, normalize, dist, reflect
import geometry as g
import experiments as E

OUT = os.path.join(E.ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

# --- единая палитра (проверена на различимость при дальтонизме) -------------
BLUE, ORANGE, TEAL, PURPLE, CRIMSON = "#2563eb", "#ea580c", "#0d9488", "#7c3aed", "#be123c"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})

F, D, R = E.F_LEN, E.D_AP, E.R_AP
LAM = E.LAMBDA


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("  сохранено:", os.path.relpath(path, E.ROOT))


# ---------------------------------------------- 1. отражение в сечении (2D) --
def fig1_reflection_2d():
    fig, ax = plt.subplots(figsize=(8, 6))
    xs = [(-R + 2 * R * i / 400) for i in range(401)]
    ax.plot(xs, [g.surface_z(x, 0, F) for x in xs], color=INK, lw=2.5,
            label="зеркало  z = x²/(4f)", zorder=3)
    ax.axhline(-F, color=MUTED, ls="--", lw=1.5)
    ax.text(-1.45, -F + 0.05, "директриса  z = −f", color=MUTED, fontsize=10)
    ax.plot([0], [F], "o", color=CRIMSON, ms=11, zorder=6)
    ax.text(0.05, F + 0.05, "F (0, f)", color=CRIMSON, fontweight="bold")

    z_top = 1.35
    for k, x0 in enumerate([-1.1, -0.8, -0.5, -0.2, 0.2, 0.5, 0.8, 1.1]):
        tr = g.trace_ray((x0, 0.0, 3.0), (0.0, 0.0, -1.0), F, R)
        M = tr["M"]
        ax.plot([x0, x0], [z_top, M[2]], color=BLUE, lw=1.6,
                label="падающий фронт" if k == 0 else None, zorder=2)
        ax.annotate("", xy=(x0, M[2] + 0.25), xytext=(x0, M[2] + 0.55),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))
        ax.plot([M[0], 0.0], [M[2], F], color=ORANGE, lw=1.6,
                label="отражённый луч" if k == 0 else None, zorder=4)

    # выделенный луч: нормаль и равенство |MF| = расстоянию до директрисы
    x0 = 0.95
    tr = g.trace_ray((x0, 0.0, 3.0), (0.0, 0.0, -1.0), F, R)
    M = tr["M"]
    nh = normalize((tr["n"][0], tr["n"][2]))
    ax.annotate("", xy=(M[0] + 0.42 * nh[0], M[2] + 0.42 * nh[1]), xytext=(M[0], M[2]),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.4))
    ax.text(M[0] + 0.45 * nh[0] + 0.03, M[2] + 0.42 * nh[1], "n = τₓ × τᵧ",
            color=TEAL, fontweight="bold", ha="left", va="center")
    ax.plot([M[0], M[0]], [M[2], -F], color=PURPLE, lw=1.8, ls=":")
    ax.text(M[0] + 0.06, (M[2] - F) / 2, "|MP| = z + f", color=PURPLE, fontsize=10)
    ax.text(M[0] / 2 + 0.02, (M[2] + F) / 2 - 0.16, "|MF| = z + f", color=PURPLE,
            fontsize=10, ha="center")
    ax.plot([M[0]], [M[2]], "o", color=INK, ms=7, zorder=7)
    ax.text(M[0] + 0.05, M[2] - 0.11, "M", fontweight="bold")
    ax.plot([M[0]], [-F], "o", color=PURPLE, ms=6, zorder=7)
    ax.text(M[0] + 0.06, -F + 0.05, "P", color=PURPLE, fontweight="bold")

    ax.set_xlim(-1.5, 1.85)
    ax.set_ylim(-1.15, z_top)
    ax.set_aspect("equal")
    ax.set_xlabel("x, м")
    ax.set_ylabel("z, м")
    ax.set_title("Фокусирующее свойство параболы: все лучи сходятся в F")
    ax.grid(True, lw=0.6)
    ax.legend(loc="upper left", frameon=False, ncol=1, fontsize=10)
    save(fig, "fig1_reflection_2d.png")


# ------------------------------------------------ 2. нормаль как a × b (3D) --
def fig2_normal_3d():
    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    n = 46
    X, Y, Z = [], [], []
    for i in range(n):
        rowx, rowy, rowz = [], [], []
        for j in range(n):
            x = -R + 2 * R * i / (n - 1)
            y = -R + 2 * R * j / (n - 1)
            if x * x + y * y > R * R:
                x, y = x * R / sqrt(x * x + y * y + 1e-12), y * R / sqrt(x * x + y * y + 1e-12)
            rowx.append(x); rowy.append(y); rowz.append(g.surface_z(x, y, F))
        X.append(rowx); Y.append(rowy); Z.append(rowz)
    ax.plot_surface(
        __import__("numpy").array(X), __import__("numpy").array(Y),
        __import__("numpy").array(Z), color=BLUE, alpha=0.25,
        linewidth=0, antialiased=True, rstride=2, cstride=2)

    ax.scatter([0], [0], [F], color=CRIMSON, s=70, depthshade=False)
    ax.text(0.05, 0.05, F + 0.07, "F", color=CRIMSON, fontweight="bold")

    for (x0, y0) in [(-0.9, -0.5), (0.7, 0.8), (0.0, -1.05)]:
        tr = g.trace_ray((x0, y0, 2.2), (0.0, 0.0, -1.0), F, R)
        M = tr["M"]
        ax.plot([x0, x0], [y0, y0], [1.25, M[2]], color=BLUE, lw=1.8)
        ax.plot([M[0], 0], [M[1], 0], [M[2], F], color=ORANGE, lw=1.8)

    # касательные и нормаль в одной точке
    x0, y0 = -0.9, -0.5
    M = g.surface_point(x0, y0, F)
    tx, ty = g.tangents(x0, y0, F)
    nh = normalize(g.normal(x0, y0, F))
    for v, col, lab in ((tx, TEAL, "τₓ"), (ty, PURPLE, "τᵧ")):
        vv = scale(normalize(v), 0.5)
        ax.quiver(M[0], M[1], M[2], vv[0], vv[1], vv[2], color=col, lw=2.2, arrow_length_ratio=0.2)
        ax.text(M[0] + vv[0], M[1] + vv[1], M[2] + vv[2], lab, color=col, fontweight="bold")
    nn = scale(nh, 0.55)
    ax.quiver(M[0], M[1], M[2], nn[0], nn[1], nn[2], color=CRIMSON, lw=2.6, arrow_length_ratio=0.2)
    ax.text(M[0] + 1.25 * nn[0], M[1] + 1.25 * nn[1], M[2] + 1.25 * nn[2], "n = τₓ × τᵧ",
            color=CRIMSON, fontweight="bold", ha="right")

    ax.set_xlabel("x, м"); ax.set_ylabel("y, м"); ax.set_zlabel("z, м")
    ax.set_title("Параболоид вращения:\nнормаль как векторное произведение", pad=0)
    ax.view_init(elev=20, azim=-50)
    ax.set_box_aspect((1, 1, 0.75))
    save(fig, "fig2_normal_3d.png")


# ------------------------------------------------- 3. равенство длин путей --
def fig3_path_length():
    F3 = g.focus(F)
    xs, paths = [], []
    for i in range(121):
        x = -R + 2 * R * i / 120
        M = g.surface_point(x, 0.0, F)
        xs.append(x)
        paths.append(dist((x, 0.0, 3.0), M) + dist(M, F3))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(xs, [(p - (3.0 + F)) * 1e15 for p in paths], "o", color=BLUE, ms=3.5)
    ax.axhline(0, color=MUTED, lw=1, ls="--")
    ax.axhspan(-0.87, 0.87, color=TEAL, alpha=0.12)
    ax.text(-1.15, 0.63, "полоса машинной точности  ±ε·L ≈ ±0.9·10⁻¹⁵ м",
            color=TEAL, fontsize=10)
    ax.set_xlabel("координата луча в апертуре x, м")
    ax.set_ylabel("отклонение пути, ×10⁻¹⁵ м")
    ax.set_title(f"Таутохронность: длина пути = {3.0+F:.1f} м для всех лучей\n"
                 f"Отклонения — только округление double, не геометрия")
    ax.grid(True, lw=0.6)
    save(fig, "fig3_path_length.png")


# ------------------------------------------------------- 4. пятна рассеяния --
def fig4_spots():
    tilts = [0.0, 0.5, 1.0, 2.0]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.4))
    for ax, a in zip(axes.ravel(), tilts):
        hits, rms, c = E.spot_for_tilt(a, n=31)
        ax.scatter([h[0] * 1000 for h in hits], [h[1] * 1000 for h in hits],
                   s=9, color=BLUE, alpha=0.75, edgecolors="none")
        ax.plot([0], [0], "+", color=CRIMSON, ms=14, mew=2.2)
        ax.add_patch(Circle((c[0] * 1000, c[1] * 1000), rms * 1000,
                            fill=False, color=ORANGE, lw=1.8, ls="--"))
        ax.set_xlim(-95, 95); ax.set_ylim(-95, 95)
        ax.set_aspect("equal"); ax.grid(True, lw=0.6)
        ax.set_title(f"наклон α = {a}°   RMS = {rms*1000:.2f} мм", fontsize=11)
        if a == 0.0:
            ax.annotate("все 709 лучей попали\nв одну точку — фокус\n(RMS ~ 10⁻¹⁶ м)",
                        xy=(0, 0), xytext=(-70, 45), fontsize=10, color=CRIMSON,
                        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.4))
        ax.set_xlabel("x, мм"); ax.set_ylabel("y, мм")
    fig.suptitle("Пятно в фокальной плоскости z = f: расфокусировка при наклоне пучка",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig4_spots.png")


# ----------------------------------------------- 5. RMS пятна от наклона --
def fig5_rms_vs_tilt():
    data = E.exp3_tilt()
    a = [r["tilt_deg"] for r in data["table"]]
    y = [r["rms_spot_radius_mm"] for r in data["table"]]
    sh = [r["paraxial_shift_mm"] for r in data["table"]]
    ctr = [r["spot_center_x_mm"] for r in data["table"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.plot(a, y, "o-", color=BLUE, lw=2.2, ms=7)
    ax1.axvline(data["beamwidth_hpbw_deg"] / 2, color=CRIMSON, ls="--", lw=1.6)
    ax1.text(data["beamwidth_hpbw_deg"] / 2 + 0.05, max(y) * 0.5,
             "половина ширины\nлуча HPBW/2", color=CRIMSON, fontsize=10)
    ax1.set_xlabel("угол наклона пучка α, град")
    ax1.set_ylabel("RMS радиус пятна, мм")
    ax1.set_title("Размытие пятна")
    ax1.grid(True, lw=0.6)

    ax2.plot(a, ctr, "o-", color=ORANGE, lw=2.2, ms=7, label="центроид (расчёт)")
    ax2.plot(a, sh, "s--", color=TEAL, lw=2.0, ms=6, label="параксиально  f·tg α")
    ax2.set_xlabel("угол наклона пучка α, град")
    ax2.set_ylabel("смещение вдоль x, мм")
    ax2.set_title("Уход фокуса в сторону")
    ax2.grid(True, lw=0.6)
    ax2.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, "fig5_rms_vs_tilt.png")


# ------------------------------------------- 6. ошибка наклона поверхности --
def fig6_slope_error():
    data = E.exp4_slope_error()
    x = [r["slope_error_mrad"] for r in data]
    y = [r["rms_spot_radius_mm"] for r in data]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(x, y, "o-", color=TEAL, lw=2.2, ms=7)
    ax.set_xlabel("СКО ошибки наклона поверхности σ, мрад")
    ax.set_ylabel("RMS радиус пятна, мм")
    ax.set_title("Отклонение луча ≈ 2σ: ошибка изготовления размывает фокус")
    ax.grid(True, lw=0.6)
    for xi, yi in zip(x, y):
        if xi in (1.0, 5.0):
            ax.annotate(f"{yi:.1f} мм", (xi, yi), textcoords="offset points",
                        xytext=(8, -12), color=INK, fontsize=10)
    save(fig, "fig6_slope_error.png")


# --------------------------------------------- 7. ошибка формы и КУ (Рузе) --
def fig7_surface_error():
    data = E.exp5_surface_error()
    x = [r["surface_rms_mm"] for r in data]
    y = [r["gain_factor_ruze"] for r in data]
    ph = [r["phase_rms_deg"] for r in data]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(x, y, "o-", color=PURPLE, lw=2.2, ms=7)
    ax.axhline(0.9, color=MUTED, ls="--", lw=1.2)
    ax.text(x[-1], 0.915, "допуск λ/50 ≈ 0.55 мм", ha="right", color=MUTED, fontsize=10)
    for xi, yi, p in zip(x, y, ph):
        ax.annotate(f"{p:.0f}°", (xi, yi), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=MUTED, fontsize=9)
    ax.set_xlabel("СКО отклонения поверхности от параболоида, мм")
    ax.set_ylabel("относительный коэффициент усиления")
    ax.set_ylim(0, 1.08)
    ax.set_title("Потеря усиления по формуле Рузе (подписи — СКО фазовой ошибки)")
    ax.grid(True, lw=0.6)
    save(fig, "fig7_surface_error.png")


# ---------------------------------------------------- 8. выбор отношения f/D --
def fig8_f_over_D():
    data = E.exp6_f_over_D()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.plot([r["f_over_D"] for r in data], [r["rim_angle_deg"] for r in data],
             "o-", color=BLUE, lw=2.2, ms=7)
    ax1.axvline(0.375, color=CRIMSON, ls="--", lw=1.6)
    ax1.text(0.385, 80, "наш вариант\nf/D = 0.375", color=CRIMSON, fontsize=10)
    ax1.set_xlabel("f/D"); ax1.set_ylabel("угол раскрыва от фокуса, град")
    ax1.set_title("Чем глубже чаша, тем шире угол на облучатель")
    ax1.grid(True, lw=0.6)

    for k, col in zip([0.25, 0.375, 0.6, 1.0], [ORANGE, CRIMSON, TEAL, PURPLE]):
        f = k * D
        xs = [(-R + 2 * R * i / 200) for i in range(201)]
        ax2.plot(xs, [g.surface_z(x, 0, f) for x in xs], color=col, lw=2.2,
                 label=f"f/D = {k}")
    ax2.set_xlabel("x, м"); ax2.set_ylabel("z, м")
    ax2.set_aspect("equal"); ax2.grid(True, lw=0.6)
    ax2.set_title("Профиль зеркала при одной апертуре D = 2.4 м")
    ax2.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, "fig8_f_over_D.png")


# ------------------------------- 9. классификация кривой второго порядка --
def fig9_classification():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    eps = [-0.2 + 0.4 * i / 200 for i in range(201)]
    ax1.plot(eps, [-4 * e for e in eps], color=BLUE, lw=2.4)
    ax1.axhline(0, color=MUTED, lw=1)
    ax1.axvline(0, color=CRIMSON, lw=1.6, ls="--")
    ax1.fill_between(eps, [-4 * e for e in eps], 0,
                     where=[e < 0 for e in eps], color=ORANGE, alpha=0.18)
    ax1.fill_between(eps, [-4 * e for e in eps], 0,
                     where=[e > 0 for e in eps], color=TEAL, alpha=0.18)
    ax1.text(-0.17, 0.45, "гипербола", color=ORANGE, fontweight="bold")
    ax1.text(0.06, -0.55, "эллипс", color=TEAL, fontweight="bold")
    ax1.text(0.004, 0.62, "парабола (ε = 0)", color=CRIMSON, fontsize=10)
    ax1.set_xlabel("возмущение ε коэффициента при z²")
    ax1.set_ylabel("дискриминант B² − 4AC")
    ax1.set_title("Парабола — неустойчивый случай: граница типов")
    ax1.grid(True, lw=0.6)

    zs = [i * 0.5 / 300 for i in range(301)]
    for e, col, lab in ((0.0, CRIMSON, "ε = 0 (парабола)"),
                        (0.6, TEAL, "ε = 0.6 (эллипс)"),
                        (-0.6, ORANGE, "ε = −0.6 (гипербола)")):
        xs, zz = [], []
        for z in zs:
            v = 4 * F * z - e * z * z
            if v >= 0:
                xs.append(sqrt(v)); zz.append(z)
        ax2.plot(xs, zz, color=col, lw=2.2, label=lab)
        ax2.plot([-x for x in xs], zz, color=col, lw=2.2)
    ax2.set_xlabel("x, м"); ax2.set_ylabel("z, м")
    ax2.set_title("x² − 4fz + εz² = 0 при малом ε")
    ax2.grid(True, lw=0.6); ax2.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, "fig9_classification.png")


def run_all():
    print("Построение графиков:")
    fig1_reflection_2d()
    fig2_normal_3d()
    fig3_path_length()
    fig4_spots()
    fig5_rms_vs_tilt()
    fig6_slope_error()
    fig7_surface_error()
    fig8_f_over_D()
    fig9_classification()
    print("Готово.")


if __name__ == "__main__":
    run_all()
