"""
experiments.py — вычислительная часть проекта.

Всё считается через собственные скалярное / векторное / смешанное
произведения (vectors.py) и геометрию параболоида (geometry.py).

Запуск:  python src/experiments.py
Результат: results/results.json + печать отчёта в консоль.
"""

import json
import os
import random
from math import sqrt, sin, cos, tan, atan2, radians, degrees, exp, pi

from vectors import (add, sub, scale, dot, cross, triple, norm, normalize,
                     dist, reflect, angle, is_coplanar)
import geometry as g

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_params():
    with open(os.path.join(ROOT, "data", "params.json"), encoding="utf-8") as fh:
        return json.load(fh)


P = load_params()
F_LEN = P["antenna"]["f_m"]
D_AP = P["antenna"]["D_m"]
R_AP = D_AP / 2.0
LAMBDA = P["antenna"]["wavelength_m"]
Z_START = P["incident_beam"]["start_plane_z_m"]
N_DIAM = P["incident_beam"]["n_rays_diameter"]
random.seed(P["random_seed"])


# ------------------------------------------------------------- сетка лучей --
def aperture_grid(n=None, r_max=None):
    """Квадратная сетка точек внутри круглой апертуры."""
    n = n or N_DIAM
    r_max = r_max or R_AP
    pts = []
    for i in range(n):
        for j in range(n):
            x = -r_max + 2.0 * r_max * i / (n - 1)
            y = -r_max + 2.0 * r_max * j / (n - 1)
            if x * x + y * y <= r_max * r_max + 1e-12:
                pts.append((x, y))
    return pts


def beam(tilt_deg=0.0, n=None):
    """
    Плоский фронт, наклонённый на угол alpha в плоскости xOz.
    Направление распространения d = (sin a, 0, -cos a).
    Точки старта лежат в плоскости, перпендикулярной d, чтобы фронт был
    действительно плоским (равная фаза).
    """
    a = radians(tilt_deg)
    d = (sin(a), 0.0, -cos(a))
    rays = []
    for (x, y) in aperture_grid(n):
        # точка старта: поднимаем узел апертуры вдоль -d до уровня Z_START
        p = (x, y, 0.0)
        t = (Z_START - p[2]) / (-d[2])
        p0 = sub(p, scale(d, t))
        rays.append((p0, d))
    return rays


# ---------------------------------------- 1. проверка фокусирующего свойства --
def exp1_focus_exactness():
    """
    Каждый луч, параллельный оси, после отражения проходит через фокус.
    Проверка: расстояние от F до отражённой прямой
        rho = |(F - M) x d'| / |d'|   (векторное произведение).
    Плюс проверка закона отражения (углы через скалярное произведение)
    и компланарности d, n, d' (смешанное произведение).
    """
    F = g.focus(F_LEN)
    rows = []
    max_rho = 0.0
    max_dang = 0.0
    max_triple = 0.0
    for p0, d in beam(0.0):
        tr = g.trace_ray(p0, d, F_LEN, R_AP)
        if tr is None:
            continue
        M, n, dr = tr["M"], tr["n"], tr["dir_reflected"]
        rho = norm(cross(sub(F, M), dr)) / norm(dr)
        ang_in = angle(scale(d, -1.0), n)
        ang_out = angle(dr, n)
        tri = abs(triple(d, n, dr))
        max_rho = max(max_rho, rho)
        max_dang = max(max_dang, abs(ang_in - ang_out))
        max_triple = max(max_triple, tri)
        rows.append({
            "M": M, "rho_to_focus": rho,
            "angle_in_deg": degrees(ang_in),
            "angle_out_deg": degrees(ang_out),
            "triple": tri,
        })
    return {
        "n_rays": len(rows),
        "max_distance_focus_to_reflected_line_m": max_rho,
        "max_angle_mismatch_deg": degrees(max_dang),
        "max_triple_product": max_triple,
        "sample": rows[: 5],
    }


# ------------------------------------------- 2. таутохронность (равные пути) --
def exp2_path_length():
    """
    Полная длина пути "плоскость фронта -> зеркало -> фокус" одинакова
    для всех лучей: |MF| = z_M + f = расстоянию до директрисы.
    """
    F = g.focus(F_LEN)
    paths = []
    for p0, d in beam(0.0):
        M = g.intersect_ray_paraboloid(p0, d, F_LEN, R_AP)
        if M is None:
            continue
        paths.append(dist(p0, M) + dist(M, F))
    pmin, pmax = min(paths), max(paths)
    mean = sum(paths) / len(paths)
    return {
        "n_rays": len(paths),
        "theoretical_m": Z_START + F_LEN,
        "mean_m": mean,
        "spread_m": pmax - pmin,
        "spread_in_wavelengths": (pmax - pmin) / LAMBDA,
    }


# ------------------------------------------------------- 3. наклон пучка --
def spot_for_tilt(tilt_deg, n=None):
    hits = []
    for p0, d in beam(tilt_deg, n):
        tr = g.trace_ray(p0, d, F_LEN, R_AP)
        if tr and tr["hit"]:
            hits.append(tr["hit"])
    rms, center = g.rms_radius(hits)
    return hits, rms, center


def exp3_tilt():
    out = []
    for a in P["experiments"]["tilt_deg"]:
        hits, rms, c = spot_for_tilt(a)
        out.append({
            "tilt_deg": a,
            "rms_spot_radius_mm": rms * 1000.0,
            "spot_center_x_mm": c[0] * 1000.0,
            "paraxial_shift_mm": F_LEN * tan(radians(a)) * 1000.0,
            "rms_in_wavelengths": rms / LAMBDA,
        })
    hpbw = degrees(1.02 * LAMBDA / D_AP)      # ширина луча по уровню -3 дБ
    return {"beamwidth_hpbw_deg": hpbw, "table": out}


# --------------------------------------------- 4. ошибка наклона поверхности --
def perturb_normal(n, sigma_rad):
    """Случайный поворот нормали на малый угол (RMS = sigma)."""
    if sigma_rad <= 0.0:
        return n
    nh = normalize(n)
    helper = (1.0, 0.0, 0.0) if abs(nh[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = normalize(cross(nh, helper))          # векторное произведение
    v = cross(nh, u)
    delta = random.gauss(0.0, sigma_rad)
    phi = random.uniform(0.0, 2.0 * pi)
    tilt = scale(add(scale(u, cos(phi)), scale(v, sin(phi))), tan(delta))
    return normalize(add(nh, tilt))


def exp4_slope_error():
    out = []
    for s_mrad in P["experiments"]["slope_error_mrad"]:
        sigma = s_mrad * 1e-3
        hits = []
        for p0, d in beam(0.0):
            M = g.intersect_ray_paraboloid(p0, d, F_LEN, R_AP)
            if M is None:
                continue
            n = perturb_normal(g.normal(M[0], M[1], F_LEN), sigma)
            dr = reflect(d, n)
            h = g.intersect_ray_plane(M, dr, (0.0, 0.0, F_LEN), (0.0, 0.0, 1.0))
            if h:
                hits.append(h)
        rms, c = g.rms_radius(hits, center=(0.0, 0.0))
        out.append({
            "slope_error_mrad": s_mrad,
            "rms_spot_radius_mm": rms * 1000.0,
            "rms_in_wavelengths": rms / LAMBDA,
        })
    return out


# ------------------------------------- 5. ошибка формы поверхности (фаза) --
def exp5_surface_error():
    """
    Случайное смещение точек зеркала вдоль нормали на величину с RMS = sigma.
    Разброс оптического пути -> разброс фазы -> падение КУ (формула Рузе).
    """
    F = g.focus(F_LEN)
    out = []
    for mm in P["experiments"]["surface_error_rms_mm"]:
        sigma = mm * 1e-3
        paths = []
        for p0, d in beam(0.0):
            M = g.intersect_ray_paraboloid(p0, d, F_LEN, R_AP)
            if M is None:
                continue
            nh = normalize(g.normal(M[0], M[1], F_LEN))
            Mp = add(M, scale(nh, random.gauss(0.0, sigma)))
            paths.append(dist(p0, Mp) + dist(Mp, F))
        mean = sum(paths) / len(paths)
        var = sum((p - mean) ** 2 for p in paths) / len(paths)
        rms_path = sqrt(var)
        phase_rms = 2.0 * pi * rms_path / LAMBDA
        ruze = exp(-((4.0 * pi * sigma / LAMBDA) ** 2))
        out.append({
            "surface_rms_mm": mm,
            "path_rms_mm": rms_path * 1000.0,
            "phase_rms_deg": degrees(phase_rms),
            "gain_factor_ruze": ruze,
            "gain_loss_dB": 10.0 * ((4.0 * pi * sigma / LAMBDA) ** 2) / 2.302585,
        })
    return out


# --------------------------------------------------- 6. выбор отношения f/D --
def exp6_f_over_D():
    out = []
    for k in P["experiments"]["f_over_D_scan"]:
        f = k * D_AP
        out.append({
            "f_over_D": k,
            "f_m": f,
            "rim_angle_deg": degrees(g.rim_angle(f, D_AP)),
            "depth_m": g.depth(f, D_AP),
        })
    return out


# ------------------------------- 7. классификация кривой второго порядка --
def exp7_classification():
    """
    Сечение зеркала: x^2 - 4 f z = 0  (A=1, B=0, C=0) -> B^2-4AC = 0, парабола.
    Возмущение: добавляем eps*z^2 -> C = eps, дискриминант = -4 eps.
    eps<0 — гипербола, eps=0 — парабола, eps>0 — эллипс.
    """
    out = []
    for eps in [-0.2, -0.1, -0.01, 0.0, 0.01, 0.1, 0.2]:
        disc = -4.0 * eps
        kind = "парабола" if abs(disc) < 1e-12 else ("гипербола" if disc > 0 else "эллипс")
        out.append({"eps": eps, "discriminant": disc, "type": kind})
    return {
        "base_equation": "x^2 - 4 f z = 0",
        "A": 1.0, "B": 0.0, "C_base": 0.0,
        "table": out,
        "threshold_note": "Тип меняется при переходе eps через 0 — граница неустойчива",
    }


# --------------------------------------------------- 8. контрольные векторы --
def exp8_vector_checks():
    a = tuple(P["test_vectors"]["a"])
    b = tuple(P["test_vectors"]["b"])
    c = tuple(P["test_vectors"]["c"])
    return {
        "dot_ab": dot(a, b),
        "cross_ab": cross(a, b),
        "triple_abc": triple(a, b, c),
        "coplanar_abc": is_coplanar(a, b, c),
        "angle_ab_deg": degrees(angle(a, b)),
        "cross_perp_check": (dot(cross(a, b), a), dot(cross(a, b), b)),
        "lagrange_identity": (norm(cross(a, b)) ** 2,
                              norm(a) ** 2 * norm(b) ** 2 - dot(a, b) ** 2),
    }


# ---------------------------------------------------------------- запуск --
def run_all(verbose=True):
    res = {
        "params": P,
        "exp1_focus": exp1_focus_exactness(),
        "exp2_path": exp2_path_length(),
        "exp3_tilt": exp3_tilt(),
        "exp4_slope_error": exp4_slope_error(),
        "exp5_surface_error": exp5_surface_error(),
        "exp6_f_over_D": exp6_f_over_D(),
        "exp7_classification": exp7_classification(),
        "exp8_vector_checks": exp8_vector_checks(),
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)

    if verbose:
        e1, e2, e3 = res["exp1_focus"], res["exp2_path"], res["exp3_tilt"]
        print("=" * 68)
        print("ПАРАБОЛИЧЕСКАЯ АНТЕННА: ФОКУС И ОТРАЖЕНИЕ СИГНАЛА")
        print(f"D = {D_AP} м, f = {F_LEN} м, f/D = {F_LEN/D_AP:.3f}, "
              f"λ = {LAMBDA*1000:.2f} мм")
        print("=" * 68)
        print(f"[1] Лучей: {e1['n_rays']}")
        print(f"    max расстояние от фокуса до отражённой прямой: "
              f"{e1['max_distance_focus_to_reflected_line_m']:.3e} м")
        print(f"    max расхождение углов падения/отражения: "
              f"{e1['max_angle_mismatch_deg']:.3e} град")
        print(f"    max |(d, n, d')| (компланарность): {e1['max_triple_product']:.3e}")
        print(f"[2] Длина пути: теория {e2['theoretical_m']:.6f} м, "
              f"среднее {e2['mean_m']:.6f} м, разброс {e2['spread_m']:.3e} м "
              f"({e2['spread_in_wavelengths']:.2e} λ)")
        print(f"[3] Ширина луча HPBW ≈ {e3['beamwidth_hpbw_deg']:.3f} град")
        for r in e3["table"]:
            print(f"    наклон {r['tilt_deg']:>4}° -> RMS пятна "
                  f"{r['rms_spot_radius_mm']:7.3f} мм "
                  f"({r['rms_in_wavelengths']:6.2f} λ), "
                  f"центроид {r['spot_center_x_mm']:7.2f} мм "
                  f"(параксиально f·tgα = {r['paraxial_shift_mm']:6.2f} мм)")
        print("[4] Ошибка наклона поверхности:")
        for r in res["exp4_slope_error"]:
            print(f"    σ = {r['slope_error_mrad']:>4} мрад -> RMS пятна "
                  f"{r['rms_spot_radius_mm']:7.3f} мм")
        print("[5] Ошибка формы поверхности:")
        for r in res["exp5_surface_error"]:
            print(f"    RMS {r['surface_rms_mm']:>4} мм -> фаза "
                  f"{r['phase_rms_deg']:7.2f}°, КУ × {r['gain_factor_ruze']:.4f} "
                  f"(потери {r['gain_loss_dB']:5.2f} дБ)")
        print("[6] Выбор f/D:")
        for r in res["exp6_f_over_D"]:
            print(f"    f/D = {r['f_over_D']:<5} угол раскрыва "
                  f"{r['rim_angle_deg']:6.2f}°, глубина {r['depth_m']:.3f} м")
        print("[7] Классификация сечения:")
        for r in res["exp7_classification"]["table"]:
            print(f"    eps = {r['eps']:>6} -> B²-4AC = {r['discriminant']:>7.3f} "
                  f"-> {r['type']}")
        print("[8] Контроль векторной алгебры:", res["exp8_vector_checks"])
        print("=" * 68)
        print("results/results.json записан")
    return res


if __name__ == "__main__":
    run_all()
