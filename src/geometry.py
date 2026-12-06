"""
geometry.py — геометрия параболической антенны.

Поверхность зеркала: параболоид вращения с фокусным расстоянием f,
вершина в начале координат, ось — ось Oz:

        z = (x^2 + y^2) / (4f),     фокус F = (0, 0, f),
        директриса (в сечении) z = -f.

Все операции — через функции из vectors.py (скалярное, векторное,
смешанное произведения). Готовые функции линейной алгебры не используются.
"""

from math import sqrt, atan2, tan
from vectors import (add, sub, scale, dot, cross, norm, normalize,
                     dist, reflect)


# ---------------------------------------------------------- сама поверхность --
def surface_z(x, y, f):
    """Аппликата точки зеркала."""
    return (x * x + y * y) / (4.0 * f)


def surface_point(x, y, f):
    return (x, y, surface_z(x, y, f))


def tangents(x, y, f):
    """
    Два касательных вектора в точке зеркала — производные радиус-вектора
    поверхности по x и по y:
        t_x = (1, 0, x/2f),   t_y = (0, 1, y/2f).
    """
    return (1.0, 0.0, x / (2.0 * f)), (0.0, 1.0, y / (2.0 * f))


def normal(x, y, f):
    """
    Нормаль как векторное произведение касательных: n = t_x x t_y.
    Получается n = (-x/2f, -y/2f, 1) — смотрит "внутрь чаши".
    """
    tx, ty = tangents(x, y, f)
    return cross(tx, ty)


def focus(f):
    return (0.0, 0.0, f)


# --------------------------------------------------------- пересечения луча --
def ray_point(p0, d, t):
    """Параметрическое уравнение прямой: P(t) = P0 + t*s."""
    return add(p0, scale(d, t))


def intersect_ray_paraboloid(p0, d, f, r_max):
    """
    Пересечение прямой P(t) = P0 + t*d с параболоидом x^2 + y^2 = 4 f z.

    Подстановка даёт квадратное уравнение A t^2 + B t + C = 0:
        A = dx^2 + dy^2
        B = 2(x0 dx + y0 dy) - 4 f dz
        C = x0^2 + y0^2 - 4 f z0
    Возвращает точку попадания внутри апертуры радиуса r_max или None.
    """
    x0, y0, z0 = p0
    dx, dy, dz = d
    A = dx * dx + dy * dy
    B = 2.0 * (x0 * dx + y0 * dy) - 4.0 * f * dz
    C = x0 * x0 + y0 * y0 - 4.0 * f * z0

    if abs(A) < 1e-15:                      # луч параллелен оси
        if abs(B) < 1e-15:
            return None
        roots = [-C / B]
    else:
        disc = B * B - 4.0 * A * C
        if disc < 0.0:
            return None
        sq = sqrt(disc)
        roots = [(-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)]

    best = None
    for t in roots:
        if t <= 1e-12:
            continue
        p = ray_point(p0, d, t)
        if p[0] ** 2 + p[1] ** 2 <= r_max ** 2 + 1e-12:
            if best is None or t < best[0]:
                best = (t, p)
    return None if best is None else best[1]


def intersect_ray_plane(p0, d, plane_point, plane_normal):
    """
    Пересечение прямой с плоскостью (точка K, нормаль n):
        t = (n, K - P0) / (n, d),   прямая параллельна плоскости <=> (n,d)=0.
    """
    den = dot(plane_normal, d)
    if abs(den) < 1e-15:
        return None
    t = dot(plane_normal, sub(plane_point, p0)) / den
    return ray_point(p0, d, t)


# ------------------------------------------------------------ трассировка --
def trace_ray(p0, d, f, r_max, focal_plane_z=None):
    """
    Полная трассировка одного луча:
      1) пересечение с зеркалом,
      2) нормаль в точке попадания (через векторное произведение),
      3) отражение (через скалярное произведение),
      4) пересечение отражённого луча с фокальной плоскостью z = f.

    Возвращает словарь с точкой попадания M, нормалью, отражённым
    направлением, точкой в фокальной плоскости и полной длиной пути.
    """
    M = intersect_ray_paraboloid(p0, d, f, r_max)
    if M is None:
        return None
    n = normal(M[0], M[1], f)
    d_ref = reflect(d, n)
    zf = f if focal_plane_z is None else focal_plane_z
    hit = intersect_ray_plane(M, d_ref, (0.0, 0.0, zf), (0.0, 0.0, 1.0))
    path = dist(p0, M) + (dist(M, hit) if hit else 0.0)
    return {
        "start": p0,
        "dir": d,
        "M": M,
        "n": n,
        "dir_reflected": d_ref,
        "hit": hit,
        "path": path,
    }


# -------------------------------------------------------- вспомогательное --
def rim_angle(f, D):
    """Угол раскрыва (половинный) от фокуса на край зеркала, в радианах."""
    r = D / 2.0
    z = surface_z(r, 0.0, f)
    v = sub((r, 0.0, z), focus(f))          # вектор фокус -> край
    axis = (0.0, 0.0, -1.0)                 # направление на вершину
    from vectors import angle
    return angle(v, axis)


def depth(f, D):
    """Глубина чаши: аппликата края."""
    return surface_z(D / 2.0, 0.0, f)


def rms_radius(points, center=None):
    """Среднеквадратичный радиус пятна в фокальной плоскости."""
    pts = [p for p in points if p is not None]
    if not pts:
        return float("nan"), (0.0, 0.0)
    if center is None:
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
    else:
        cx, cy = center
    s = sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in pts) / len(pts)
    return sqrt(s), (cx, cy)
