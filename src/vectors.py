"""
vectors.py — собственная реализация векторной алгебры.

Ограничение проекта: запрещено пользоваться готовыми функциями линейной
алгебры. Вся логика строится только на скалярном, векторном и смешанном
произведениях, реализованных здесь вручную (чистый Python, без numpy).

Вектор = обычный кортеж/список чисел: (x, y) или (x, y, z).
"""

from math import sqrt, acos, asin, degrees, radians, pi


# ---------------------------------------------------------------- базовые --
def add(a, b):
    """Сумма векторов."""
    return tuple(ai + bi for ai, bi in zip(a, b))


def sub(a, b):
    """Разность векторов a - b."""
    return tuple(ai - bi for ai, bi in zip(a, b))


def scale(a, k):
    """Умножение вектора на скаляр."""
    return tuple(k * ai for ai in a)


def neg(a):
    return scale(a, -1.0)


# ------------------------------------------------------------ произведения --
def dot(a, b):
    """Скалярное произведение: (a,b) = sum a_i * b_i."""
    if len(a) != len(b):
        raise ValueError("Размерности векторов не совпадают")
    s = 0.0
    for ai, bi in zip(a, b):
        s += ai * bi
    return s


def cross(a, b):
    """
    Векторное произведение.

    Для 3D возвращает вектор a x b, вычисленный как формальный определитель.
    Для 2D возвращает скаляр (z-компоненту) — удобная "плоская" форма.
    """
    if len(a) == 2 and len(b) == 2:
        return a[0] * b[1] - a[1] * b[0]
    if len(a) == 3 and len(b) == 3:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )
    raise ValueError("cross определён для пар 2D или пар 3D векторов")


def triple(a, b, c):
    """Смешанное произведение (a, b, c) = a . (b x c)."""
    return dot(a, cross(b, c))


# ------------------------------------------------------------------ нормы --
def norm2(a):
    """Квадрат длины — через скалярное произведение вектора на себя."""
    return dot(a, a)


def norm(a):
    """Длина вектора |a| = sqrt((a,a))."""
    return sqrt(norm2(a))


def normalize(a):
    """Орт вектора a."""
    n = norm(a)
    if n == 0.0:
        raise ValueError("Нельзя нормировать нулевой вектор")
    return scale(a, 1.0 / n)


def dist(a, b):
    """Расстояние между точками."""
    return norm(sub(a, b))


# ------------------------------------------------------------------- углы --
def cos_angle(a, b):
    """Косинусная близость: cos(a,b) = (a,b) / (|a||b|)."""
    return dot(a, b) / (norm(a) * norm(b))


def angle(a, b):
    """Угол между векторами в радианах (через скалярное произведение)."""
    c = cos_angle(a, b)
    # защита от выхода за [-1,1] из-за ошибок округления
    c = max(-1.0, min(1.0, c))
    return acos(c)


def angle_line_plane(s, n):
    """
    Угол между прямой с направляющим вектором s и плоскостью с нормалью n:
        sin(phi) = |(s,n)| / (|s||n|),  phi in [0, pi/2].
    """
    v = abs(dot(s, n)) / (norm(s) * norm(n))
    v = max(-1.0, min(1.0, v))
    return asin(v)


def is_collinear(a, b, eps=1e-12):
    """Коллинеарность через векторное произведение: a x b = 0."""
    c = cross(a, b)
    if isinstance(c, tuple):
        return norm(c) < eps
    return abs(c) < eps


def is_coplanar(a, b, c, eps=1e-12):
    """Компланарность через смешанное произведение: (a,b,c) = 0."""
    return abs(triple(a, b, c)) < eps


# -------------------------------------------------------------- отражение --
def reflect(d, n):
    """
    Отражение направления d от поверхности с нормалью n (закон отражения
    в векторной форме):

        d' = d - 2 * (d, n) / (n, n) * n

    Выводится из двух условий: тангенциальная составляющая сохраняется,
    нормальная меняет знак. Используется только скалярное произведение.
    """
    k = 2.0 * dot(d, n) / dot(n, n)
    return sub(d, scale(n, k))


__all__ = [
    "add", "sub", "scale", "neg", "dot", "cross", "triple",
    "norm", "norm2", "normalize", "dist", "cos_angle", "angle",
    "angle_line_plane", "is_collinear", "is_coplanar", "reflect",
    "degrees", "radians", "pi", "sqrt",
]
