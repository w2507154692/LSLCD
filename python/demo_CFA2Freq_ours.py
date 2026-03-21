from __future__ import annotations

import numpy as np
import sympy as sp
from matplotlib import pyplot as plt


def demo_CFA2Freq_ours() -> list[list[sp.Expr]]:
    C_R = np.array([
        [1 / 3, 1, 1 / 3, 0, 1 / 3, 0, 1 / 3, 0],
        [0, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3],
        [1 / 3, 0, 1 / 3, 0, 1 / 3, 0, 1 / 3, 1],
        [0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 0, 1 / 3],
        [1 / 3, 0, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0],
        [1, 1 / 3, 0, 1 / 3, 0, 1 / 3, 0, 1 / 3],
        [1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 0],
        [0, 1 / 3, 0, 1 / 3, 0, 1 / 3, 1, 1 / 3],
    ], dtype=np.float64)
    C_G = np.array([
        [1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 1],
        [0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 1, 1 / 3],
        [1 / 3, 1, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0],
        [1, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3],
        [1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 1],
        [0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 1, 1 / 3],
        [1 / 3, 1, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0],
        [1, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3],
    ], dtype=np.float64)
    C_B = np.array([
        [1 / 3, 0, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0],
        [1, 1 / 3, 0, 1 / 3, 0, 1 / 3, 0, 1 / 3],
        [1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 0],
        [0, 1 / 3, 0, 1 / 3, 0, 1 / 3, 1, 1 / 3],
        [1 / 3, 1, 1 / 3, 0, 1 / 3, 0, 1 / 3, 0],
        [0, 1 / 3, 0, 1 / 3, 1, 1 / 3, 0, 1 / 3],
        [1 / 3, 0, 1 / 3, 0, 1 / 3, 0, 1 / 3, 1],
        [0, 1 / 3, 1, 1 / 3, 0, 1 / 3, 0, 1 / 3],
    ], dtype=np.float64)

    C = np.stack([C_R, C_G, C_B], axis=2)
    plt.figure()
    plt.imshow(C)
    plt.axis("off")

    R, G, B = sp.symbols("R G B")
    CFA = sp.Matrix(C_R) * R + sp.Matrix(C_G) * G + sp.Matrix(C_B) * B

    r, c = C_R.shape
    W = [[None for _ in range(c)] for _ in range(r)]
    for dx in range(c):
        for dy in range(r):
            y = np.arange(r).reshape(-1, 1)
            T = np.zeros((r, c), dtype=np.complex128)
            for x in range(c):
                Tvec = np.exp(-2.0 * np.pi * 1j * (dx / c * x + dy / r * y[:, 0]))
                T[:, x] = Tvec
            W[dy][dx] = T / (r * c)

    zero_thresh = 1e-6
    F = [[sp.Integer(0) for _ in range(c)] for _ in range(r)]
    F_R = np.zeros((r, c), dtype=np.complex128)
    F_G = np.zeros((r, c), dtype=np.complex128)
    F_B = np.zeros((r, c), dtype=np.complex128)
    all_syms = [R, G, B]
    for ii in range(c):
        for jj in range(r):
            this_F = sp.Integer(0)
            for row in range(r):
                for col in range(c):
                    this_F += W[jj][ii][row, col] * CFA[row, col]
            fR = thresh(get_RGB_coef(this_F, R, all_syms), zero_thresh)
            fG = thresh(get_RGB_coef(this_F, G, all_syms), zero_thresh)
            fB = thresh(get_RGB_coef(this_F, B, all_syms), zero_thresh)
            F[jj][ii] = sp.sympify(fR) * R + sp.sympify(fG) * G + sp.sympify(fB) * B
            F_R[jj, ii] = fR
            F_G[jj, ii] = fG
            F_B[jj, ii] = fB

    print(sp.Matrix(F))
    return F


def thresh(x: complex, epsilon: float) -> complex:
    real_part = x.real if abs(x.real) >= epsilon else 0.0
    imag_part = x.imag if abs(x.imag) >= epsilon else 0.0
    return complex(real_part, imag_part)


def get_RGB_coef(f: sp.Expr, var: sp.Symbol, all_syms: list[sp.Symbol]) -> complex:
    rest_syms = [symbol for symbol in all_syms if symbol != var]
    for symbol in rest_syms:
        f = f.subs(symbol, 0)
    return complex(sp.N(f.subs(var, 1)))


if __name__ == "__main__":
    demo_CFA2Freq_ours()
