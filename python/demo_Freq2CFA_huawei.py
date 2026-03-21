from __future__ import annotations

import numpy as np
import sympy as sp


def demo_Freq2CFA_huawei() -> tuple[np.ndarray, np.ndarray]:
    R, G, B = sp.symbols("R G B")
    P = [R, G, B]
    M = sp.Matrix([[15, 18, 15], [-3, 0, 3], [-1, 2, -1], [3 * sp.I, -6 * sp.I, 3 * sp.I]]) / 48
    T = M * sp.Matrix(P)
    FL, FC1, FC2, FC3 = T[0], T[1], T[2], T[3]
    F = sp.Matrix([
        [FL, FC1, FC2, FC1],
        [-sp.I * FC1, -FC3, -sp.I * FC1, -FC3],
        [-FC2, -FC1, -FC2, -FC1],
        [sp.I * FC1, FC3, sp.I * FC1, FC3],
    ])

    zero_thresh = 1e-6
    r, c = F.shape
    W = [[None for _ in range(c)] for _ in range(r)]
    for dx in range(c):
        for dy in range(r):
            y = np.arange(r).reshape(-1, 1)
            Tmat = np.zeros((r, c), dtype=np.complex128)
            for x in range(c):
                Tvec = np.exp(2.0 * np.pi * 1j * (dx / c * x + dy / r * y[:, 0]))
                Tmat[:, x] = Tvec
            W[dy][dx] = Tmat

    CFA = np.zeros((r, c, 3), dtype=np.complex128)
    for ii in range(c):
        for jj in range(r):
            this_CFA = sp.Integer(0)
            for row in range(r):
                for col in range(c):
                    this_CFA += W[jj][ii][row, col] * F[row, col]
            for kk, symbol in enumerate(P):
                CFA[jj, ii, kk] = thresh(get_RGB_coef(this_CFA, symbol, P), zero_thresh)

    print(CFA)
    CFA3 = np.sum(CFA, axis=2)
    CFA3 = thresh_array(CFA3, zero_thresh)
    return CFA, CFA3


def get_RGB_coef(f: sp.Expr, var: sp.Symbol, all_syms: list[sp.Symbol]) -> complex:
    rest_syms = [symbol for symbol in all_syms if symbol != var]
    for symbol in rest_syms:
        f = f.subs(symbol, 0)
    return complex(sp.N(f.subs(var, 1)))


def thresh(x: complex, epsilon: float) -> complex:
    real_part = x.real if abs(x.real) >= epsilon else 0.0
    imag_part = x.imag if abs(x.imag) >= epsilon else 0.0
    return complex(real_part, imag_part)


def thresh_array(x: np.ndarray, epsilon: float) -> np.ndarray:
    vectorized = np.vectorize(lambda value: thresh(complex(value), epsilon))
    return vectorized(x)


if __name__ == "__main__":
    demo_Freq2CFA_huawei()
