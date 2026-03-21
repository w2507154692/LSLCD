from __future__ import annotations

import numpy as np


def modulate3(
    m: int,
    n: int,
    C1_loc: np.ndarray,
    C2_loc: np.ndarray,
    C3_loc: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    m_c1 = [None] * C1_loc.shape[0]
    m_c2 = [None] * C2_loc.shape[0]
    m_c3 = [None] * C3_loc.shape[0]

    y = np.arange(m)
    x = np.arange(n)
    X, Y = np.meshgrid(x, y)

    for ii in range(len(m_c1)):
        this_dm = C1_loc[ii, :]
        m_c1[ii] = coeff_modulated(this_dm[0], this_dm[1], X, Y)

    for ii in range(len(m_c2)):
        this_dm = C2_loc[ii, :]
        m_c2[ii] = coeff_modulated(this_dm[0], this_dm[1], X, Y)

    for ii in range(len(m_c3)):
        this_dm = C3_loc[ii, :]
        m_c3[ii] = coeff_modulated(this_dm[0], this_dm[1], X, Y)

    return m_c1, m_c2, m_c3


def coeff_modulated(dx: float, dy: float, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.exp(2.0 * np.pi * 1j * (X * dx + Y * dy))
