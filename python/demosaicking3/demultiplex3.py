from __future__ import annotations

import numpy as np


def demultiplex3(
    f_l: np.ndarray,
    f_c1: np.ndarray,
    f_c2: np.ndarray,
    f_c3: np.ndarray,
    M: np.ndarray,
) -> np.ndarray:
    D = np.linalg.pinv(M)
    m, n = f_l.shape
    img = np.zeros((m, n, 3), dtype=np.complex128)
    for k in range(3):
        img[:, :, k] = D[k, 0] * f_l + D[k, 1] * f_c1 + D[k, 2] * f_c2 + D[k, 3] * f_c3
    return img
