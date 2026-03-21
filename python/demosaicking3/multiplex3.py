from __future__ import annotations

import numpy as np


def multiplex3(img: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    img = img.astype(np.float64)
    f_l = M[0, 0] * img[:, :, 0] + M[0, 1] * img[:, :, 1] + M[0, 2] * img[:, :, 2]
    f_c1 = M[1, 0] * img[:, :, 0] + M[1, 1] * img[:, :, 1] + M[1, 2] * img[:, :, 2]
    f_c2 = M[2, 0] * img[:, :, 0] + M[2, 1] * img[:, :, 1] + M[2, 2] * img[:, :, 2]
    f_c3 = M[3, 0] * img[:, :, 0] + M[3, 1] * img[:, :, 1] + M[3, 2] * img[:, :, 2]
    return f_l, f_c1, f_c2, f_c3
