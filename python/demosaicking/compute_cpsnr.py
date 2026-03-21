from __future__ import annotations

import numpy as np


def compute_cpsnr(I: np.ndarray, Igt: np.ndarray, bounder: int) -> float:
    if I.shape != Igt.shape:
        raise ValueError("The image size should be the same!")

    if bounder > 0:
        I = I[bounder:-bounder, bounder:-bounder, :]
        Igt = Igt[bounder:-bounder, bounder:-bounder, :]

    E = I.astype(np.float64) - Igt.astype(np.float64)
    mse = np.mean(E ** 2)
    if np.max(Igt) > 2:
        return 10.0 * np.log10((255.0 ** 2) / mse)
    return 10.0 * np.log10(1.0 / mse)
