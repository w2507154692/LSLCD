from __future__ import annotations

import numpy as np


def mosaick(img: np.ndarray, pcfa: np.ndarray) -> np.ndarray:
    r, c, _ = pcfa.shape
    rr, cc, _ = img.shape
    r_ceil = int(np.ceil(rr / r))
    c_ceil = int(np.ceil(cc / c))
    cfa = np.tile(pcfa, (r_ceil, c_ceil, 1))
    cfa = cfa[:rr, :cc, :]
    img_mosaicked = np.sum(img.astype(np.float64) * cfa, axis=2)
    return img_mosaicked
