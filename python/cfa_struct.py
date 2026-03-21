from __future__ import annotations

import numpy as np


def _extract_frequency_component(FS: dict, target: int, r: int, c: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = FS["T"] == target
    idx = np.flatnonzero(mask.reshape(-1, order="F"))
    rows, cols = np.unravel_index(idx, (r, c), order="F")
    loc = np.column_stack((cols / c, rows / r))
    isconj = np.asarray(FS["S"]).reshape(-1, order="F")[idx]
    coeff = np.asarray(FS["C"]).reshape(-1, order="F")[idx]
    return loc, isconj, coeff


def cfa_struct(M: np.ndarray, pcfa: np.ndarray, FS: dict) -> dict:
    r, c = FS["T"].shape
    cfa = {
        "M": np.asarray(M),
        "pcfa": np.asarray(pcfa),
    }

    cfa["C1_loc"], cfa["C1_isconj"], cfa["C1_coeff"] = _extract_frequency_component(FS, 2, r, c)
    cfa["C2_loc"], cfa["C2_isconj"], cfa["C2_coeff"] = _extract_frequency_component(FS, 3, r, c)
    return cfa
