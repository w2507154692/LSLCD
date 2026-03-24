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

    max_target = int(np.max(FS["T"]))
    for target in range(2, max_target + 1):
        loc, isconj, coeff = _extract_frequency_component(FS, target, r, c)
        if loc.size == 0:
            continue
        chroma_index = target - 1
        cfa[f"C{chroma_index}_loc"] = loc
        cfa[f"C{chroma_index}_isconj"] = isconj
        cfa[f"C{chroma_index}_coeff"] = coeff
    return cfa
