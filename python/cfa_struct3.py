from __future__ import annotations

import numpy as np

from cfa_struct import _extract_frequency_component


def cfa_struct3(M: np.ndarray, pcfa: np.ndarray, FS: dict) -> dict:
    r, c = FS["T"].shape
    cfa = {
        "M": np.asarray(M),
        "pcfa": np.asarray(pcfa),
    }

    cfa["C1_loc"], cfa["C1_isconj"], cfa["C1_coeff"] = _extract_frequency_component(FS, 2, r, c)
    cfa["C2_loc"], cfa["C2_isconj"], cfa["C2_coeff"] = _extract_frequency_component(FS, 3, r, c)
    cfa["C3_loc"], cfa["C3_isconj"], cfa["C3_coeff"] = _extract_frequency_component(FS, 4, r, c)
    return cfa
