from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt


def main() -> dict:
    FS = {
        "T": np.array([[1, 2, 3, 2], [2, 4, 2, 4], [3, 2, 3, 2], [2, 4, 2, 4]]),
        "S": np.zeros((4, 4), dtype=np.int64),
        "C": np.array([[1, 1, 1, 1], [-1j, -1, -1j, -1], [-1, -1, -1, -1], [1j, 1, 1j, 1]], dtype=np.complex128),
    }
    M = np.array([[15, 18, 15], [-3, 0, 3], [-1, 2, -1], [3j, -6j, 3j]], dtype=np.complex128) / 48.0

    pcfa = np.zeros((4, 4, 3), dtype=np.float64)
    pcfa[:, :, 0] = np.array([[1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 1, 1 / 3]])
    pcfa[:, :, 1] = np.array([[1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 1, 1 / 3], [1 / 3, 1 / 3, 1 / 3, 1 / 3], [1, 1 / 3, 0, 1 / 3]])
    pcfa[:, :, 2] = np.array([[1 / 3, 1 / 3, 1 / 3, 1 / 3], [1, 1 / 3, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 0, 1 / 3]])

    plt.figure()
    plt.imshow(pcfa)
    plt.axis("off")

    cfa = {"M": M, "pcfa": pcfa, "FS": FS}
    enable_save = False
    if enable_save:
        from cfa_struct3 import cfa_struct3
        from common import save_cfa_by_name

        save_cfa_by_name("huawei", cfa_struct3(M, pcfa, FS))
    return cfa


if __name__ == "__main__":
    main()
