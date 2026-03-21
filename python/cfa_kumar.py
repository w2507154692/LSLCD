from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from cfa_struct3 import cfa_struct3
from common import save_cfa_by_name


def main() -> dict:
    cfa_name = "kumar"
    FS = {
        "T": np.array([[1, 4, 0, 4], [4, 3, 4, 0], [0, 4, 2, 4], [4, 0, 4, 3]]),
        "S": np.array([[0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]),
        "C": np.array([[1, 1, 1, 1], [-1, 1, 1, 1], [1, -1, 1, -1], [-1, 1, 1, 1]], dtype=np.complex128),
    }
    M = np.array(
        [[14, 20, 14], [2, -4, 2], [-6j, 12j, -6j], [-3 - 3j, 0, 3 + 3j]],
        dtype=np.complex128,
    ) / 48.0

    pcfa = np.zeros((4, 4, 3), dtype=np.float64)
    pcfa[:, :, 0] = np.array([[1 / 3, 0, 1 / 3, 1], [0, 1 / 3, 1, 1 / 3], [1 / 3, 0, 1 / 3, 0], [0, 1 / 3, 0, 1 / 3]])
    pcfa[:, :, 1] = np.array([[1 / 3, 1, 1 / 3, 0], [1, 1 / 3, 0, 1 / 3], [1 / 3, 0, 1 / 3, 1], [0, 1 / 3, 1, 1 / 3]])
    pcfa[:, :, 2] = np.array([[1 / 3, 0, 1 / 3, 0], [0, 1 / 3, 0, 1 / 3], [1 / 3, 1, 1 / 3, 0], [1, 1 / 3, 0, 1 / 3]])

    plt.figure()
    plt.imshow(pcfa)
    plt.axis("off")

    cfa = cfa_struct3(M, pcfa, FS)
    save_cfa_by_name(cfa_name, cfa)
    return cfa


if __name__ == "__main__":
    main()
