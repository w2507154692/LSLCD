from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
import matplotlib

from cfa_struct import cfa_struct
from common import save_cfa_by_name


def main() -> dict:
    # 设置matplotlib后端
    matplotlib.use('TkAgg')
    cfa_name = "sony"
    FS = {
        "T": np.array([
            [1, 0, 2, 0],
            [0, 3, 0, 4],
            [2, 0, 5, 0],
            [0, 4, 0, 3],
        ]),
        "S": np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]),
        "C": np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [-1, 0, 1, 0],
            [0, -1, 0, -1],
        ], dtype=np.complex128),
    }
    M = np.array(
        [
            [7, 10, 7],
            [-3, 0, 3],
            [-3j, 6j, -3j],
            [3j, 0, -3j],
            [1, -2, 1],
        ],
        dtype=np.complex128,
    ) / 24.0

    pcfa = np.zeros((4, 4, 3), dtype=np.float64)
    pcfa[:, :, 0] = np.array([
        [1/3, 1, 1/3, 0],
        [0, 1/3, 0, 1/3],
        [1/3, 0, 1/3, 1],
        [0, 1/3, 0, 1/3],
    ])
    pcfa[:, :, 1] = np.array([
        [1/3, 0, 1/3, 1],
        [0, 1/3, 1, 1/3],
        [1/3, 1, 1/3, 0],
        [1, 1/3, 0, 1/3],
    ])
    pcfa[:, :, 2] = np.array([
        [1/3, 0, 1/3, 0],
        [1, 1/3, 0, 1/3],
        [1/3, 0, 1/3, 0],
        [0, 1/3, 1, 1/3],
    ])

    plt.figure()
    plt.imshow(pcfa)
    plt.axis("off")

    cfa = cfa_struct(M, pcfa, FS)
    save_cfa_by_name(cfa_name, cfa)
    return cfa


if __name__ == "__main__":
    main()
