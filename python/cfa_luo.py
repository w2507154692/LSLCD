from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
import matplotlib

from cfa_struct import cfa_struct
from common import save_cfa_by_name


def main() -> dict:
    # 设置matplotlib后端
    matplotlib.use('TkAgg')
    cfa_name = "luo"
    FS = {
        "T": np.array([
            [1, 2, 3, 2],
            [2, 4, 5, 4],
            [6, 7, 8, 7],
            [2, 4, 5, 4]
        ]),
        "S": np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]),
        "C": np.array([
            [1, 1, 1, -1],
            [-1, 1, 1, -1],
            [1, 1, 1, -1],
            [1, -1, -1, 1],
        ], dtype=np.complex128),
    }
    M = np.array(
        [
            [17, 17, 14],
            [3j, -3j, 0],
            [7, -5, -2],
            [1, 1, -2],
            [-5j, 1j, 4j],
            [-5, 7, -2],
            [1j, -5j, 4j],
            [-3, -3, 6],
        ],
        dtype=np.complex128,
    ) / 48.0

    pcfa = np.zeros((4, 4, 3), dtype=np.float64)
    pcfa[:, :, 0] = np.array([
        [1/3, 0, 1/3, 1/3],
        [1, 0, 1, 1/3],
        [1/3, 0, 1/3, 1/3],
        [1/3, 1/3, 1/3, 1/3],
    ])
    pcfa[:, :, 1] = np.array([
        [1/3, 1, 1/3, 1/3],
        [0, 0, 0, 1/3],
        [1/3, 1, 1/3, 1/3],
        [1/3, 1/3, 1/3, 1/3],
    ])
    pcfa[:, :, 2] = np.array([
        [1/3, 0, 1/3, 1/3],
        [0, 1, 0, 1/3],
        [1/3, 0, 1/3, 1/3],
        [1/3, 1/3, 1/3, 1/3],
    ])

    plt.figure()
    plt.imshow(pcfa)
    plt.axis("off")

    cfa = cfa_struct(M, pcfa, FS)
    save_cfa_by_name(cfa_name, cfa)
    return cfa


if __name__ == "__main__":
    main()
