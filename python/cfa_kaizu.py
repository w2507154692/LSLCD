from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
import matplotlib

from cfa_struct import cfa_struct
from common import save_cfa_by_name


def main() -> dict:
    # 设置matplotlib后端
    matplotlib.use('TkAgg')
    cfa_name = "kaizu"
    FS = {
        "T": np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 2, 0, 0, 3, 0],
            [0, 0, 2, 0, 0, 4],
            [0, 0, 0, 0, 0, 0],
            [0, 3, 0, 0, 2, 0],
            [0, 0, 4, 0, 0, 2],
        ]),
        "S": np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
        ]),
        "C": np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
        ], dtype=np.complex128),
    }
    M = np.array(
        [
            [8, 8, 8],
            [1-np.sqrt(3.0)*1j, -2, 1+np.sqrt(3.0)*1j],
            [3+np.sqrt(3.0)*1j, -2*np.sqrt(3.0)*1j, -3+np.sqrt(3.0)*1j],
            [3-np.sqrt(3.0)*1j, 2*np.sqrt(3.0)*1j, -3-np.sqrt(3.0)*1j],
        ],
        dtype=np.complex128,
    ) / 24.0

    pcfa = np.zeros((6, 6, 3), dtype=np.float64)
    pcfa[:, :, 0] = np.array([
        [1, 1/3, 0, 1/3, 0, 1/3],
        [1/3, 1, 1/3, 0, 1/3, 0],
        [0, 1/3, 0, 1/3, 1, 1/3],
        [1/3, 0, 1/3, 0, 1/3, 1],
        [0, 1/3, 1, 1/3, 0, 1/3],
        [1/3, 0, 1/3, 1, 1/3, 0]
    ])
    pcfa[:, :, 1] = np.array([
        [0, 1/3, 1, 1/3, 0, 1/3],
        [1/3, 0, 1/3, 1, 1/3, 0],
        [1, 1/3, 0, 1/3, 0, 1/3],
        [1/3, 1, 1/3, 0, 1/3, 0],
        [0, 1/3, 0, 1/3, 1, 1/3],
        [1/3, 0, 1/3, 0, 1/3, 1]
    ])
    pcfa[:, :, 2] = np.array([
        [0, 1/3, 0, 1/3, 1, 1/3],
        [1/3, 0, 1/3, 0, 1/3, 1],
        [0, 1/3, 1, 1/3, 0, 1/3],
        [1/3, 0, 1/3, 1, 1/3, 0],
        [1, 1/3, 0, 1/3, 0, 1/3],
        [1/3, 1, 1/3, 0, 1/3, 0]
    ])

    plt.figure()
    plt.imshow(pcfa)
    plt.axis("off")

    cfa = cfa_struct(M, pcfa, FS)
    save_cfa_by_name(cfa_name, cfa)
    return cfa


if __name__ == "__main__":
    main()
