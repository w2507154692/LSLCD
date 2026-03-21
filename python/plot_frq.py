from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from common import ROOT, save_cfa_by_name


BASE_DIR = Path(__file__).resolve().parent
DEMOSAICKING_DIR = BASE_DIR / "demosaicking3"
if str(DEMOSAICKING_DIR) not in sys.path:
    sys.path.insert(0, str(DEMOSAICKING_DIR))

from getdata import getdata
from mosaick import mosaick


def main() -> np.ndarray:
    cfa_name = "huawei"
    pcfa = np.zeros((4, 4, 3), dtype=np.float64)
    pcfa[:, :, 0] = np.array([[1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 1, 1 / 3]])
    pcfa[:, :, 1] = np.array([[1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 1, 1 / 3], [1 / 3, 1 / 3, 1 / 3, 1 / 3], [1, 1 / 3, 0, 1 / 3]])
    pcfa[:, :, 2] = np.array([[1 / 3, 1 / 3, 1 / 3, 1 / 3], [1, 1 / 3, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 3, 0, 1 / 3]])
    cfa = {"pcfa": pcfa}

    plt.figure()
    plt.imshow(cfa["pcfa"])
    plt.axis("off")
    save_cfa_by_name(cfa_name, cfa)

    img_gt = getdata(str(ROOT / "dataset" / "kodak"))
    img_size = img_gt[0].shape
    fI = np.zeros(img_size[:2], dtype=np.float64)
    for img in img_gt:
        img_mosaicked = mosaick(img, pcfa)
        fI = fI + np.abs(np.fft.fftshift(np.fft.fft2(img_mosaicked)))

    fI = fI / (fI + np.mean(fI))
    plt.figure()
    plt.imshow(fI, cmap="gray")
    plt.axis("image")
    plt.axis("off")
    return fI


if __name__ == "__main__":
    main()
