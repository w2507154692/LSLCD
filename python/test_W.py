from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from common import ROOT, matlab_im2gray


BASE_DIR = Path(__file__).resolve().parent
DEMOSAICKING_DIR = BASE_DIR / "demosaicking"
if str(DEMOSAICKING_DIR) not in sys.path:
    sys.path.insert(0, str(DEMOSAICKING_DIR))

from getdata import getdata


def main() -> np.ndarray:
    img_gt = getdata(str(ROOT / "dataset" / "kodak"))
    freq = np.zeros(img_gt[0].shape[:2], dtype=np.float64)
    for im in img_gt:
        im = matlab_im2gray(im).astype(np.float64) / 255.0
        row, col = im.shape
        C = np.array([[0, 1], [1, 0]], dtype=np.float64)
        C = np.tile(C, (row // 2, col // 2))
        raw = C * im
        fI = np.abs(np.fft.fftshift(np.fft.fft2(raw)))
        fI = fI / (fI + np.mean(fI))
        freq = freq + fI / len(img_gt)

    freq = freq / np.max(freq)
    plt.figure()
    plt.imshow(freq * 255.0, cmap="gray", vmin=0.0, vmax=255.0)
    plt.axis("image")
    plt.axis("off")
    return freq


if __name__ == "__main__":
    main()
