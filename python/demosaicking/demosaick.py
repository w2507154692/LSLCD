from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d

from common import matlab_uint8
from demultiplex import demultiplex
from modulate import modulate


def demosaick(img_mosaicked: np.ndarray, cfa: dict, hC1: list[np.ndarray], hC2: list[np.ndarray]) -> np.ndarray:
    M = cfa["M"]
    C1_loc = cfa["C1_loc"]
    C2_loc = cfa["C2_loc"]

    noRedudant1 = len(hC1)
    C1mhat = [convolve2d(img_mosaicked, filt, mode="same") for filt in hC1]
    noRedudant2 = len(hC2)
    C2mhat = [convolve2d(img_mosaicked, filt, mode="same") for filt in hC2]

    m, n = img_mosaicked.shape
    m_c1, m_c2 = modulate(m, n, C1_loc, C2_loc)

    C1hat = [(C1mhat[ii] * m_c1[ii]) / cfa["C1_coeff"][ii] for ii in range(noRedudant1)]
    C2hat = [(C2mhat[ii] * m_c2[ii]) / cfa["C2_coeff"][ii] for ii in range(noRedudant2)]

    for ii in range(noRedudant1):
        if cfa["C1_isconj"][ii]:
            C1hat[ii] = np.conj(C1hat[ii])
    for ii in range(noRedudant2):
        if cfa["C2_isconj"][ii]:
            C2hat[ii] = np.conj(C2hat[ii])

    C1 = np.zeros_like(C1hat[0])
    for item in C1hat:
        C1 = C1 + item / noRedudant1
    C2 = np.zeros_like(C2hat[0])
    for item in C2hat:
        C2 = C2 + item / noRedudant2

    C1 = np.conj(C1)
    C2 = np.conj(C2)

    non_L = np.zeros_like(C1hat[0])
    for ii in range(noRedudant1):
        C1m = np.conj(C1) if cfa["C1_isconj"][ii] else C1
        non_L = non_L + (C1m * m_c1[ii]) * cfa["C1_coeff"][ii]
    for ii in range(noRedudant2):
        C2m = np.conj(C2) if cfa["C2_isconj"][ii] else C2
        non_L = non_L + (C2m * m_c2[ii]) * cfa["C2_coeff"][ii]

    L = img_mosaicked - non_L
    img_estimated = demultiplex(L, C1, C2, M)
    return matlab_uint8(np.real(img_estimated))
