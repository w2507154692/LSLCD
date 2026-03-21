from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d

from common import matlab_uint8
from demultiplex3 import demultiplex3
from modulate3 import modulate3


def demosaick3(
    img_mosaicked: np.ndarray,
    cfa: dict,
    hC1: list[np.ndarray],
    hC2: list[np.ndarray],
    hC3: list[np.ndarray],
) -> np.ndarray:
    M = cfa["M"]
    C1_loc = cfa["C1_loc"]
    C2_loc = cfa["C2_loc"]
    C3_loc = cfa["C3_loc"]

    noRedudant1 = len(hC1)
    C1mhat = [convolve2d(img_mosaicked, filt, mode="same") for filt in hC1]
    noRedudant2 = len(hC2)
    C2mhat = [convolve2d(img_mosaicked, filt, mode="same") for filt in hC2]
    noRedudant3 = len(hC3)
    C3mhat = [convolve2d(img_mosaicked, filt, mode="same") for filt in hC3]

    m, n = img_mosaicked.shape
    m_c1, m_c2, m_c3 = modulate3(m, n, C1_loc, C2_loc, C3_loc)

    C1hat = [(C1mhat[ii] * m_c1[ii]) / cfa["C1_coeff"][ii] for ii in range(noRedudant1)]
    C2hat = [(C2mhat[ii] * m_c2[ii]) / cfa["C2_coeff"][ii] for ii in range(noRedudant2)]
    C3hat = [(C3mhat[ii] * m_c3[ii]) / cfa["C3_coeff"][ii] for ii in range(noRedudant3)]

    for ii in range(noRedudant1):
        if cfa["C1_isconj"][ii]:
            C1hat[ii] = np.conj(C1hat[ii])
    for ii in range(noRedudant2):
        if cfa["C2_isconj"][ii]:
            C2hat[ii] = np.conj(C2hat[ii])
    for ii in range(noRedudant3):
        if cfa["C3_isconj"][ii]:
            C3hat[ii] = np.conj(C3hat[ii])

    C1 = np.zeros_like(C1hat[0])
    for item in C1hat:
        C1 = C1 + item / noRedudant1
    C2 = np.zeros_like(C2hat[0])
    for item in C2hat:
        C2 = C2 + item / noRedudant2
    C3 = np.zeros_like(C3hat[0])
    for item in C3hat:
        C3 = C3 + item / noRedudant3

    C1 = np.conj(C1)
    C2 = np.conj(C2)
    C3 = np.conj(C3)

    non_L = np.zeros_like(C1hat[0])
    for ii in range(noRedudant1):
        C1m = np.conj(C1) if cfa["C1_isconj"][ii] else C1
        non_L = non_L + (C1m * m_c1[ii]) * cfa["C1_coeff"][ii]
    for ii in range(noRedudant2):
        C2m = np.conj(C2) if cfa["C2_isconj"][ii] else C2
        non_L = non_L + (C2m * m_c2[ii]) * cfa["C2_coeff"][ii]
    for ii in range(noRedudant3):
        C3m = np.conj(C3) if cfa["C3_isconj"][ii] else C3
        non_L = non_L + (C3m * m_c3[ii]) * cfa["C3_coeff"][ii]

    L = img_mosaicked - non_L
    img_estimated = demultiplex3(L, C1, C2, C3, M)
    return matlab_uint8(np.real(img_estimated))
