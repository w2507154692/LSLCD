from __future__ import annotations

import numpy as np
from tqdm.auto import tqdm

from modulate3 import modulate3
from mosaick import mosaick
from multiplex3 import multiplex3


def least_square3(
    train_img: list,
    cfa: dict,
    Nfilt: int = 21,
    progress_desc: str = "Training",
    show_progress: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    MS = 96
    MS2 = MS * MS
    frame = 11
    Nfiltp = (Nfilt - 1) // 2
    NT = Nfilt * Nfilt

    pcfa = cfa["pcfa"]
    M = cfa["M"]
    C1_loc = cfa["C1_loc"]
    C2_loc = cfa["C2_loc"]
    C3_loc = cfa["C3_loc"]
    m, n, _ = train_img[0].shape
    NBLK1 = int(np.fix((m - 2 * frame) / MS))
    NBLK2 = int(np.fix((n - 2 * frame) / MS))
    m_c1, m_c2, m_c3 = modulate3(m, n, C1_loc, C2_loc, C3_loc)
    noRedudant1 = len(m_c1)
    noRedudant2 = len(m_c2)
    noRedudant3 = len(m_c3)

    ATfC1m = [np.zeros((NT,), dtype=np.complex128) for _ in range(noRedudant1)]
    ATfC2m = [np.zeros((NT,), dtype=np.complex128) for _ in range(noRedudant2)]
    ATfC3m = [np.zeros((NT,), dtype=np.complex128) for _ in range(noRedudant3)]
    ATA = np.zeros((NT, NT), dtype=np.float64)

    if show_progress:
        progress_bar = tqdm(
            enumerate(train_img, start=1),
            total=len(train_img),
            desc=progress_desc,
            leave=False,
        )
    else:
        progress_bar = enumerate(train_img, start=1)

    for train_index, img in progress_bar:
        if show_progress:
            progress_bar.set_postfix(train=f"{train_index}/{len(train_img)}")
        img = img.astype(np.float64)
        img_mosaicked = mosaick(img, pcfa)
        _, C1, C2, C3 = multiplex3(img, M)

        C1m = []
        for ii in range(noRedudant1):
            base = np.conj(C1) if cfa["C1_isconj"][ii] else C1
            C1m.append((base * m_c1[ii]) * cfa["C1_coeff"][ii])

        C2m = []
        for ii in range(noRedudant2):
            base = np.conj(C2) if cfa["C2_isconj"][ii] else C2
            C2m.append((base * m_c2[ii]) * cfa["C2_coeff"][ii])

        C3m = []
        for ii in range(noRedudant3):
            base = np.conj(C3) if cfa["C3_isconj"][ii] else C3
            C3m.append((base * m_c3[ii]) * cfa["C3_coeff"][ii])

        for b1 in range(NBLK1):
            row_start = frame + b1 * MS
            row_end = frame + (b1 + 1) * MS
            for b2 in range(NBLK2):
                col_start = frame + b2 * MS
                col_end = frame + (b2 + 1) * MS

                fC1m = [np.reshape(item[row_start:row_end, col_start:col_end], MS2, order="F") for item in C1m]
                fC2m = [np.reshape(item[row_start:row_end, col_start:col_end], MS2, order="F") for item in C2m]
                fC3m = [np.reshape(item[row_start:row_end, col_start:col_end], MS2, order="F") for item in C3m]

                A = np.zeros((MS2, NT), dtype=np.float64)
                for c1 in range(Nfilt):
                    for c2 in range(Nfilt):
                        col = c1 * Nfilt + c2
                        rs = row_start - (c1 - Nfiltp)
                        re = row_end - (c1 - Nfiltp)
                        cs = col_start - (c2 - Nfiltp)
                        ce = col_end - (c2 - Nfiltp)
                        patch = img_mosaicked[rs:re, cs:ce]
                        A[:, col] = np.reshape(patch, MS2, order="F")

                AT = A.T
                for ii in range(noRedudant1):
                    ATfC1m[ii] = ATfC1m[ii] + AT @ fC1m[ii]
                for ii in range(noRedudant2):
                    ATfC2m[ii] = ATfC2m[ii] + AT @ fC2m[ii]
                for ii in range(noRedudant3):
                    ATfC3m[ii] = ATfC3m[ii] + AT @ fC3m[ii]
                ATA = ATA + AT @ A

    hC1_1D = [np.linalg.lstsq(ATA, target, rcond=None)[0] for target in ATfC1m]
    hC2_1D = [np.linalg.lstsq(ATA, target, rcond=None)[0] for target in ATfC2m]
    hC3_1D = [np.linalg.lstsq(ATA, target, rcond=None)[0] for target in ATfC3m]

    hC1 = [np.conj(np.reshape(item, (Nfilt, Nfilt), order="F").T) for item in hC1_1D]
    hC2 = [np.conj(np.reshape(item, (Nfilt, Nfilt), order="F").T) for item in hC2_1D]
    hC3 = [np.conj(np.reshape(item, (Nfilt, Nfilt), order="F").T) for item in hC3_1D]
    return hC1, hC2, hC3
