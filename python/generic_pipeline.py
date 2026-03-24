from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.signal import convolve2d
from tqdm.auto import tqdm

from common import ROOT, matlab_uint8, read_image_rgb


def _chroma_indices(cfa: dict) -> list[int]:
    indices: list[int] = []
    for key in cfa:
        match = re.fullmatch(r"C(\d+)_loc", key)
        if match is None:
            continue
        index = int(match.group(1))
        if f"C{index}_isconj" not in cfa or f"C{index}_coeff" not in cfa:
            raise KeyError(f"Incomplete chroma specification for C{index}.")
        indices.append(index)
    if not indices:
        raise ValueError("No chroma components found in CFA.")
    return sorted(indices)


def infer_chroma_count(cfa: dict) -> int:
    return len(_chroma_indices(cfa))


def _chroma_specs(cfa: dict) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    specs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for index in _chroma_indices(cfa):
        specs.append((cfa[f"C{index}_loc"], cfa[f"C{index}_isconj"], cfa[f"C{index}_coeff"]))
    return specs


def dataset_file_name(dataset_name: str, index: int) -> str:
    if dataset_name == "kodak":
        return f"kodim{index:02d}.png"
    if dataset_name == "low_light":
        return f"low{index:02d}.png"
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def load_dataset(dataset_name: str) -> list[np.ndarray]:
    if dataset_name == "kodak":
        dataset_dir = ROOT / "dataset" / "kodak"
        image_count = 24
    elif dataset_name == "low_light":
        dataset_dir = ROOT / "dataset" / "low_light"
        image_count = 10
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return [read_image_rgb(dataset_dir / dataset_file_name(dataset_name, index)) for index in range(1, image_count + 1)]


def compute_cpsnr(I: np.ndarray, Igt: np.ndarray, bounder: int) -> float:
    if I.shape != Igt.shape:
        raise ValueError("The image size should be the same!")

    if bounder > 0:
        I = I[bounder:-bounder, bounder:-bounder, :]
        Igt = Igt[bounder:-bounder, bounder:-bounder, :]

    E = I.astype(np.float64) - Igt.astype(np.float64)
    mse = np.mean(E ** 2)
    if np.max(Igt) > 2:
        return 10.0 * np.log10((255.0 ** 2) / mse)
    return 10.0 * np.log10(1.0 / mse)


def mosaick(img: np.ndarray, pcfa: np.ndarray) -> np.ndarray:
    r, c, _ = pcfa.shape
    rr, cc, _ = img.shape
    r_ceil = int(np.ceil(rr / r))
    c_ceil = int(np.ceil(cc / c))
    cfa = np.tile(pcfa, (r_ceil, c_ceil, 1))
    cfa = cfa[:rr, :cc, :]
    return np.sum(img.astype(np.float64) * cfa, axis=2)


def _coeff_modulated(dx: float, dy: float, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.exp(2.0 * np.pi * 1j * (X * dx + Y * dy))


def modulation_functions(m: int, n: int, locations: np.ndarray) -> list[np.ndarray]:
    y = np.arange(m)
    x = np.arange(n)
    X, Y = np.meshgrid(x, y)
    return [_coeff_modulated(location[0], location[1], X, Y) for location in locations]


def multiplex(img: np.ndarray, M: np.ndarray) -> list[np.ndarray]:
    img = img.astype(np.float64)
    channels = [img[:, :, channel] for channel in range(img.shape[2])]
    outputs: list[np.ndarray] = []
    for row in np.asarray(M):
        component = np.zeros_like(channels[0], dtype=np.complex128)
        for coeff, channel in zip(row, channels, strict=True):
            component = component + coeff * channel
        outputs.append(component)
    return outputs


def demultiplex(components: list[np.ndarray], M: np.ndarray) -> np.ndarray:
    D = np.linalg.inv(M) if M.shape[0] == M.shape[1] == 3 else np.linalg.pinv(M)
    m, n = components[0].shape
    img = np.zeros((m, n, 3), dtype=np.complex128)
    for channel_index in range(3):
        value = np.zeros((m, n), dtype=np.complex128)
        for coeff, component in zip(D[channel_index], components, strict=True):
            value = value + coeff * component
        img[:, :, channel_index] = value
    return img


def least_square(
    train_img: list[np.ndarray],
    cfa: dict,
    Nfilt: int = 21,
    progress_desc: str = "Training",
    show_progress: bool = True,
) -> tuple[list[np.ndarray], ...]:
    MS = 96
    MS2 = MS * MS
    frame = 11
    Nfiltp = (Nfilt - 1) // 2
    NT = Nfilt * Nfilt

    pcfa = cfa["pcfa"]
    M = cfa["M"]
    specs = _chroma_specs(cfa)
    m, n, _ = train_img[0].shape
    NBLK1 = int(np.fix((m - 2 * frame) / MS))
    NBLK2 = int(np.fix((n - 2 * frame) / MS))
    modulation_bank = [modulation_functions(m, n, locations) for locations, _, _ in specs]

    ATf = [[np.zeros((NT,), dtype=np.complex128) for _ in coeffs] for _, _, coeffs in specs]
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
        components = multiplex(img, M)
        chroma_components = components[1:]

        chroma_modulated_sets: list[list[np.ndarray]] = []
        for chroma, (_, is_conj_flags, coeffs), modulations in zip(chroma_components, specs, modulation_bank, strict=True):
            modulated_group: list[np.ndarray] = []
            for modulation, is_conj, coeff in zip(modulations, is_conj_flags, coeffs, strict=True):
                base = np.conj(chroma) if is_conj else chroma
                modulated_group.append((base * modulation) * coeff)
            chroma_modulated_sets.append(modulated_group)

        for b1 in range(NBLK1):
            row_start = frame + b1 * MS
            row_end = frame + (b1 + 1) * MS
            for b2 in range(NBLK2):
                col_start = frame + b2 * MS
                col_end = frame + (b2 + 1) * MS

                target_vectors = [
                    [np.reshape(item[row_start:row_end, col_start:col_end], MS2, order="F") for item in modulated_group]
                    for modulated_group in chroma_modulated_sets
                ]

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
                for chroma_index, chroma_vectors in enumerate(target_vectors):
                    for redundant_index, vector in enumerate(chroma_vectors):
                        ATf[chroma_index][redundant_index] = ATf[chroma_index][redundant_index] + AT @ vector
                ATA = ATA + AT @ A

    filters: list[list[np.ndarray]] = []
    for chroma_vectors in ATf:
        one_chroma_filters: list[np.ndarray] = []
        for target in chroma_vectors:
            coeff_vector = np.linalg.lstsq(ATA, target, rcond=None)[0]
            one_chroma_filters.append(np.conj(np.reshape(coeff_vector, (Nfilt, Nfilt), order="F").T))
        filters.append(one_chroma_filters)
    return tuple(filters)


def demosaick(img_mosaicked: np.ndarray, cfa: dict, *filters: list[np.ndarray]) -> np.ndarray:
    specs = _chroma_specs(cfa)
    if len(filters) != len(specs):
        raise ValueError(f"Expected {len(specs)} chroma filter groups, got {len(filters)}.")

    M = cfa["M"]
    m, n = img_mosaicked.shape
    modulation_bank = [modulation_functions(m, n, locations) for locations, _, _ in specs]

    chroma_estimates: list[np.ndarray] = []
    for filter_group, (_, is_conj_flags, coeffs), modulations in zip(filters, specs, modulation_bank, strict=True):
        filtered_group = [convolve2d(img_mosaicked, filt, mode="same") for filt in filter_group]
        chroma_candidates: list[np.ndarray] = []
        for filtered, modulation, coeff, is_conj in zip(filtered_group, modulations, coeffs, is_conj_flags, strict=True):
            estimate = (filtered * modulation) / coeff
            if is_conj:
                estimate = np.conj(estimate)
            chroma_candidates.append(estimate)
        chroma = np.zeros_like(chroma_candidates[0])
        for candidate in chroma_candidates:
            chroma = chroma + candidate / len(chroma_candidates)
        chroma_estimates.append(np.conj(chroma))

    non_L = np.zeros((m, n), dtype=np.complex128)
    for chroma, (_, is_conj_flags, coeffs), modulations in zip(chroma_estimates, specs, modulation_bank, strict=True):
        for modulation, is_conj, coeff in zip(modulations, is_conj_flags, coeffs, strict=True):
            chroma_modulated = np.conj(chroma) if is_conj else chroma
            non_L = non_L + (chroma_modulated * modulation) * coeff

    L = img_mosaicked - non_L
    img_estimated = demultiplex([L, *chroma_estimates], M)
    return matlab_uint8(np.real(img_estimated))