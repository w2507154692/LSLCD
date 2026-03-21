from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from tqdm.auto import tqdm

from common import ROOT, RESULTS_DIR, ensure_dir, load_cfa_by_name, write_image


BASE_DIR = Path(__file__).resolve().parent
DEMOSAICKING_DIR = BASE_DIR / "demosaicking3"
if str(DEMOSAICKING_DIR) not in sys.path:
    sys.path.insert(0, str(DEMOSAICKING_DIR))

from compute_cpsnr import compute_cpsnr
from demosaick3 import demosaick3
from getdata import getdata
from getdata_low import getdata_low
from least_square3 import least_square3
from mosaick import mosaick


def main() -> np.ndarray:
    cfa_name = "ours3"
    dataset_name = "kodak"

    bounder_size = 0
    output_folder = RESULTS_DIR / dataset_name / cfa_name
    ensure_dir(output_folder)

    cfa = load_cfa_by_name(cfa_name)
    norm2_invM = np.linalg.norm(np.linalg.pinv(cfa["M"]), 2)
    print(f"{cfa_name} CFA: ||M^{{-1}}||_2 = {norm2_invM:g}")

    plt.figure()
    plt.imshow(cfa["pcfa"])
    plt.title(f"{cfa_name}:{norm2_invM:g}")
    plt.axis("off")

    if dataset_name == "kodak":
        img_gt = getdata(str(ROOT / "dataset" / "kodak"))
    else:
        img_gt = getdata_low(str(ROOT / "dataset" / "low_light"))

    cpsnr = np.zeros((len(img_gt) + 1,), dtype=np.float64)
    outer_progress = tqdm(range(len(img_gt)), desc="Testing images")
    for i_img in outer_progress:
        outer_progress.set_description(f"Testing image {i_img + 1}/{len(img_gt)}")
        print(f"Running test image {i_img + 1}/{len(img_gt)}")
        this_train = img_gt[:i_img] + img_gt[i_img + 1 :]
        hC1, hC2, hC3 = least_square3(this_train, cfa, progress_desc=f"Train for test image {i_img + 1}")

        this_gt = img_gt[i_img]
        img_mosaicked = mosaick(this_gt, cfa["pcfa"])
        this_estimated = demosaick3(img_mosaicked, cfa, hC1, hC2, hC3)

        cpsnr[i_img] = compute_cpsnr(this_estimated, this_gt, bounder_size)
        print(f"{i_img + 1}:cpsnr={cpsnr[i_img]:g}")
        if dataset_name == "kodak":
            write_image(output_folder / f"kodim{i_img + 1:02d}.png", this_estimated)
        else:
            write_image(output_folder / f"low{i_img + 1:02d}.png", this_estimated)

        outer_progress.set_postfix(cpsnr=f"{cpsnr[i_img]:.4f}")

    cpsnr[-1] = np.mean(cpsnr[:-1])
    print(f"Avg. CPSNR of {cfa_name} CFA  on the {dataset_name} dataset:{cpsnr[-1]:g}!")
    return cpsnr


if __name__ == "__main__":
    main()
