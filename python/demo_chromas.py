from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from tqdm.auto import tqdm

from common import ROOT, RESULTS_DIR, ensure_dir, load_cfa_by_name, write_image


BASE_DIR = Path(__file__).resolve().parent


PIPELINE_CONFIGS = {
    2: {
        "directory": "demosaicking",
        "default_cfa_name": "ours",
        "least_square_module": "least_square",
        "least_square_symbol": "least_square",
        "demosaick_module": "demosaick",
        "demosaick_symbol": "demosaick",
    },
    3: {
        "directory": "demosaicking3",
        "default_cfa_name": "ours3",
        "least_square_module": "least_square3",
        "least_square_symbol": "least_square3",
        "demosaick_module": "demosaick3",
        "demosaick_symbol": "demosaick3",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chromas", type=int, choices=(2, 3), default=2)
    parser.add_argument("--cfa_name", default=None)
    parser.add_argument("--dataset_name", default="kodak")
    return parser.parse_args()


def load_pipeline(chromas: int) -> dict[str, object]:
    config = PIPELINE_CONFIGS[chromas]
    pipeline_dir = BASE_DIR / config["directory"]
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))

    compute_cpsnr_module = importlib.import_module("compute_cpsnr")
    getdata_module = importlib.import_module("getdata")
    getdata_low_module = importlib.import_module("getdata_low")
    mosaick_module = importlib.import_module("mosaick")
    least_square_module = importlib.import_module(config["least_square_module"])
    demosaick_module = importlib.import_module(config["demosaick_module"])

    return {
        "compute_cpsnr": getattr(compute_cpsnr_module, "compute_cpsnr"),
        "getdata": getattr(getdata_module, "getdata"),
        "getdata_low": getattr(getdata_low_module, "getdata_low"),
        "mosaick": getattr(mosaick_module, "mosaick"),
        "least_square": getattr(least_square_module, config["least_square_symbol"]),
        "demosaick": getattr(demosaick_module, config["demosaick_symbol"]),
        "default_cfa_name": config["default_cfa_name"],
    }


def main() -> np.ndarray:
    args = parse_args()
    pipeline = load_pipeline(args.chromas)
    cfa_name = args.cfa_name or pipeline["default_cfa_name"]
    dataset_name = args.dataset_name

    bounder_size = 0
    output_folder = RESULTS_DIR / dataset_name / cfa_name
    log_path = output_folder / "log.txt"
    ensure_dir(output_folder)

    cfa = load_cfa_by_name(cfa_name)
    norm2_invM = np.linalg.norm(np.linalg.pinv(cfa["M"]), 2)
    print(f"{cfa_name} CFA: ||M^{{-1}}||_2 = {norm2_invM:g}")

    plt.figure()
    plt.imshow(cfa["pcfa"])
    plt.title(f"{cfa_name}:{norm2_invM:g}")
    plt.axis("off")

    if dataset_name == "kodak":
        img_gt = pipeline["getdata"](str(ROOT / "dataset" / "kodak"))
    else:
        img_gt = pipeline["getdata_low"](str(ROOT / "dataset" / "low_light"))

    cpsnr = np.zeros((len(img_gt) + 1,), dtype=np.float64)
    log_lines: list[str] = []
    outer_progress = tqdm(range(len(img_gt)), desc="Testing images")
    for i_img in outer_progress:
        outer_progress.set_description(f"Testing image {i_img + 1}/{len(img_gt)}")
        print(f"Running test image {i_img + 1}/{len(img_gt)}")
        this_train = img_gt[:i_img] + img_gt[i_img + 1 :]
        trained = pipeline["least_square"](this_train, cfa, progress_desc=f"Train for test image {i_img + 1}")

        this_gt = img_gt[i_img]
        img_mosaicked = pipeline["mosaick"](this_gt, cfa["pcfa"])
        this_estimated = pipeline["demosaick"](img_mosaicked, cfa, *trained)

        cpsnr[i_img] = pipeline["compute_cpsnr"](this_estimated, this_gt, bounder_size)
        print(f"{i_img + 1}:cpsnr={cpsnr[i_img]:g}")
        log_lines.append(f"{i_img + 1}:cpsnr={cpsnr[i_img]:g}")
        if dataset_name == "kodak":
            write_image(output_folder / f"kodim{i_img + 1:02d}.png", this_estimated)
        else:
            write_image(output_folder / f"low{i_img + 1:02d}.png", this_estimated)

        outer_progress.set_postfix(cpsnr=f"{cpsnr[i_img]:.4f}")

    cpsnr[-1] = np.mean(cpsnr[:-1])
    avg_message = f"Avg. CPSNR of {cfa_name} CFA on the {dataset_name} dataset:{cpsnr[-1]:g}!"
    print(avg_message)
    log_lines.append(avg_message)
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return cpsnr


if __name__ == "__main__":
    main()
