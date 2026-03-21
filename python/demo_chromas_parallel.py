from __future__ import annotations

import argparse
import importlib
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import freeze_support, get_context
from pathlib import Path
from queue import Empty
from typing import Any


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from tqdm.auto import tqdm

from common import ROOT, RESULTS_DIR, ensure_dir, load_cfa_by_name, write_image


BASE_DIR = Path(__file__).resolve().parent
WORKER_CONTEXT: dict[str, Any] = {}
STATUS_QUEUE: Any = None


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
    parser.add_argument("--workers", type=int, default=None)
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


def load_dataset(pipeline: dict[str, object], dataset_name: str) -> list[np.ndarray]:
    if dataset_name == "kodak":
        return pipeline["getdata"](str(ROOT / "dataset" / "kodak"))
    return pipeline["getdata_low"](str(ROOT / "dataset" / "low_light"))


def init_worker_context(
    chromas: int,
    cfa_name: str,
    dataset_name: str,
    bounder_size: int,
    output_folder: str,
    status_queue: Any,
) -> None:
    global STATUS_QUEUE

    pipeline = load_pipeline(chromas)
    cfa = load_cfa_by_name(cfa_name)
    img_gt = load_dataset(pipeline, dataset_name)
    STATUS_QUEUE = status_queue
    WORKER_CONTEXT.clear()
    WORKER_CONTEXT.update(
        {
            "chromas": chromas,
            "cfa_name": cfa_name,
            "dataset_name": dataset_name,
            "bounder_size": bounder_size,
            "output_folder": Path(output_folder),
            "pipeline": pipeline,
            "cfa": cfa,
            "img_gt": img_gt,
        }
    )
    if STATUS_QUEUE is not None:
        STATUS_QUEUE.put(("worker_ready", os.getpid(), len(img_gt)))


def process_single_image(i_img: int) -> tuple[int, float]:
    pipeline = WORKER_CONTEXT["pipeline"]
    cfa = WORKER_CONTEXT["cfa"]
    img_gt = WORKER_CONTEXT["img_gt"]
    dataset_name = WORKER_CONTEXT["dataset_name"]
    bounder_size = WORKER_CONTEXT["bounder_size"]
    output_folder = WORKER_CONTEXT["output_folder"]

    if STATUS_QUEUE is not None:
        STATUS_QUEUE.put(("image_start", os.getpid(), i_img + 1, len(img_gt)))

    this_train = img_gt[:i_img] + img_gt[i_img + 1 :]
    trained = pipeline["least_square"](
        this_train,
        cfa,
        progress_desc=f"Train for test image {i_img + 1}",
        show_progress=False,
    )

    this_gt = img_gt[i_img]
    img_mosaicked = pipeline["mosaick"](this_gt, cfa["pcfa"])
    this_estimated = pipeline["demosaick"](img_mosaicked, cfa, *trained)
    cpsnr = float(pipeline["compute_cpsnr"](this_estimated, this_gt, bounder_size))

    if dataset_name == "kodak":
        write_image(output_folder / f"kodim{i_img + 1:02d}.png", this_estimated)
    else:
        write_image(output_folder / f"low{i_img + 1:02d}.png", this_estimated)

    if STATUS_QUEUE is not None:
        STATUS_QUEUE.put(("image_done", os.getpid(), i_img + 1, cpsnr))

    return i_img, cpsnr


def run_parallel(
    workers: int,
    chromas: int,
    cfa_name: str,
    dataset_name: str,
    bounder_size: int,
    output_folder: Path,
    image_count: int,
) -> np.ndarray:
    cpsnr = np.zeros((image_count + 1,), dtype=np.float64)
    context = get_context("spawn")
    status_queue = context.Queue()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=init_worker_context,
        initargs=(chromas, cfa_name, dataset_name, bounder_size, str(output_folder), status_queue),
    ) as executor:
        future_map = {executor.submit(process_single_image, i_img): i_img for i_img in range(image_count)}
        progress = tqdm(total=image_count, desc="Testing images")
        pending = set(future_map)
        completed = 0
        active_images: set[int] = set()
        while pending:
            done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)

            while True:
                try:
                    message = status_queue.get_nowait()
                except Empty:
                    break

                tag = message[0]
                if tag == "worker_ready":
                    _, pid, worker_image_count = message
                    tqdm.write(f"Worker {pid} ready, image_count={worker_image_count}")
                elif tag == "image_start":
                    _, pid, image_index, total_images = message
                    active_images.add(image_index)
                    progress.set_postfix(active=len(active_images), last_start=f"{image_index}/{total_images}")
                    tqdm.write(f"Worker {pid} started image {image_index}/{total_images}")
                elif tag == "image_done":
                    _, pid, image_index, psnr_value = message
                    active_images.discard(image_index)
                    progress.set_postfix(active=len(active_images), last_done=f"{image_index}", cpsnr=f"{psnr_value:.4f}")
                    tqdm.write(f"Worker {pid} finished image {image_index}, cpsnr={psnr_value:.4f}")

            for future in done:
                i_img, psnr_value = future.result()
                cpsnr[i_img] = psnr_value
                completed += 1
                progress.update(1)
                progress.set_postfix(completed=f"{completed}/{image_count}", active=len(active_images), last=f"img {i_img + 1}", cpsnr=f"{psnr_value:.4f}")
        progress.close()
    return cpsnr


def run_sequential(
    pipeline: dict[str, object],
    cfa: dict[str, np.ndarray],
    img_gt: list[np.ndarray],
    dataset_name: str,
    bounder_size: int,
    output_folder: Path,
) -> np.ndarray:
    cpsnr = np.zeros((len(img_gt) + 1,), dtype=np.float64)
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
        if dataset_name == "kodak":
            write_image(output_folder / f"kodim{i_img + 1:02d}.png", this_estimated)
        else:
            write_image(output_folder / f"low{i_img + 1:02d}.png", this_estimated)

        outer_progress.set_postfix(cpsnr=f"{cpsnr[i_img]:.4f}")
    return cpsnr


def main() -> np.ndarray:
    args = parse_args()
    pipeline = load_pipeline(args.chromas)
    cfa_name = args.cfa_name or pipeline["default_cfa_name"]
    dataset_name = args.dataset_name
    workers = args.workers or max(1, (os.cpu_count() or 1) - 1)

    bounder_size = 0
    output_folder = RESULTS_DIR / dataset_name / cfa_name
    log_path = output_folder / "log.txt"
    ensure_dir(output_folder)

    cfa = load_cfa_by_name(cfa_name)
    norm2_invM = np.linalg.norm(np.linalg.pinv(cfa["M"]), 2)
    print(f"{cfa_name} CFA: ||M^{{-1}}||_2 = {norm2_invM:g}")

    img_gt = load_dataset(pipeline, dataset_name)
    print(f"Dataset: {dataset_name}, image_count={len(img_gt)}")

    if workers > 1:
        print(f"Running with {workers} worker processes.")
        cpsnr = run_parallel(
            workers=workers,
            chromas=args.chromas,
            cfa_name=cfa_name,
            dataset_name=dataset_name,
            bounder_size=bounder_size,
            output_folder=output_folder,
            image_count=len(img_gt),
        )
    else:
        print("Running sequentially with 1 worker.")
        cpsnr = run_sequential(pipeline, cfa, img_gt, dataset_name, bounder_size, output_folder)

    log_lines = [f"{i_img + 1}:cpsnr={cpsnr[i_img]:g}" for i_img in range(len(img_gt))]
    cpsnr[-1] = np.mean(cpsnr[:-1])
    avg_message = f"Avg. CPSNR of {cfa_name} CFA on the {dataset_name} dataset:{cpsnr[-1]:g}!"
    print(avg_message)
    log_lines.append(avg_message)
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return cpsnr


if __name__ == "__main__":
    freeze_support()
    main()
