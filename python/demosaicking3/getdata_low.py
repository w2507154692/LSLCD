from __future__ import annotations

from pathlib import Path

from common import read_image_rgb


def getdata_low(datafolder: str) -> list:
    folder = Path(datafolder)
    img_org = []
    for idata in range(1, 11):
        imname = folder / f"low{idata:02d}.png"
        img_org.append(read_image_rgb(imname))
    return img_org
