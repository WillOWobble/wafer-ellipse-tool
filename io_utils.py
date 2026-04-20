from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image

from config_schema import AppConfig, RectRoi, CircleRoi, MaskRect, DetectParams


def load_image_pil(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def save_config_json(path: str, config: AppConfig) -> None:
    data = asdict(config)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_config_json(path: str) -> AppConfig:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))

    crop = RectRoi(**data.get("crop_roi", {}))
    wafer = CircleRoi(**data.get("wafer_roi", {}))
    masks = [MaskRect(**m) for m in data.get("masks", [])]
    params = DetectParams(**data.get("params", {}))

    cfg = AppConfig(
        image_path=data.get("image_path", ""),
        crop_roi=crop,
        wafer_roi=wafer,
        masks=masks,
        params=params,
    )
    return cfg