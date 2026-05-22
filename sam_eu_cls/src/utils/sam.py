from __future__ import annotations

import logging
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import torch

from src.utils.config import resolve_path

LOGGER = logging.getLogger(__name__)

SAM_CHECKPOINT_URLS = {
    "default": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
    "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
    "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
}


def ensure_sam_checkpoint(model_type: str, checkpoint_path: str | Path) -> Path:
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists():
        return checkpoint_path

    if model_type not in SAM_CHECKPOINT_URLS:
        raise ValueError(
            f"Unsupported SAM model_type={model_type}. "
            f"Known types: {sorted(SAM_CHECKPOINT_URLS)}"
        )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    download_url = SAM_CHECKPOINT_URLS[model_type]
    LOGGER.info("SAM checkpoint missing. Downloading %s to %s", download_url, checkpoint_path)

    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=".pth.tmp",
        dir=checkpoint_path.parent,
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)

    try:
        with urllib.request.urlopen(download_url) as response:
            with temp_path.open("wb") as output_file:
                shutil.copyfileobj(response, output_file)
        temp_path.replace(checkpoint_path)
    except (urllib.error.URLError, OSError) as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(
            "Failed to auto-download SAM checkpoint. "
            f"Attempted URL: {download_url}. "
            f"Set `sam.checkpoint` to an existing local file or retry with internet access. "
            f"Original error: {exc}"
        ) from exc

    LOGGER.info("Downloaded SAM checkpoint to %s", checkpoint_path)
    return checkpoint_path


def build_sam_mask_generator(cfg, project_root: str | Path, device: torch.device):
    repo_path = resolve_path(cfg.sam.repo_path, project_root)
    checkpoint_path = resolve_path(cfg.sam.checkpoint, project_root)

    if not repo_path.exists():
        raise FileNotFoundError(f"SAM repo path does not exist: {repo_path}")
    checkpoint_path = ensure_sam_checkpoint(
        model_type=cfg.sam.model_type,
        checkpoint_path=checkpoint_path,
    )

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[cfg.sam.model_type](checkpoint=str(checkpoint_path))
    sam.to(device)
    sam.eval()
    for parameter in sam.parameters():
        parameter.requires_grad = False

    generator = SamAutomaticMaskGenerator(
        model=sam,
        **cfg.sam.mask_generator.to_dict(),
    )
    return sam, generator
