from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigNode(dict):
    """Dictionary with attribute access."""

    def __init__(self, value: dict[str, Any]):
        super().__init__()
        for key, item in value.items():
            self[key] = self._wrap(item)

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._wrap(value)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(item) for item in value]
        return value

    def to_dict(self) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in self.items():
            if isinstance(value, ConfigNode):
                output[key] = value.to_dict()
            elif isinstance(value, list):
                output[key] = [
                    item.to_dict() if isinstance(item, ConfigNode) else item
                    for item in value
                ]
            else:
                output[key] = value
        return output


def load_config(path: str | Path) -> ConfigNode:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    cfg = ConfigNode(data)
    cfg.config_path = str(config_path.resolve())
    return cfg


def dump_config(cfg: ConfigNode | dict[str, Any], path: str | Path) -> None:
    cfg_dict = cfg.to_dict() if isinstance(cfg, ConfigNode) else cfg
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg_dict, handle, sort_keys=False)


def resolve_path(path: str | Path, base_dir: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (Path(base_dir) / candidate).resolve()
