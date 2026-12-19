from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PluginSelection:
    name: str
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForgeConfig:
    detector: PluginSelection = field(default_factory=lambda: PluginSelection("opencv-yunet"))
    segmenter: PluginSelection = field(default_factory=lambda: PluginSelection("soft-face"))
    modifier: PluginSelection = field(default_factory=lambda: PluginSelection("sd15-inpaint-lowvram"))
    trainer: PluginSelection = field(default_factory=lambda: PluginSelection("sd15-lora"))
    low_vram: str = "auto"
    crop_margin: float = 0.55
    feather: int = 32
    blend: str = "alpha"
    prompt: str = (
        "repair only the face so it matches the trained identity; preserve expression, pose, age, "
        "lighting, skin texture, hair, camera perspective and surrounding image"
    )
    negative_prompt: str = "different person, distorted face, asymmetry, extra eyes, waxy skin"
    _explicit_negative_prompt: bool = field(default=False, init=False, repr=False)


def modifier_negative_prompt(modifier, config: ForgeConfig, supplied: str | None = None) -> str:
    """Use model defaults without discarding an explicitly configured prompt."""
    if supplied is not None:
        return supplied
    if config._explicit_negative_prompt or getattr(modifier, "supports_negative_prompt", True):
        return config.negative_prompt
    return ""


def validate_modifier_inputs(modifier, *, reference_images=None, negative_prompt=None, options=None) -> None:
    """Reject unsupported inputs before detection, segmentation or generation starts.

    Capability defaults preserve the existing contract for external modifiers.
    RasterMoves adapters declare their supported inputs explicitly.
    """
    if reference_images and not getattr(modifier, "supports_reference_images", True):
        raise ValueError("The selected modifier does not support additional identity reference images.")
    settings = {**getattr(modifier, "options", {}), **(options or {})}
    conditioning_validator = getattr(modifier, "validate_conditioning_inputs", None)
    if callable(conditioning_validator):
        conditioning_validator(reference_images=reference_images, options=options)
    elif settings.get("controlnets"):
        raise ValueError("The selected modifier does not support ControlNet guides.")
    if negative_prompt and not getattr(modifier, "supports_negative_prompt", True):
        raise ValueError("The selected RasterMoves model does not support a negative prompt; leave it empty.")
    if settings.get("strength") is not None and not getattr(modifier, "supports_strength", True):
        raise ValueError("The selected RasterMoves model uses reference conditioning; inpaint strength does not apply.")


def validate_training_pair(trainer, modifier) -> None:
    """Reject a known incompatible training/validation pair before training."""
    if trainer.info.lora_family != modifier.info.lora_family:
        raise ValueError(
            f"trainer family {trainer.info.lora_family!r} does not match validation modifier family "
            f"{modifier.info.lora_family!r}"
        )
    trainer_model = getattr(trainer, "raster_model", getattr(trainer, "model", None))
    modifier_model = getattr(modifier, "raster_model", None)
    if trainer_model and modifier_model and trainer_model != modifier_model:
        raise ValueError(
            f"RasterMoves trainer model {trainer_model!r} does not match validation model {modifier_model!r}. "
            "Choose matching training and repair models."
        )


def _selection(value: Any, default: str) -> PluginSelection:
    if value is None:
        return PluginSelection(default)
    if isinstance(value, str):
        return PluginSelection(value)
    if isinstance(value, dict):
        return PluginSelection(value.get("name", default), dict(value.get("options", {})))
    raise TypeError(f"Invalid plugin selection: {value!r}")


def load_config(path: str | Path | None) -> ForgeConfig:
    cfg = ForgeConfig()
    if not path:
        return cfg
    p = Path(path)
    if p.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    elif p.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10 remains supported.
            import tomli as tomllib

        data = tomllib.loads(p.read_text(encoding="utf-8"))
    else:
        raise ValueError("Config must be .yaml, .yml, .json or .toml")
    plugins = data.get("plugins", data)
    cfg.detector = _selection(plugins.get("detector"), cfg.detector.name)
    cfg.segmenter = _selection(plugins.get("segmenter"), cfg.segmenter.name)
    cfg.modifier = _selection(plugins.get("modifier"), cfg.modifier.name)
    cfg.trainer = _selection(plugins.get("trainer"), cfg.trainer.name)
    for key in ("low_vram", "crop_margin", "feather", "blend", "prompt", "negative_prompt"):
        if key in data:
            setattr(cfg, key, data[key])
    cfg._explicit_negative_prompt = "negative_prompt" in data
    return cfg
