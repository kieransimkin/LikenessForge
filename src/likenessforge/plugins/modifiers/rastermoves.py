"""Built-in repair modifiers backed exclusively by RasterMoves."""
from __future__ import annotations

import math
import re
from dataclasses import replace
from io import BytesIO

from PIL import Image

from likenessforge import raster_backend as backend
from likenessforge.plugins.base import ImageModifier, PluginInfo


class RasterMovesModifier(ImageModifier):
    raster_model = "sd15"
    raster_mode = "repaint"
    supports_reference_images = False
    supports_negative_prompt = True
    supports_strength = True
    default_steps = 24
    default_guidance = 6.0
    fixed_guidance = None
    supported_low_vram_profiles = ("auto", "off", "cpu_offload", "sequential")
    _allowed = frozenset({
        "steps", "guidance", "strength", "device", "precision", "offload", "low_vram",
        "working_edge", "vram_gb", "offline", "progress_callback", "cancelled", "backend",
    })

    def __init__(self, store, **options):
        super().__init__(store, **options)
        self.last_report = None

    def prepare_model(self):
        self._validate_options(self.options)
        return backend.prepare_model(self.store, self.raster_model, self.raster_mode, self.options)

    def is_model_cached(self):
        return backend.is_model_cached(self.store, self.raster_model, self.raster_mode, self.options)

    def _validate_options(self, options):
        backend.validate_recipe_options(options)
        unknown = set(options) - self._allowed
        if unknown:
            raise ValueError(f"Unsupported RasterMoves modifier options: {', '.join(sorted(unknown))}")
        if options.get("backend", "diffusers") != "diffusers":
            raise ValueError("LikenessForge identity adapters use the RasterMoves diffusers backend.")
        if options.get("vram_gb", 0.0) != 0:
            raise ValueError(
                "An explicit VRAM budget needs RasterMoves' native backend. "
                "For identity repair choose low_vram or offload and working_edge instead."
            )
        profile = options.get("low_vram", "auto")
        if profile not in {None, True, False, "auto", "off", "cpu_offload", "sequential"}:
            raise ValueError("Use low_vram=auto, off, cpu_offload or sequential.")
        if self.raster_model == backend.KLEIN_MODEL and profile == "sequential":
            raise ValueError("Klein GGUF needs group offload; choose low_vram=auto or cpu_offload.")
        device = options.get("device") or "auto"
        if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", device):
            raise ValueError("Choose device auto, cpu, mps, cuda or cuda:N.")
        if "offline" in options and not isinstance(options["offline"], bool):
            raise ValueError("offline must be true or false")
        for name in ("cancelled", "progress_callback"):
            if options.get(name) is not None and not callable(options[name]):
                raise ValueError(f"{name} must be a callback")

    def _offload(self, options, device):
        if options.get("offload") is not None:
            return options["offload"]
        profile = options.get("low_vram", "auto")
        if profile in {None, False, "off"}:
            return "none"
        if self.raster_model == backend.KLEIN_MODEL:
            return "group"
        if device in {"cpu", "mps"}:
            return "none"
        return "sequential" if profile == "sequential" else "model"

    def _options(self, request):
        backend.require_runtime()
        from rastermoves.diffusion import DiffusionOptions

        settings = {**self.options, **request.options}
        self._validate_options(settings)
        if request.reference_images:
            raise ValueError(
                "RasterMoves 0.8.1 accepts the source face crop, but no additional identity reference "
                "images during repair. Remove --reference and use those photos to train an identity LoRA."
            )
        if not isinstance(request.image, Image.Image) or not isinstance(request.mask, Image.Image):
            raise TypeError("Repair needs a PIL source image and mask")
        if request.image.size != request.mask.size:
            raise ValueError("The face mask must have the same dimensions as the source crop")
        if not request.mask.convert("L").point(lambda p: 255 if p >= 128 else 0).getbbox():
            raise ValueError("The face mask must select at least one white pixel")
        negative = request.negative_prompt or ""
        if not self.supports_negative_prompt and negative.strip():
            raise ValueError("The RasterMoves Klein recipe does not support negative prompt text; use an empty prompt.")
        if not self.supports_strength and settings.get("strength") is not None:
            raise ValueError("Klein uses source-image conditioning; remove the strength option.")
        if (isinstance(request.lora_scale, bool) or not isinstance(request.lora_scale, (float, int))
                or not math.isfinite(request.lora_scale)):
            raise ValueError("LoRA scale must be a finite number")
        device = settings.get("device") or "auto"
        options = DiffusionOptions(
            mode=self.raster_mode, model=self.raster_model, prompt=request.prompt,
            negative_prompt=negative, seed=request.seed,
            steps=settings.get("steps", self.default_steps),
            guidance=settings.get("guidance", self.default_guidance),
            strength=settings.get("strength", 0.58) if self.supports_strength else None,
            device=device, precision=settings.get("precision", "auto"),
            offload=self._offload(settings, device), backend="diffusers",
            working_edge=settings.get("working_edge", self.preferred_size),
            vram_gb=settings.get("vram_gb", 0.0),
        )
        options.validate()
        return options, settings

    def validate_request(self, request):
        """Cheap validation for frontends/wizards, before acquiring any assets."""
        self._options(request)

    def modify(self, request):
        self.last_report = None
        options, settings = self._options(request)
        backend.check_cancelled(settings)
        from rastermoves.diffusion import render

        # RasterMoves' SD auto profile means no offload. Resolve the device only
        # on use, never while refreshing the model-status panel.
        if options.device == "auto" and self.raster_model != backend.KLEIN_MODEL:
            try:
                import torch
                from rastermoves.refinement.diffusers_backend import select_device
            except ImportError as exc:
                raise RuntimeError("Install inference dependencies with `uv sync --extra all`.") from exc
            device, _ = select_device(torch, "auto", options.precision)
            options = replace(options, device=device, offload=self._offload(settings, device))
        options = replace(options, loras=backend.lora_selection(
            self.store, request.lora, request.lora_scale, self.raster_model, self.raster_mode,
            offline=settings.get("offline", False),
        )).validate()
        backend.preflight_directory(self.store.rastermoves_cache)
        report_progress = backend.progress_callback(
            self.store, self.info.model_id, settings.get("progress_callback"),
        )
        # File-like inputs keep private face crops in memory. Only an explicit
        # debug trace writes intermediate images in LikenessForge.
        with BytesIO() as source, BytesIO() as mask:
            request.image.convert("RGB").save(source, format="PNG")
            request.mask.convert("L").save(mask, format="PNG")
            source.seek(0)
            mask.seek(0)
            generated, report = render(
                options, source=source, mask=mask if self.raster_mode == "repaint" else None,
                cache_dir=self.store.rastermoves_cache, offline=settings.get("offline", False),
                progress=report_progress, cancelled=settings.get("cancelled"),
            )
            if not isinstance(generated, Image.Image) or generated.size != request.image.size:
                raise RuntimeError("RasterMoves returned an unexpected face image or dimensions")
            result = generated.convert("RGB").copy()
        backend.check_cancelled(settings)
        self.last_report = report
        backend.remember_assets(self.store, self.raster_model, self.raster_mode, report.get("component", {}))
        return result


class SD15InpaintModifier(RasterMovesModifier):
    info = PluginInfo(
        name="sd15-inpaint-lowvram",
        description="RasterMoves SD 1.5 masked repaint with CUDA model CPU offload.",
        model_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        preferred_size=512, low_vram=True,
        license_note="CreativeML OpenRAIL-M; see model card.", lora_family="sd15",
    )


class SDXLInpaintModifier(RasterMovesModifier):
    raster_model = "sdxl"
    info = PluginInfo(
        name="sdxl-inpaint",
        description="RasterMoves SDXL masked repaint with CUDA model CPU offload.",
        model_id="diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        preferred_size=1024, low_vram=True,
        license_note="OpenRAIL++; see model card.", lora_family="sdxl",
    )


class Flux2KleinModifier(RasterMovesModifier):
    raster_model = backend.KLEIN_MODEL
    raster_mode = "edit"
    supports_negative_prompt = False
    supports_strength = False
    default_steps = 4
    default_guidance = 1.0
    fixed_guidance = 1.0
    supported_low_vram_profiles = ("auto", "off", "cpu_offload")
    info = PluginInfo(
        name="flux2-klein-4b",
        description="RasterMoves distilled FLUX.2 Klein 4B Q5_K_S source-crop editing and trained adapters.",
        model_id="black-forest-labs/FLUX.2-klein-4B",
        preferred_size=1024, low_vram=False,
        license_note="Apache-2.0 for the 4B checkpoint.", lora_family="flux2-klein",
    )


class Flux2KleinLowVRAMModifier(Flux2KleinModifier):
    info = PluginInfo(
        name="flux2-klein-4b-lowvram",
        description="RasterMoves Klein 4B Q5_K_S with group CPU offload and a 768px crop.",
        model_id="black-forest-labs/FLUX.2-klein-4B",
        preferred_size=768, low_vram=True,
        license_note="Apache-2.0 for the 4B checkpoint; memory fit depends on runtime/hardware.",
        lora_family="flux2-klein",
    )
