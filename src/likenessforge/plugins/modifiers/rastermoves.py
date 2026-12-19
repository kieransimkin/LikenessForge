"""Built-in repair modifiers backed exclusively by RasterMoves."""
from __future__ import annotations

import math
import re
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

from PIL import Image

from likenessforge import raster_backend as backend
from likenessforge.conditioning import controlnet_selections, load_rgb_image, validate_control_image
from likenessforge.plugins.base import ImageModifier, PluginInfo


class RasterMovesModifier(ImageModifier):
    raster_model = "sd15"
    raster_mode = "repaint"
    supports_reference_images = True
    supports_controlnets = True
    supports_reference_scale = True
    supports_negative_prompt = True
    supports_strength = True
    default_steps = 24
    default_guidance = 6.0
    fixed_guidance = None
    supported_low_vram_profiles = ("auto", "off", "cpu_offload", "sequential")
    _allowed = frozenset({
        "steps", "guidance", "strength", "device", "precision", "offload", "low_vram",
        "working_edge", "vram_gb", "offline", "progress_callback", "cancelled", "backend",
        "controlnets", "reference_adapter", "reference_scale",
    })

    def __init__(self, store, **options):
        super().__init__(store, **options)
        self.last_report = None

    def prepare_model(self):
        backend.require_runtime()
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

    def _conditioning(self, settings, reference_images):
        """Resolve image guidance using RasterMoves' public compatibility rules."""
        from rastermoves.conditioning import validate_conditioning_options
        from rastermoves.diffusion import validate_conditioning_inputs

        controls = controlnet_selections(settings)
        adapter = settings.get("reference_adapter")
        scale = settings.get("reference_scale", 0.6)
        references = reference_images if reference_images is not None else ()
        if not references and (adapter is not None or "reference_scale" in settings):
            raise ValueError("Reference adapter/scale settings require at least one reference image.")
        if references and self.raster_model in {"sd15", "sdxl"}:
            if adapter is None:
                adapter = f"{self.raster_model}-plus-face"
        elif references and (adapter is not None or "reference_scale" in settings):
            raise ValueError("Klein uses native reference images without an IP-Adapter or reference scale.")
        selection = SimpleNamespace(
            model=self.raster_model, mode=self.raster_mode, backend="diffusers",
            device=settings.get("device") or "auto", vram_gb=0,
            controlnets=controls, reference_adapter=adapter, reference_scale=scale,
        )
        validate_conditioning_options(selection)
        # Count/capability validation does not open images or acquire any models.
        validate_conditioning_inputs(selection, [None] * len(controls), references)
        return controls, adapter, scale

    def validate_conditioning_inputs(self, *, reference_images=None, options=None):
        """Validate frontend/config inputs before detection or training starts."""
        backend.require_runtime()
        from rastermoves.errors import UpscaleError

        settings = {**self.options, **(options or {})}
        self._validate_options(settings)
        try:
            self._conditioning(settings, reference_images)
        except UpscaleError as exc:
            raise ValueError(str(exc)) from exc

    def _offload(self, options, device, *, conditioned=False):
        if options.get("offload") is not None:
            return options["offload"]
        profile = options.get("low_vram", "auto")
        if profile in {None, False, "off"}:
            return "none"
        if self.raster_model == backend.KLEIN_MODEL:
            return "group"
        if device in {"cpu", "mps"}:
            return "none"
        return "sequential" if profile == "sequential" or (conditioned and profile in {"auto", True}) else "model"

    def _options(self, request):
        backend.require_runtime()
        from rastermoves.diffusion import DiffusionOptions, validate_conditioning_inputs

        settings = {**self.options, **request.options}
        self._validate_options(settings)
        controls, adapter, reference_scale = self._conditioning(settings, request.reference_images)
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
            offload=self._offload(settings, device, conditioned=bool(controls or request.reference_images)),
            backend="diffusers", controlnets=controls,
            reference_adapter=adapter, reference_scale=reference_scale,
            working_edge=settings.get("working_edge", self.preferred_size),
            vram_gb=settings.get("vram_gb", 0.0),
        )
        options.validate()
        validate_conditioning_inputs(options, request.control_images, request.reference_images)
        for control in request.control_images:
            if not isinstance(control, Image.Image) or control.size != request.image.size:
                raise ValueError("Control images must be Pillow images matching the prepared source crop dimensions.")
            validate_control_image(control)
        for reference in request.reference_images:
            # Decode/validate independently before LoRA acquisition or a training
            # wizard's first expensive run. The caller retains its original.
            with load_rgb_image(reference):
                pass
        return options, settings

    def validate_request(self, request):
        """Cheap validation for frontends/wizards, before acquiring any assets."""
        self._options(request)

    def modify(self, request):
        self.last_report = None
        options, settings = self._options(request)
        backend.check_cancelled(settings)
        from rastermoves.diffusion import render

        # Resolve the device only on use. Conditioned SD uses sequential CUDA
        # offload in Auto; ordinary repair retains its model-offload profile.
        if options.device == "auto" and self.raster_model != backend.KLEIN_MODEL:
            try:
                import torch
                from rastermoves.refinement.diffusers_backend import select_device
            except ImportError as exc:
                raise RuntimeError("Install inference dependencies with `uv sync --extra all`.") from exc
            device, _ = select_device(torch, "auto", options.precision)
            options = replace(options, device=device, offload=self._offload(
                settings, device, conditioned=bool(options.controlnets or request.reference_images),
            ))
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
                control_images=request.control_images, reference_images=request.reference_images,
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
        description="RasterMoves SD 1.5 repaint with ControlNet, reference portraits and CPU offload.",
        model_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        preferred_size=512, low_vram=True,
        license_note="CreativeML OpenRAIL-M; see model card.", lora_family="sd15",
    )


class SDXLInpaintModifier(RasterMovesModifier):
    raster_model = "sdxl"
    info = PluginInfo(
        name="sdxl-inpaint",
        description="RasterMoves SDXL repaint with ControlNet, reference portraits and CPU offload.",
        model_id="diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        preferred_size=1024, low_vram=True,
        license_note="OpenRAIL++; see model card.", lora_family="sdxl",
    )


class Flux2KleinModifier(RasterMovesModifier):
    raster_model = backend.KLEIN_MODEL
    raster_mode = "edit"
    supports_negative_prompt = False
    supports_strength = False
    supports_controlnets = False
    supports_reference_scale = False
    default_steps = 4
    default_guidance = 1.0
    fixed_guidance = 1.0
    supported_low_vram_profiles = ("auto", "off", "cpu_offload")
    info = PluginInfo(
        name="flux2-klein-4b",
        description="RasterMoves Klein 4B Q5_K_S editing with ordered identity references and trained adapters.",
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
