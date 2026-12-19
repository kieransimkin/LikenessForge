"""Identity dataset adapters over RasterMoves's canonical training workflow.

LikenessForge prepares the face crops. RasterMoves owns model loading, training,
checkpoint provenance and the finished adapter. The requested output contains a
copy plus a receipt pointing back to that completed RasterMoves run.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from likenessforge.plugins.base import LoraTrainer, PluginInfo


class RasterMovesLoraTrainer(LoraTrainer):
    model: str
    mode: str

    def prepare_model(self):
        from likenessforge import raster_backend

        return raster_backend.prepare_model(self.store, self.model, self.mode, self.options)

    def is_model_cached(self):
        from likenessforge import raster_backend

        return raster_backend.is_model_cached(self.store, self.model, self.mode, self.options)

    def _training_options(self, request):
        from rastermoves.training import TrainingOptions
        from rastermoves.training_cache import validate_policy

        if request.extra_args:
            raise ValueError(
                "Diffusers script --extra-arg values are no longer supported. Set named RasterMoves "
                "settings in plugins.trainer.options (for example training_offload, precision, "
                "checkpoint_every or lr_schedule)."
            )
        allowed = {
            "device", "precision", "seed", "training_offload", "checkpoint_every", "lr_schedule",
            "warmup_steps", "min_lr_ratio", "encoded_cache", "offline", "cancelled", "progress_callback",
        }
        unsupported = set(self.options) - allowed
        if unsupported:
            raise ValueError(
                f"Unsupported RasterMoves trainer options: {', '.join(sorted(unsupported))}. "
                "RasterMoves owns the pinned base model; custom Diffusers revisions, variants and "
                "script flags cannot be carried over."
            )
        for name in ("cancelled", "progress_callback"):
            if self.options.get(name) is not None and not callable(self.options[name]):
                raise TypeError(f"{name} must be callable")
        if not isinstance(self.options.get("offline", False), bool):
            raise TypeError("offline must be a boolean")
        if "encoded_cache" in self.options:
            validate_policy(self.options["encoded_cache"])
        if not isinstance(request.instance_prompt, str) or not request.instance_prompt.strip():
            raise ValueError("Identity training requires a nonempty instance prompt.")
        defaults = {
            "device": "cuda",
            "precision": request.mixed_precision,
            "seed": 42,
            "training_offload": "linear" if request.low_vram and self.mode == "edit" else "auto",
            "checkpoint_every": 25,
            "lr_schedule": "constant",
            "warmup_steps": 0,
            "min_lr_ratio": 0.1,
        }
        values = {key: self.options.get(key, default) for key, default in defaults.items()}
        return TrainingOptions(
            model=self.model,
            mode=self.mode,
            steps=request.max_train_steps,
            rank=request.rank,
            resolution=request.resolution,
            learning_rate=request.learning_rate,
            gradient_accumulation=request.gradient_accumulation_steps,
            **values,
        ).validate()

    def train(self, request):
        from likenessforge import raster_backend

        raster_backend.require_runtime()
        from rastermoves import training
        from rastermoves.errors import DownloadCancelled
        from rastermoves.temporary import TemporaryDirectory

        options = self._training_options(request)
        cache = Path(self.store.rastermoves_cache).expanduser().resolve()
        cancelled = self.options.get("cancelled")
        report = raster_backend.progress_callback(
            self.store, self.info.model_id, self.options.get("progress_callback")
        )

        def check_cancelled():
            if cancelled and cancelled():
                raise DownloadCancelled("Identity training cancelled; no new output was exported.")

        check_cancelled()
        source = Path(request.dataset_dir).expanduser()
        if not source.is_dir() or source.is_symlink():
            raise ValueError("Choose a prepared image dataset directory, not a symlink.")
        images = sorted(
            (path for path in source.iterdir() if path.suffix.lower() in training.IMAGE_SUFFIXES),
            key=lambda path: path.name.casefold(),
        )
        if not images:
            raise ValueError("The prepared dataset contains no supported still images.")
        if any(path.is_symlink() or not path.is_file() for path in images):
            raise ValueError("Prepared training images must be regular files, not symlinks.")
        output_dir = Path(request.output_dir).expanduser()
        if output_dir.is_symlink():
            raise ValueError("The training output directory must not be a symlink.")
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / "adapter.safetensors"
        receipt_path = output_dir / "adapter.safetensors.rastermoves.json"
        if any(path.exists() or path.is_symlink() for path in (destination, receipt_path)):
            raise FileExistsError(
                f"A trained adapter or receipt already exists in {output_dir}. "
                "Choose a fresh training output directory to preserve the earlier result."
            )
        raster_backend.preflight_directory(cache)

        # RasterMoves's scratch helper probes create/read/rename/delete using the
        # actual runtime and parent before the potentially long training work.
        with TemporaryDirectory(prefix=".lf-export-", dir=output_dir) as scratch:
            with TemporaryDirectory(prefix=".lf-probe-", dir=training.training_root(cache)):
                pass
            name = f"likenessforge-{uuid.uuid4().hex}"
            report(None, "Preparing a private RasterMoves identity dataset")
            training.create_dataset(name, cache, trigger=request.instance_prompt.strip())
            check_cancelled()
            imported = training.import_images(name, images, cache)
            for filename in imported:
                check_cancelled()
                training.set_caption(name, filename, request.instance_prompt, cache)
            report(None, f"Training identity with RasterMoves · {self.model} · {self.mode}")
            reference = training.train_dataset(
                name, options, cache,
                offline=self.options.get("offline", False),
                progress=report,
                cancelled=cancelled,
                encoded_cache=self.options.get("encoded_cache"),
            )
            # This verifies completion, the exact base target and the published
            # adapter hash. Never infer success from whichever weight file is newest.
            original = training.resolve_trained_adapter(
                reference, cache, family=self.model, mode=self.mode, verify_target=True
            )
            check_cancelled()
            original = Path(original)
            if original.is_symlink() or not original.is_file():
                raise RuntimeError("RasterMoves did not return a regular completed adapter file.")
            staged_weights = Path(scratch) / destination.name
            shutil.copyfile(original, staged_weights)
            digest = raster_backend.file_sha256(staged_weights)
            # Recheck the canonical publication after copying in case another
            # process replaced the weights between resolution and export.
            verified = training.resolve_trained_adapter(
                reference, cache, family=self.model, mode=self.mode, verify_target=True
            )
            if Path(verified) != original or raster_backend.file_sha256(original) != digest:
                raise RuntimeError("The completed RasterMoves adapter changed during export.")
            receipt = {
                "version": 1,
                "adapter": reference,
                "cache_dir": str(cache),
                "model": self.model,
                "mode": self.mode,
                "sha256": digest,
            }
            staged_receipt = Path(scratch) / receipt_path.name
            staged_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            check_cancelled()
            if any(path.exists() or path.is_symlink() for path in (destination, receipt_path)):
                raise FileExistsError("Training output appeared during the run; the original was preserved.")
            # Inference requires the receipt/hash to match. A crash between these
            # publications therefore cannot make a partial copy usable as a run.
            os.replace(staged_weights, destination)
            os.replace(staged_receipt, receipt_path)
        raster_backend.remember_training_assets(self.store, self.model, self.mode, original)
        report(100.0, f"Identity training complete · {destination}")
        return destination


class SD15LoraTrainer(RasterMovesLoraTrainer):
    model = "sd15"
    mode = "repaint"
    info = PluginInfo(
        name="sd15-lora",
        description="RasterMoves identity LoRA training against the exact SD1.5 inpainting base.",
        model_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        preferred_size=512,
        low_vram=True,
        lora_family="sd15",
    )


class SDXLLoraTrainer(RasterMovesLoraTrainer):
    model = "sdxl"
    mode = "repaint"
    info = PluginInfo(
        name="sdxl-lora",
        description="RasterMoves identity LoRA training against the exact SDXL inpainting base.",
        model_id="diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        preferred_size=768,
        low_vram=True,
        lora_family="sdxl",
    )


class Flux2KleinLoraTrainer(RasterMovesLoraTrainer):
    model = "flux2-klein-4b-q5-k-s"
    mode = "edit"
    info = PluginInfo(
        name="flux2-klein-lora",
        description="RasterMoves identity LoRA training on the matching distilled Klein 4B GGUF base.",
        model_id="black-forest-labs/FLUX.2-klein-4B",
        preferred_size=512,
        low_vram=True,
        license_note="Apache-2.0 base; frozen-linear streaming reduces residency, not all memory use.",
        lora_family="flux2-klein",
    )
