"""The LikenessForge boundary to RasterMoves' pinned image/training APIs.

RasterMoves owns model acquisition, inference, adapter validation and training.
This module only translates LikenessForge's progress and local-asset contracts.
No neural framework is imported while listing plugins or checking cache receipts.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
from pathlib import Path

from likenessforge.model_store import ModelProgress, ModelStore

LOG = logging.getLogger("likenessforge")
RASTERMOVES_VERSION = "0.9.0"
RASTERMOVES_SOURCE = "e9bdd607e2c1d3bedfdd52635dc44eae2faea924"
KLEIN_MODEL = "flux2-klein-4b-q5-k-s"
SIDECAR_SUFFIX = ".rastermoves.json"


def require_runtime():
    """Fail with an installation action before attempting a model operation."""
    try:
        import rastermoves
    except ImportError as exc:
        raise RuntimeError("Install the pinned RasterMoves runtime with `uv sync --extra all`.") from exc
    if rastermoves.__version__ != RASTERMOVES_VERSION:
        raise RuntimeError(
            f"LikenessForge requires RasterMoves {RASTERMOVES_VERSION}; found "
            f"{rastermoves.__version__}. Run `uv sync --extra all` in this checkout."
        )
    return rastermoves


def validate_recipe_options(options):
    """Upstream pins are part of the recipe, never quietly overridden or ignored."""
    for key in ("revision", "variant"):
        if options.get(key) is not None:
            raise ValueError(
                f"RasterMoves owns the pinned model {key}; remove the legacy '{key}' option. "
                "Choose a supported RasterMoves recipe instead of overriding its model identity."
            )
    if options.get("low_vram") == "bnb4":
        raise ValueError(
            "The bnb4 profile is no longer used. Choose low_vram=auto or cpu_offload; "
            "RasterMoves uses Q5_K_S GGUF and group offload for Klein."
        )


def progress_callback(store: ModelStore, model_id: str, callback=None):
    """Translate RasterMoves' (percent, message) events without inventing bytes."""
    def report(percent, message):
        LOG.info("RasterMoves: %s", message)
        if store.progress_callback:
            known = isinstance(percent, (float, int)) and math.isfinite(percent)
            store.progress_callback(ModelProgress(
                stage="rastermoves_progress", repo_id=model_id, description=str(message),
                current=float(percent) if known else None, total=100.0 if known else None,
                unit="%",
            ))
        if callable(callback):
            callback(str(message))
    return report


def check_cancelled(options):
    callback = options.get("cancelled")
    if callable(callback) and callback():
        from rastermoves.errors import DownloadCancelled
        raise DownloadCancelled("LikenessForge operation cancelled.")


def preflight_directory(parent: Path) -> None:
    """Probe private-file create/read/atomic-replace/cleanup before expensive work."""
    from rastermoves.temporary import TemporaryDirectory
    # RasterMoves preserves inherited Windows directory access; using stdlib
    # TemporaryDirectory here would reintroduce the known Python/Windows ACL bug.
    with TemporaryDirectory(prefix=".likenessforge-probe-", dir=parent):
        pass


def _receipt_path(store, model, mode):
    key = hashlib.sha256(json.dumps([RASTERMOVES_VERSION, model, mode]).encode()).hexdigest()
    return store.rastermoves_cache / "likenessforge-selections" / (key + ".json")


def _cached_asset(store, repo, revision, filename):
    from huggingface_hub import try_to_load_from_cache
    found = try_to_load_from_cache(
        repo, filename, revision=revision, cache_dir=str(store.rastermoves_cache / "diffusion-hub"),
    )
    return Path(found) if isinstance(found, (str, Path)) else None


def remember_assets(store, model, mode, inventory, *, snapshot=None, gguf_path=None):
    """Record availability after RasterMoves verifies the actual selected files.

    This is only a fast GUI availability hint. Every model use still goes through
    RasterMoves' canonical content verification and loaders.
    """
    root = store.rastermoves_cache.resolve()
    entries = []

    def remember(path, size):
        if path is None:
            raise ValueError("Selected asset is not in the cache")
        path = Path(path)
        relative = path.absolute().relative_to(root).as_posix()
        path.resolve().relative_to(root)
        stat = path.stat()
        if stat.st_size != size or size <= 0:
            raise ValueError("Selected asset changed")
        entries.append({"path": relative, "size": size, "mtime_ns": stat.st_mtime_ns})

    try:
        for record in inventory.get("files", []):
            filename = record["filename"]
            path = Path(snapshot) / filename if snapshot is not None else _cached_asset(
                store, inventory["repo_id"], inventory["revision"], filename,
            )
            remember(path, record["size"])
        transformer = inventory.get("transformer")
        if transformer:
            local = root / "checkpoints" / transformer["filename"]
            path = gguf_path or (local if local.is_file() else _cached_asset(
                store, transformer["repo_id"], transformer["revision"], transformer["filename"],
            ))
            remember(path, transformer["size"])
        if not entries or (model == KLEIN_MODEL and not transformer):
            return
        from rastermoves.network import atomic_json
        target = _receipt_path(store, model, mode)
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(target, {"version": 1, "rastermoves": RASTERMOVES_VERSION,
                             "model": model, "mode": mode, "files": entries})
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # A status hint must never turn a successful render into a failed job.
        LOG.debug("Cannot record RasterMoves model availability: %s", exc)


def is_model_cached(store, model, mode, options):
    """Offline, framework-free check of exactly the files prepared previously."""
    try:
        validate_recipe_options(options)
        root = store.rastermoves_cache.resolve()
        record = json.loads(_receipt_path(store, model, mode).read_text(encoding="utf-8"))
        if (record.get("version") != 1 or record.get("rastermoves") != RASTERMOVES_VERSION
                or record.get("model") != model or record.get("mode") != mode or not record.get("files")):
            return False
        for entry in record["files"]:
            path = root / entry["path"]
            path.resolve().relative_to(root)
            stat = path.stat()
            if (not path.is_file() or entry["size"] <= 0
                    or (stat.st_size, stat.st_mtime_ns) != (entry["size"], entry["mtime_ns"])):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def remember_training_assets(store, model, mode, adapter):
    """Mirror the verified inventory from a completed RasterMoves training run."""
    try:
        run = json.loads(Path(adapter).with_name("run.json").read_text(encoding="utf-8"))
        if run.get("status") != "complete":
            return
        result = run.get("base_inventory", {})
        inventory = dict(result.get("base", {}))
        if "transformer" in result:
            inventory["transformer"] = result["transformer"]
        remember_assets(store, model, mode, inventory)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.debug("Cannot record trained RasterMoves model availability: %s", exc)


def prepare_model(store, model, mode, options):
    """Acquire the base recipe; conditioning assets are acquired on first use."""
    validate_recipe_options(options)
    require_runtime()
    from rastermoves.diffusion import DiffusionOptions, download_pipeline
    from rastermoves.flux import acquire_gguf

    check_cancelled(options)
    preflight_directory(store.rastermoves_cache)
    recipe = DiffusionOptions(model=model, mode=mode, prompt="Model setup", backend="diffusers")
    report = progress_callback(store, model, options.get("progress_callback"))
    offline = bool(options.get("offline", False))
    store._emit("model_start", model, description="Preparing RasterMoves base model")
    try:
        snapshot, inventory = download_pipeline(
            recipe, cache_dir=store.rastermoves_cache, offline=offline,
            progress=report, cancelled=options.get("cancelled"),
        )
        gguf_path = None
        if model == KLEIN_MODEL:
            def byte_progress(label, **_kwargs):
                def update(done, total):
                    check_cancelled(options)
                    if store.progress_callback:
                        store.progress_callback(ModelProgress(
                            stage="file_progress", repo_id=model, description=label,
                            current=done, total=total, unit="B",
                        ))
                return update

            def tqdm_class(update):
                from tqdm.auto import tqdm

                class ReportingTqdm(tqdm):
                    def update(self, n=1):
                        result = super().update(n)
                        update(self.n, self.total)
                        return result
                return ReportingTqdm

            gguf_path, gguf_record, _ = acquire_gguf(
                store.rastermoves_cache, model=model, offline=offline,
                status=lambda message: report(None, message), byte_progress=byte_progress,
                tqdm_class=tqdm_class, cancel=lambda: check_cancelled(options),
            )
            inventory = {**inventory, "transformer": gguf_record}
        remember_assets(store, model, mode, inventory, snapshot=snapshot, gguf_path=gguf_path)
    except Exception as exc:
        store._emit("model_error", model, description="RasterMoves model setup failed", error=str(exc))
        raise
    store._emit("model_ready", model, description="RasterMoves base model available", path=str(snapshot))
    return Path(snapshot)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trained_selection(store, reference, model, mode):
    from rastermoves.training import resolve_trained_adapter
    path = resolve_trained_adapter(
        reference, store.rastermoves_cache, family=model, mode=mode, verify_target=True,
    )
    return Path(path)


def _sidecar_selection(store, path, model, mode):
    sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
    if not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        if (data["version"] != 1 or data["model"] != model or data["mode"] != mode
                or Path(data["cache_dir"]).resolve() != store.rastermoves_cache.resolve()):
            raise ValueError("wrong model, workflow or project")
        canonical = _trained_selection(store, data["adapter"], model, mode)
        digest = file_sha256(path)
        if digest != data["sha256"] or file_sha256(canonical) != digest:
            raise ValueError("copied adapter or canonical training run changed")
        return data["adapter"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            "Cannot use this RasterMoves adapter receipt. Keep the adapter, its .rastermoves.json "
            "sidecar and completed training run together, and select the project that trained it. "
            f"Details: {exc}"
        ) from exc


def lora_selection(store, value, weight, model, mode, *, offline=False):
    """Resolve genuine training receipts or stage a verified standard SD adapter."""
    if value is None or str(value) == "":
        return ()
    from rastermoves.lora import LoraSelection, inspect_lora, resolve_lora

    offline = offline or os.environ.get("RASTERMOVES_OFFLINE", "").lower() in {"1", "true", "yes"}
    text = str(value)
    if text.startswith("training:"):
        _trained_selection(store, text, model, mode)
        return (LoraSelection(text, weight),)
    local = Path(value).expanduser()
    if local.exists():
        local = local.resolve()
    elif (not text.lower().endswith((".safetensors", ".ckpt", ".pt", ".pth"))
          and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", text)):
        if model == KLEIN_MODEL:
            raise ValueError("External Klein LoRAs are unsupported; retrain with the RasterMoves Klein trainer.")
        if offline:
            from huggingface_hub import snapshot_download
            local = Path(snapshot_download(text, cache_dir=str(store.hf), local_files_only=True))
        else:
            local = store.ensure_hf_snapshot(text, allow_patterns=["*.safetensors", "*.json"])
    else:
        raise FileNotFoundError(f"LoRA does not exist: {value}")
    if local.is_dir():
        candidates = sorted(local.glob("*.safetensors"))
        if len(candidates) != 1:
            raise ValueError("Select one .safetensors LoRA file; the chosen folder must contain exactly one.")
        local = candidates[0]
    if local.suffix.lower() != ".safetensors" or not local.is_file():
        raise ValueError("RasterMoves accepts .safetensors LoRAs; select the actual adapter file.")
    reference = _sidecar_selection(store, local, model, mode)
    if reference:
        return (LoraSelection(reference, weight),)

    # Native RasterMoves run paths are accepted without requiring a copied LF output.
    training = store.rastermoves_cache.resolve().parent / "training"
    try:
        parts = local.relative_to(training).parts
    except ValueError:
        parts = ()
    if len(parts) == 4 and parts[1] == "runs" and parts[3] == "adapter.safetensors":
        reference = f"training:{parts[0]}/{parts[2]}"
        if _trained_selection(store, reference, model, mode).resolve() != local.resolve():
            raise ValueError("Adapter path does not match its completed training run")
        return (LoraSelection(reference, weight),)
    if model == KLEIN_MODEL:
        raise ValueError(
            "External Klein LoRAs from the old Diffusers trainer are incompatible with RasterMoves. "
            "Retrain with flux2-klein-lora, then select its adapter.safetensors and retain the sidecar/run."
        )
    info = inspect_lora(local)
    if not info.supports(model, mode):
        raise ValueError(f"LoRA is incompatible with RasterMoves {model} / {mode}")
    digest = file_sha256(local)
    target_dir = store.rastermoves_cache / "lora"
    preflight_directory(target_dir)
    target = target_dir / f"likenessforge-{digest}.safetensors"
    if target.is_symlink():
        raise ValueError("The cached LoRA must not be a symlink")
    if not target.exists():
        from rastermoves.temporary import allocate_file
        fd, temp = allocate_file(target_dir, prefix=".lora-")
        os.close(fd)
        try:
            shutil.copyfile(local, temp)
            if file_sha256(temp) != digest:
                raise ValueError("LoRA changed while it was being copied; select a completed file")
            os.replace(temp, target)
        finally:
            Path(temp).unlink(missing_ok=True)
    elif file_sha256(target) != digest:
        raise ValueError("The cached identity LoRA is damaged; remove that cache file and retry")
    resolve_lora(target.name, store.rastermoves_cache, family=model, mode=mode)
    return (LoraSelection(target.name, weight),)
