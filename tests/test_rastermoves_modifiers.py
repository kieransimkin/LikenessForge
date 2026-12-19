"""Synthetic integration checks for the complete RasterMoves repair boundary."""
import hashlib
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw
from rastermoves import diffusion
from rastermoves.errors import DownloadCancelled, UpscaleError
from safetensors.numpy import save_file

from likenessforge import raster_backend
from likenessforge.model_store import ModelStore
from likenessforge.plugins.modifiers.rastermoves import (
    Flux2KleinLowVRAMModifier,
    Flux2KleinModifier,
    SD15InpaintModifier,
    SDXLInpaintModifier,
)
from likenessforge.types import ModifyRequest


@pytest.fixture(autouse=True)
def no_models_or_tray(monkeypatch):
    monkeypatch.setenv("VIBEFLOW_MOVES", "0")
    monkeypatch.setenv("VIBEFLOW_AUTOSTART", "0")
    monkeypatch.setenv("RASTERMOVES_TRAY_AUTOSTART", "0")

    def forbidden(*args, **kwargs):
        raise AssertionError("A synthetic integration test attempted to load/download model weights")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", forbidden)
    monkeypatch.setattr("huggingface_hub.snapshot_download", forbidden)
    monkeypatch.setattr(diffusion, "_load_pipeline", forbidden)


def request_for(size=(67, 91), **overrides):
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rectangle((size[0] // 3, size[1] // 3, 2 * size[0] // 3, 2 * size[1] // 3),
                                   fill=255)
    return ModifyRequest(image=Image.new("RGB", size, (220, 30, 40)), mask=mask,
                         prompt="photo of lf_synthetic person", seed=871, **overrides)


def capture_renderer(monkeypatch, *, failure=None, wrong_size=False):
    calls = []

    def render(options, **runtime):
        # Use RasterMoves's real schema validation and decoder. A mock that
        # merely accepts keyword arguments would miss the file-like contract.
        color, _alpha, binary, size, padded = diffusion.prepare_inputs(
            options, runtime["source"], runtime["mask"],
        )
        diffusion.validate_conditioning_inputs(
            options, runtime.get("control_images", ()), runtime.get("reference_images", ()),
        )
        calls.append((options, runtime, color, binary, padded))
        runtime["progress"](37.5, "Synthetic denoising")
        if failure:
            raise failure
        result = Image.new("RGB", (1, 1) if wrong_size else size, (30, 60, 240))
        return result, {"software": "RasterMoves", "software_version": diffusion.__version__, "component": {}}

    monkeypatch.setattr(diffusion, "render", render)
    return calls


@pytest.mark.parametrize("modifier_class, model, mode, edge", [
    (SD15InpaintModifier, "sd15", "repaint", 512),
    (SDXLInpaintModifier, "sdxl", "repaint", 1024),
    (Flux2KleinModifier, "flux2-klein-4b-q5-k-s", "edit", 1024),
    (Flux2KleinLowVRAMModifier, "flux2-klein-4b-q5-k-s", "edit", 768),
])
def test_all_modifier_routes_use_rastermoves_with_exact_inputs(
    tmp_path, monkeypatch, modifier_class, model, mode, edge,
):
    events, logs = [], []
    store = ModelStore(tmp_path, progress_callback=events.append)
    request = request_for(negative_prompt="blur" if mode == "repaint" else None)
    modifier = modifier_class(store, device="cpu" if mode == "repaint" else "cuda:1",
                              offline=True, progress_callback=logs.append)
    before = (request.image.tobytes(), request.mask.tobytes())
    calls = capture_renderer(monkeypatch)
    output = modifier.modify(request)
    assert len(calls) == 1
    options, runtime, color, binary, padded = calls[0]
    assert (options.model, options.mode, options.backend) == (model, mode, "diffusers")
    assert options.seed == 871 and options.prompt == request.prompt
    assert options.working_edge == edge
    assert options.width is None and options.height is None
    assert options.loras == ()
    assert (options.steps, options.guidance, options.strength) == (
        (24, 6.0, 0.58) if mode == "repaint" else (4, 1.0, None)
    )
    assert options.offload == ("none" if mode == "repaint" else "group")
    assert runtime["cache_dir"] == store.rastermoves_cache
    assert runtime["offline"] is True and runtime["cancelled"] is None
    assert isinstance(runtime["source"], BytesIO) and runtime["source"].closed
    assert color.size == request.image.size and color.tobytes() == request.image.tobytes()
    if mode == "repaint":
        assert isinstance(runtime["mask"], BytesIO) and runtime["mask"].closed
        assert binary.tobytes() == request.mask.tobytes()
        assert padded == (72, 96)
    else:
        assert runtime["mask"] is None and binary is None
        assert padded == (80, 96)
    assert output.mode == "RGB" and output.size == request.image.size
    assert output.getpixel((0, 0)) == (30, 60, 240)
    assert modifier.last_report["software"] == "RasterMoves"
    assert logs == ["Synthetic denoising"]
    assert events[0].fraction == 0.375 and events[0].unit == "%"
    assert before == (request.image.tobytes(), request.mask.tobytes())
    assert not list(tmp_path.rglob("*.png")), "Face crops must remain in memory unless debugging is enabled"


def test_per_request_options_override_persistent_defaults(tmp_path, monkeypatch):
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu", steps=20, strength=0.4,
                                   guidance=5.0, low_vram="off")
    calls = capture_renderer(monkeypatch)
    request = request_for(options={"steps": 32, "strength": 0.75, "guidance": 8.5,
                                   "working_edge": 256, "precision": "fp32"})
    modifier.modify(request)
    options = calls[0][0]
    assert (options.steps, options.strength, options.guidance, options.working_edge) == (32, 0.75, 8.5, 256)
    assert modifier.options["steps"] == 20 and modifier.options["strength"] == 0.4


@pytest.mark.parametrize("resolved_device, profile, explicit_offload, expected", [
    ("cpu", "auto", None, "none"),
    ("mps", "auto", None, "none"),
    ("cuda:0", "auto", None, "model"),
    ("cuda:2", "sequential", None, "sequential"),
    ("cuda:1", "off", None, "none"),
    ("cuda:0", "auto", "none", "none"),
])
def test_auto_device_uses_rastermoves_device_selection_and_maps_offload(
    tmp_path, monkeypatch, resolved_device, profile, explicit_offload, expected,
):
    from rastermoves.refinement import diffusers_backend

    fake_torch = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    probed = []

    def select_device(torch, device, precision):
        probed.append((torch, device, precision))
        return resolved_device, "fp16" if resolved_device.startswith("cuda") else "fp32"

    monkeypatch.setattr(diffusers_backend, "select_device", select_device)
    calls = capture_renderer(monkeypatch)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), low_vram=profile, offload=explicit_offload)
    modifier.modify(request_for())
    assert probed == [(fake_torch, "auto", "auto")]
    assert calls[0][0].device == resolved_device and calls[0][0].offload == expected


@pytest.mark.parametrize("failure", [RuntimeError("synthetic engine failure"), UpscaleError("cancelled render")])
def test_input_streams_close_and_report_clears_on_engine_failure(tmp_path, monkeypatch, failure):
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu")
    capture_renderer(monkeypatch)
    modifier.modify(request_for())
    assert modifier.last_report is not None
    calls = capture_renderer(monkeypatch, failure=failure)
    with pytest.raises(type(failure), match=str(failure)):
        modifier.modify(request_for())
    assert calls[0][1]["source"].closed and calls[0][1]["mask"].closed
    assert modifier.last_report is None


def test_unexpected_output_dimensions_are_rejected_after_stream_cleanup(tmp_path, monkeypatch):
    calls = capture_renderer(monkeypatch, wrong_size=True)
    modifier = SDXLInpaintModifier(ModelStore(tmp_path), device="cpu")
    with pytest.raises(RuntimeError, match="unexpected face image"):
        modifier.modify(request_for())
    assert calls[0][1]["source"].closed and calls[0][1]["mask"].closed
    assert modifier.last_report is None


def test_cancel_before_render_avoids_inputs_and_lora_resolution(tmp_path, monkeypatch):
    calls = capture_renderer(monkeypatch)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu", cancelled=lambda: True)
    with pytest.raises(DownloadCancelled, match="cancelled"):
        modifier.modify(request_for(lora="missing.safetensors"))
    assert calls == [] and modifier.last_report is None


def test_cancel_after_render_closes_inputs_and_does_not_publish_report(tmp_path, monkeypatch):
    finished, streams = [], []

    def render(options, **runtime):
        streams.extend([runtime["source"], runtime["mask"]])
        color, *_ = diffusion.prepare_inputs(options, runtime["source"], runtime["mask"])
        finished.append(True)
        return color, {"component": {}}

    monkeypatch.setattr(diffusion, "render", render)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu", cancelled=lambda: bool(finished))
    with pytest.raises(DownloadCancelled, match="cancelled"):
        modifier.modify(request_for())
    assert all(stream.closed for stream in streams)
    assert modifier.last_report is None


@pytest.mark.parametrize("modifier_class, options, overrides, expected", [
    (SD15InpaintModifier, {"width": 512}, {}, "Unsupported"),
    (SD15InpaintModifier, {"revision": "main"}, {}, "pinned model revision"),
    (SD15InpaintModifier, {"backend": "sd.cpp"}, {}, "diffusers backend"),
    (SD15InpaintModifier, {"vram_gb": 4.0}, {}, "explicit VRAM budget"),
    (SD15InpaintModifier, {"offline": "false"}, {}, "offline"),
    (SD15InpaintModifier, {}, {"seed": -1}, "Seed"),
    (SD15InpaintModifier, {}, {"seed": True}, "Seed"),
    (SD15InpaintModifier, {"steps": 1, "strength": 0.1}, {}, "one denoising step"),
    (SD15InpaintModifier, {}, {"lora_scale": float("nan")}, "finite"),
    (Flux2KleinModifier, {"guidance": 4.0}, {}, "fixed guidance"),
    (Flux2KleinModifier, {"strength": 0.5}, {}, "strength"),
    (Flux2KleinModifier, {"low_vram": "bnb4"}, {}, "bnb4"),
    (Flux2KleinModifier, {"low_vram": "sequential"}, {}, "group offload"),
    (Flux2KleinModifier, {}, {"negative_prompt": "blur"}, "negative prompt"),
])
def test_invalid_requests_fail_before_model_or_lora_work(
    tmp_path, monkeypatch, modifier_class, options, overrides, expected,
):
    calls = capture_renderer(monkeypatch)
    modifier = modifier_class(ModelStore(tmp_path), device="cuda", **options)
    request = replace(request_for(lora="missing.safetensors"), **overrides)
    with pytest.raises((ValueError, UpscaleError), match=expected):
        modifier.modify(request)
    assert calls == [] and modifier.last_report is None


@pytest.mark.parametrize("modifier_class, adapter", [
    (SD15InpaintModifier, "sd15-plus-face"), (SDXLInpaintModifier, "sdxl-plus-face"),
    (Flux2KleinModifier, None), (Flux2KleinLowVRAMModifier, None),
])
def test_ordered_identity_references_reach_every_supported_route(
    tmp_path, monkeypatch, modifier_class, adapter,
):
    calls = capture_renderer(monkeypatch)
    modifier = modifier_class(ModelStore(tmp_path), device="cuda")
    references = [Image.new("RGB", (24, 48), "green"), Image.new("RGB", (96, 40), "purple")]
    original = [(ref.size, ref.tobytes()) for ref in references]
    request = request_for(reference_images=references)
    output = modifier.modify(request)
    options, runtime, *_ = calls[0]
    assert modifier.supports_reference_images is True
    assert options.reference_adapter == adapter
    assert options.reference_scale == 0.6
    assert list(runtime["reference_images"]) == references
    assert options.controlnets == () and not runtime.get("control_images", ())
    assert options.offload == ("sequential" if adapter else "group")
    assert [(ref.size, ref.tobytes()) for ref in references] == original
    assert output.size == request.image.size
    assert not list(tmp_path.rglob("*.png"))


@pytest.mark.parametrize("mask", [Image.new("L", (50, 50), 255), Image.new("L", (67, 91), 127)])
def test_invalid_crop_masks_are_rejected(tmp_path, monkeypatch, mask):
    calls = capture_renderer(monkeypatch)
    request = request_for()
    request.mask = mask
    with pytest.raises(ValueError, match="mask"):
        SD15InpaintModifier(ModelStore(tmp_path), device="cpu").modify(request)
    assert calls == []


def test_public_render_planner_restores_source_geometry_and_unselected_pixels(tmp_path, monkeypatch):
    # Exercise the actual public orchestrator; replace only the numeric model
    # renderer. RasterMoves performs preparation, region planning and compositing.
    calls = []

    def synthetic_model(options, color, alpha, binary, size, padded, **runtime):
        calls.append((size, padded, binary.getbbox()))
        assert max(padded) <= 128 and color.size == size
        return Image.new("RGB", size, (10, 80, 240)), {"component": {}, "pipeline": "synthetic"}

    monkeypatch.setattr(diffusion, "_render_prepared", synthetic_model)
    monkeypatch.setattr(diffusion, "publish_bitmap", lambda *args, **kwargs: None)
    request = request_for((1200, 900), options={"working_edge": 128})
    request.mask = Image.new("L", request.image.size)
    ImageDraw.Draw(request.mask).rectangle((500, 350, 549, 399), fill=255)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu")
    output = modifier.modify(request)
    assert len(calls) == 1 and output.size == request.image.size
    differences = ImageChops.difference(output, request.image)
    assert differences.getbbox() == (500, 350, 550, 400)
    assert output.getpixel((525, 375)) == (10, 80, 240)
    assert output.getpixel((0, 0)) == request.image.getpixel((0, 0))
    assert modifier.last_report["output_size"] == [1200, 900]
    assert modifier.last_report["resized_for_inference"] is True


def write_lora(path, *, family="sd15", value=1.0, channels=None, malformed=False):
    """Write tiny, genuine safetensors A/B headers for RasterMoves to inspect."""
    width = 768 if family == "sd15" else 2048
    stem = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k"
    weights = {
        stem + ".lora_A.weight": np.full((2, width), value, dtype=np.float32),
        stem + ".lora_B.weight": np.full((320, 3 if malformed else 2), value, dtype=np.float32),
    }
    if channels is not None:
        weights["unet.conv_in.lora_A.weight"] = np.full((2, channels, 1, 1), value, dtype=np.float32)
        weights["unet.conv_in.lora_B.weight"] = np.full((320, 2, 1, 1), value, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(path))
    return path


@pytest.mark.parametrize("family", ["sd15", "sdxl"])
def test_standard_lora_is_verified_staged_and_passed_at_selected_weight(tmp_path, monkeypatch, family):
    store = ModelStore(tmp_path / "project")
    source = write_lora(tmp_path / "external" / "identity.safetensors", family=family)
    calls = capture_renderer(monkeypatch)
    modifier_class = SD15InpaintModifier if family == "sd15" else SDXLInpaintModifier
    modifier = modifier_class(store, device="cpu")
    modifier.modify(request_for(lora=source, lora_scale=0.72))
    (selection,) = calls[0][0].loras
    assert selection.weight == 0.72
    cached = store.rastermoves_cache / "lora" / selection.name
    assert cached != source and cached.read_bytes() == source.read_bytes()
    assert hashlib.sha256(source.read_bytes()).hexdigest() in selection.name
    assert source.read_bytes() == cached.read_bytes()
    assert not Path(selection.name).is_absolute()


def test_lora_switch_then_disable_cannot_leave_a_stale_adapter(tmp_path, monkeypatch):
    store = ModelStore(tmp_path / "project")
    first = write_lora(tmp_path / "first.safetensors")
    second = write_lora(tmp_path / "second.safetensors", value=2.0)
    calls = capture_renderer(monkeypatch)
    modifier = SD15InpaintModifier(store, device="cpu")
    for path, scale in ((first, 0.5), (second, 1.25), (None, 1.0)):
        modifier.modify(request_for(lora=path, lora_scale=scale))
    first_selection, second_selection, absent = [call[0].loras for call in calls]
    assert first_selection[0].name != second_selection[0].name
    assert (first_selection[0].weight, second_selection[0].weight) == (0.5, 1.25)
    assert absent == ()


@pytest.mark.parametrize("kwargs, expected", [
    ({"family": "sdxl"}, "incompatible"),
    ({"channels": 4}, "incompatible"),
    ({"malformed": True}, "rank/shape"),
])
def test_incompatible_lora_fails_before_base_inference(tmp_path, monkeypatch, kwargs, expected):
    store = ModelStore(tmp_path / "project")
    source = write_lora(tmp_path / "identity.safetensors", **kwargs)
    calls = capture_renderer(monkeypatch)
    with pytest.raises((ValueError, UpscaleError), match=expected):
        SD15InpaintModifier(store, device="cpu").modify(request_for(lora=source))
    assert calls == []
    assert not (store.rastermoves_cache / "lora").exists()


def test_damaged_cached_lora_is_not_silently_reused(tmp_path, monkeypatch):
    store = ModelStore(tmp_path / "project")
    source = write_lora(tmp_path / "identity.safetensors")
    calls = capture_renderer(monkeypatch)
    modifier = SD15InpaintModifier(store, device="cpu")
    modifier.modify(request_for(lora=source))
    name = calls[0][0].loras[0].name
    (store.rastermoves_cache / "lora" / name).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="cached identity LoRA is damaged"):
        modifier.modify(request_for(lora=source))
    assert len(calls) == 1 and modifier.last_report is None


def test_lora_changed_while_staging_is_not_published(tmp_path, monkeypatch):
    store = ModelStore(tmp_path / "project")
    source = write_lora(tmp_path / "identity.safetensors")
    original_copy = raster_backend.shutil.copyfile

    def damaged_copy(src, dest):
        original_copy(src, dest)
        Path(dest).write_bytes(b"incomplete copy")

    monkeypatch.setattr(raster_backend.shutil, "copyfile", damaged_copy)
    with pytest.raises(ValueError, match="changed while it was being copied"):
        raster_backend.lora_selection(store, source, 1.0, "sd15", "repaint")
    assert list((store.rastermoves_cache / "lora").iterdir()) == []


@pytest.mark.parametrize("name", ["missing.safetensors", "loras/missing.safetensors", "missing.ckpt"])
def test_missing_local_lora_never_falls_back_to_huggingface(tmp_path, monkeypatch, name):
    store = ModelStore(tmp_path)

    def unexpected(*args, **kwargs):
        raise AssertionError("A missing local path was mistaken for a Hugging Face repository")

    monkeypatch.setattr(store, "ensure_hf_snapshot", unexpected)
    with pytest.raises(FileNotFoundError, match="LoRA does not exist"):
        raster_backend.lora_selection(store, name, 1.0, "sd15", "repaint")


def test_external_klein_weights_have_actionable_migration_error(tmp_path):
    store = ModelStore(tmp_path / "project")
    source = write_lora(tmp_path / "old-klein.safetensors")
    with pytest.raises(ValueError, match="Retrain with flux2-klein-lora"):
        raster_backend.lora_selection(store, source, 1.0, raster_backend.KLEIN_MODEL, "edit")


@pytest.mark.parametrize("family", ["sd15", "sdxl"])
def test_ordered_controls_references_and_real_lora_share_one_request(tmp_path, monkeypatch, family):
    """All three conditioning mechanisms must survive the same adapter call."""
    modifier_class = SD15InpaintModifier if family == "sd15" else SDXLInpaintModifier
    modifier = modifier_class(ModelStore(tmp_path / "project"), device="cpu")
    source_lora = write_lora(tmp_path / "identity.safetensors", family=family)
    request = request_for(
        lora=source_lora, lora_scale=0.8,
        reference_images=[Image.new("RGB", (24, 48), "green"), Image.new("RGB", (96, 40), "purple")],
        options={
            "controlnets": [
                {"model": f"{family}-canny", "image": "source", "scale": 0.45,
                 "start": 0.1, "end": 0.8, "preprocessor": "canny", "canny_low": 40, "canny_high": 180},
                {"model": f"{family}-depth", "image": "depth.png", "scale": 0.7,
                 "start": 0.0, "end": 1.0, "preprocessor": "none"},
            ],
            "reference_adapter": f"{family}-plus", "reference_scale": 0.9,
        },
    )
    request.control_images = [request.image.copy(), Image.new("RGB", request.image.size, (80, 80, 80))]
    originals = [(image.size, image.tobytes()) for image in (*request.control_images, *request.reference_images)]
    calls = capture_renderer(monkeypatch)
    output = modifier.modify(request)
    options, runtime, *_ = calls[0]
    assert [selection.to_dict() for selection in options.controlnets] == [
        {"model": f"{family}-canny", "scale": 0.45, "start": 0.1, "end": 0.8,
         "preprocessor": "canny", "canny_low": 40, "canny_high": 180},
        {"model": f"{family}-depth", "scale": 0.7, "start": 0.0, "end": 1.0,
         "preprocessor": "none", "canny_low": 100, "canny_high": 200},
    ]
    assert list(runtime["control_images"]) == request.control_images
    assert list(runtime["reference_images"]) == request.reference_images
    assert options.reference_adapter == f"{family}-plus" and options.reference_scale == 0.9
    assert len(options.loras) == 1 and options.loras[0].weight == 0.8
    staged = modifier.store.rastermoves_cache / "lora" / options.loras[0].name
    assert staged.read_bytes() == source_lora.read_bytes()
    assert [(image.size, image.tobytes()) for image in (*request.control_images, *request.reference_images)] == originals
    assert output.size == request.image.size


@pytest.mark.parametrize("conditioning", ["control", "reference"])
@pytest.mark.parametrize("device, profile, offload, expected", [
    ("cpu", "auto", None, "none"),
    ("mps", "auto", None, "none"),
    ("cuda:0", "auto", None, "sequential"),
    ("cuda:2", "cpu_offload", None, "model"),
    ("cuda:1", "off", None, "none"),
    ("cuda:0", "auto", "model", "model"),
])
def test_conditioned_auto_device_maps_memory_profile_without_changing_explicit_choice(
    tmp_path, monkeypatch, conditioning, device, profile, offload, expected,
):
    from rastermoves.refinement import diffusers_backend

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(diffusers_backend, "select_device", lambda *args: (device, "fp32"))
    calls = capture_renderer(monkeypatch)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), low_vram=profile, offload=offload)
    request = request_for()
    if conditioning == "control":
        request.options["controlnets"] = [{"model": "sd15-canny", "image": "source"}]
        request.control_images = [request.image.copy()]
    else:
        request.reference_images = [Image.new("RGB", (40, 60), "purple")]
    modifier.modify(request)
    assert calls[0][0].device == device
    assert calls[0][0].offload == expected


@pytest.mark.parametrize("modifier_class, settings, reference_count, control_count", [
    (SD15InpaintModifier, {"reference_adapter": "sdxl-plus-face"}, 1, 0),
    (SDXLInpaintModifier, {"reference_adapter": "sd15-plus"}, 1, 0),
    (SD15InpaintModifier, {"reference_adapter": "unlisted"}, 1, 0),
    (SD15InpaintModifier, {"reference_adapter": "sd15-plus-face"}, 0, 0),
    (SD15InpaintModifier, {"reference_scale": 0.6}, 0, 0),
    (SD15InpaintModifier, {"reference_scale": float("nan")}, 1, 0),
    (SD15InpaintModifier, {"reference_scale": True}, 1, 0),
    (SD15InpaintModifier, {}, 9, 0),
    (Flux2KleinModifier, {}, 9, 0),
    (Flux2KleinModifier, {"reference_adapter": "sd15-plus-face"}, 1, 0),
    (Flux2KleinModifier, {"reference_scale": 0.6}, 1, 0),
    (Flux2KleinModifier, {"controlnets": [{"model": "sd15-canny", "image": "source"}]}, 0, 1),
    (SD15InpaintModifier, {"controlnets": [{"model": "sdxl-canny", "image": "source"}]}, 0, 1),
    (SD15InpaintModifier, {"controlnets": [{"model": "sd15-canny", "image": "source"}]}, 0, 0),
    (SD15InpaintModifier, {}, 0, 1),
    (SD15InpaintModifier, {"controlnets": [{"model": "sd15-depth", "image": "source",
                                          "preprocessor": "canny"}]}, 0, 1),
    (SD15InpaintModifier, {"controlnets": [{"model": "sd15-canny", "image": "source",
                                          "start": 0.8, "end": 0.5}]}, 0, 1),
])
def test_invalid_conditioning_rejected_before_lora_staging_or_render(
    tmp_path, monkeypatch, modifier_class, settings, reference_count, control_count,
):
    def forbidden_lora(*args, **kwargs):
        raise AssertionError("Invalid conditioning reached LoRA acquisition")

    monkeypatch.setattr(raster_backend, "lora_selection", forbidden_lora)
    calls = capture_renderer(monkeypatch)
    modifier = modifier_class(ModelStore(tmp_path), device="cuda")
    request = request_for(
        lora="missing.safetensors", options=settings,
        reference_images=[Image.new("RGB", (40, 60)) for _ in range(reference_count)],
    )
    request.control_images = [Image.new("RGB", request.image.size) for _ in range(control_count)]
    with pytest.raises((ValueError, UpscaleError)):
        modifier.modify(request)
    assert calls == [] and modifier.last_report is None


def test_mismatched_control_dimensions_fail_before_lora_work(tmp_path, monkeypatch):
    def forbidden_lora(*args, **kwargs):
        raise AssertionError("Misregistered control image reached LoRA acquisition")

    monkeypatch.setattr(raster_backend, "lora_selection", forbidden_lora)
    request = request_for(options={"controlnets": [{"model": "sd15-canny", "image": "source"}]})
    request.control_images = [Image.new("RGB", (request.image.height, request.image.width))]
    calls = capture_renderer(monkeypatch)
    with pytest.raises((ValueError, UpscaleError), match="[Dd]imension|size|match"):
        SD15InpaintModifier(ModelStore(tmp_path), device="cpu").modify(request)
    assert calls == []


@pytest.mark.parametrize("kind", ["RGBA", "LA", "I", "I;16", "palette-transparency", "animated"])
def test_direct_control_formats_fail_before_lora_without_closing_caller_image(tmp_path, monkeypatch, kind):
    def forbidden_lora(*args, **kwargs):
        raise AssertionError("Invalid control format reached LoRA acquisition")

    monkeypatch.setattr(raster_backend, "lora_selection", forbidden_lora)
    request = request_for(options={"controlnets": [{"model": "sd15-canny", "image": "source"}]})
    mode = "P" if kind == "palette-transparency" else "RGB" if kind == "animated" else kind
    control = Image.new(mode, request.image.size)
    if kind == "palette-transparency":
        control.info["transparency"] = 0
    elif kind == "animated":
        control.n_frames = 2
    before = control.tobytes()
    request.control_images = [control]
    calls = capture_renderer(monkeypatch)
    with pytest.raises((ValueError, UpscaleError), match="opaque 8-bit"):
        SD15InpaintModifier(ModelStore(tmp_path), device="cpu").modify(request)
    assert calls == [] and control.tobytes() == before


@pytest.mark.parametrize("kind", ["high-bit-depth", "animated", "invalid-file"])
def test_direct_invalid_references_fail_before_lora_and_preserve_input(tmp_path, monkeypatch, kind):
    def forbidden_lora(*args, **kwargs):
        raise AssertionError("Invalid reference image reached LoRA acquisition")

    monkeypatch.setattr(raster_backend, "lora_selection", forbidden_lora)
    if kind == "invalid-file":
        reference = tmp_path / "broken-reference.png"
        reference.write_bytes(b"synthetic non-image bytes")
        before = reference.read_bytes()
    else:
        reference = Image.new("I" if kind == "high-bit-depth" else "RGB", (40, 60))
        if kind == "animated":
            reference.n_frames = 2
        before = reference.tobytes()
    calls = capture_renderer(monkeypatch)
    with pytest.raises((ValueError, UpscaleError, OSError)):
        SD15InpaintModifier(ModelStore(tmp_path / "project"), device="cpu").modify(
            request_for(lora="missing.safetensors", reference_images=[reference]),
        )
    assert calls == []
    assert (reference.read_bytes() if isinstance(reference, Path) else reference.tobytes()) == before


def test_direct_reference_validation_does_not_close_caller_alpha_image(tmp_path, monkeypatch):
    reference = Image.new("RGBA", (40, 60), (30, 50, 90, 128))
    before = reference.tobytes()
    calls = capture_renderer(monkeypatch)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu")
    modifier.modify(request_for(reference_images=[reference]))
    assert len(calls) == 1 and calls[0][1]["reference_images"][0] is reference
    assert reference.mode == "RGBA" and reference.tobytes() == before


def test_conditioning_switch_and_disable_never_reuses_previous_images(tmp_path, monkeypatch):
    calls = capture_renderer(monkeypatch)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu")
    first = request_for(
        reference_images=[Image.new("RGB", (40, 60), "red")],
        options={"controlnets": [{"model": "sd15-canny", "image": "source"}], "reference_scale": 0.4},
    )
    first.control_images = [first.image.copy()]
    second = request_for(reference_images=[Image.new("RGB", (60, 40), "green")],
                         options={"reference_adapter": "sd15-plus", "reference_scale": 1.1})
    for request in (first, second, request_for()):
        modifier.modify(request)
    assert len(calls[0][0].controlnets) == 1
    assert calls[1][0].controlnets == () and not calls[1][1].get("control_images", ())
    assert (calls[0][0].reference_adapter, calls[0][0].reference_scale) == ("sd15-plus-face", 0.4)
    assert (calls[1][0].reference_adapter, calls[1][0].reference_scale) == ("sd15-plus", 1.1)
    assert calls[0][1]["reference_images"][0].getpixel((0, 0)) == (255, 0, 0)
    assert calls[1][1]["reference_images"][0].getpixel((0, 0)) == (0, 128, 0)
    assert calls[2][0].reference_adapter is None and calls[2][0].controlnets == ()
    assert not calls[2][1].get("reference_images", ()) and not calls[2][1].get("control_images", ())


@pytest.mark.parametrize("failure", [RuntimeError("synthetic failure"), DownloadCancelled("cancelled")])
def test_failed_conditioned_render_keeps_caller_owned_images_usable(tmp_path, monkeypatch, failure):
    reference = Image.new("RGB", (40, 60), "purple")
    request = request_for(reference_images=[reference],
                          options={"controlnets": [{"model": "sd15-canny", "image": "source"}]})
    request.control_images = [request.image.copy()]
    original = [image.tobytes() for image in (request.image, request.mask, *request.control_images, reference)]
    calls = capture_renderer(monkeypatch, failure=failure)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu")
    with pytest.raises(type(failure), match=str(failure)):
        modifier.modify(request)
    assert calls[0][1]["source"].closed and calls[0][1]["mask"].closed
    assert [image.tobytes() for image in (request.image, request.mask, *request.control_images, reference)] == original
    assert modifier.last_report is None


def test_public_conditioned_render_keeps_maps_registered_and_references_independent(tmp_path, monkeypatch):
    """Real RM planning is exercised; only numerical generation is replaced."""
    request = request_for((1200, 900), options={
        "working_edge": 128,
        "controlnets": [{"model": "sd15-segmentation", "image": "labels.png"}],
    })
    request.mask = Image.new("L", request.image.size)
    ImageDraw.Draw(request.mask).rectangle((500, 350, 549, 399), fill=255)
    guide = Image.new("RGB", request.image.size, (17, 33, 65))
    guide.paste((129, 5, 201), (500, 0, 1200, 900))
    guide.paste((9, 243, 21), (0, 360, 1200, 900))
    request.control_images = [guide]
    request.reference_images = [Image.new("RGB", (256, 128), "green"), Image.new("RGB", (80, 160), "purple")]
    before = [(image.size, image.tobytes()) for image in (guide, *request.reference_images)]
    calls = []

    def synthetic_model(options, color, alpha, binary, size, padded, **runtime):
        calls.append((options, runtime))
        assert size == padded == (128, 128)
        assert options.reference_adapter == "sd15-plus-face"
        control, = runtime["control_images"]
        expected = guide.crop((372, 222, 678, 528)).resize((128, 128), Image.Resampling.NEAREST)
        assert control.tobytes() == expected.tobytes()
        first, second = runtime["reference_images"]
        assert first.size == (128, 64) and second.size == (64, 128)
        assert first.getpixel((0, 0)) == (0, 128, 0) and second.getpixel((0, 0)) == (128, 0, 128)
        return Image.new("RGB", size, (10, 80, 240)), {"component": {}, "pipeline": "synthetic-conditioned"}

    monkeypatch.setattr(diffusion, "_render_prepared", synthetic_model)
    monkeypatch.setattr(diffusion, "publish_bitmap", lambda *args, **kwargs: None)
    modifier = SD15InpaintModifier(ModelStore(tmp_path), device="cpu")
    output = modifier.modify(request)
    assert len(calls) == 1 and output.size == request.image.size
    assert ImageChops.difference(output, request.image).getbbox() == (500, 350, 550, 400)
    assert output.getpixel((525, 375)) == (10, 80, 240)
    assert modifier.last_report["working_region"] == [372, 222, 678, 528]
    conditioning = modifier.last_report["conditioning"]
    assert conditioning["controls"][0]["model"] == "sd15-segmentation"
    assert [entry["input_size"] for entry in conditioning["references"]] == [[256, 128], [80, 160]]
    assert [(image.size, image.tobytes()) for image in (guide, *request.reference_images)] == before
