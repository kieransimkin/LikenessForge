"""Exercise RasterMoves dataset and adapter provenance with synthetic model execution."""
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from rastermoves.errors import UpscaleError

from likenessforge import raster_backend
from likenessforge.model_store import ModelStore
from likenessforge.plugins.trainers import diffusers_scripts
from likenessforge.plugins.trainers.rastermoves import (
    Flux2KleinLoraTrainer,
    SD15LoraTrainer,
    SDXLLoraTrainer,
)
from likenessforge.types import TrainingRequest


@pytest.fixture
def training_case(tmp_path, monkeypatch):
    from rastermoves import training

    # Neither these integration checks nor the model-free failure cases may
    # reach a model publisher. Only the numeric trainer is replaced.
    monkeypatch.setenv("VIBEFLOW_AUTOSTART", "0")
    monkeypatch.setenv("VIBEFLOW_MOVES", "0")

    def no_download(*args, **kwargs):
        raise AssertionError("A synthetic trainer test tried to download model weights")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", no_download)
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", no_download)
    events, logs, calls = [], [], []
    store = ModelStore(tmp_path, progress_callback=events.append)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for index in range(2):
        Image.new("RGB", (32, 32), (index * 20, 40, 60)).save(prepared / f"face-{index}.png")
    request = TrainingRequest(
        prepared, tmp_path / "output", "photo of lf_synthetic person", 512,
        max_train_steps=12, rank=4, learning_rate=0.0002,
        gradient_accumulation_steps=3, mixed_precision="auto",
    )

    def simulate_training(name, options, cache_dir, **runtime):
        folder = training.dataset_dir(name, cache_dir)
        samples = training.require_captioned(folder)
        assert len(samples) == 2
        assert {sample.caption for sample in samples} == {request.instance_prompt}
        manifest = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
        assert manifest["trigger"] == request.instance_prompt
        calls.append((name, options, cache_dir, runtime))
        runtime["progress"](25.0, "Synthetic training progress")
        run_id = "1" * 32
        run = folder / "runs" / run_id
        run.mkdir()
        adapter = run / "adapter.safetensors"
        adapter.write_bytes(b"synthetic adapter bytes; no real model weights")
        record = {
            "status": "complete", "dataset": name, "run_id": run_id,
            "target": training.target_identity(options.model, None, options.mode, cache_dir),
            "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        }
        (run / "run.json").write_text(json.dumps(record), encoding="utf-8")
        return f"training:{name}/{run_id}"

    monkeypatch.setattr(training, "train_dataset", simulate_training)
    return store, request, calls, events, logs


@pytest.mark.parametrize("trainer_class, model, mode", [
    (SD15LoraTrainer, "sd15", "repaint"),
    (SDXLLoraTrainer, "sdxl", "repaint"),
    (Flux2KleinLoraTrainer, "flux2-klein-4b-q5-k-s", "edit"),
])
def test_train_and_export_matching_completed_rastermoves_run(training_case, trainer_class, model, mode):
    from rastermoves import training

    store, request, calls, events, logs = training_case
    request.low_vram = True
    trainer = trainer_class(store, offline=True, progress_callback=logs.append)
    before = {path.name: path.read_bytes() for path in request.dataset_dir.iterdir()}
    result = trainer.train(request)
    assert result == request.output_dir / "adapter.safetensors"
    assert len(calls) == 1
    name, options, cache, runtime = calls[0]
    assert (options.model, options.mode) == (model, mode)
    assert (options.steps, options.rank, options.learning_rate) == (12, 4, 0.0002)
    assert options.gradient_accumulation == 3
    assert options.precision == "auto" and options.device == "cuda"
    assert options.training_offload == ("linear" if mode == "edit" else "auto")
    assert cache == store.rastermoves_cache.resolve() and runtime["offline"] is True
    assert runtime["cancelled"] is None
    receipt_path = result.with_name(result.name + ".rastermoves.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt == {
        "version": 1,
        "adapter": f"training:{name}/{'1' * 32}",
        "cache_dir": str(cache),
        "model": model,
        "mode": mode,
        "sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
    }
    original = training.resolve_trained_adapter(
        receipt["adapter"], cache, family=model, mode=mode, verify_target=True,
    )
    assert original != result and original.read_bytes() == result.read_bytes()
    selections = raster_backend.lora_selection(store, result, 0.8, model, mode)
    assert [(selection.name, selection.weight) for selection in selections] == [(receipt["adapter"], 0.8)]
    assert "Synthetic training progress" in logs
    assert any(event.description == "Synthetic training progress" and event.fraction == 0.25
               for event in events)
    assert {path.name: path.read_bytes() for path in request.dataset_dir.iterdir()} == before
    assert not list(request.output_dir.glob(".lf-export-*"))


def test_existing_export_is_preserved_before_training(training_case):
    store, request, calls, _, _ = training_case
    request.output_dir.mkdir()
    original = request.output_dir / "adapter.safetensors"
    original.write_bytes(b"existing result")
    with pytest.raises(FileExistsError, match="fresh training output"):
        SD15LoraTrainer(store).train(request)
    assert calls == [] and original.read_bytes() == b"existing result"
    assert not (store.project_root / "training").exists()


@pytest.mark.parametrize("extra_args, options, expected", [
    (["--use_8bit_adam"], {}, "--extra-arg"),
    ([], {"revision": "unreviewed-revision"}, "pinned base model"),
    ([], {"device": "cpu"}, "requires CUDA"),
    ([], {"encoded_cache": "unsafe"}, "encoded cache"),
])
def test_invalid_settings_fail_before_dataset_or_output_creation(training_case, extra_args, options, expected):
    store, request, calls, _, _ = training_case
    request.extra_args = extra_args
    with pytest.raises((ValueError, UpscaleError), match=expected):
        SD15LoraTrainer(store, **options).train(request)
    assert calls == []
    assert not request.output_dir.exists()
    assert not (store.project_root / "training").exists()


def test_klein_explicit_fp16_is_not_silently_replaced(training_case):
    store, request, calls, _, _ = training_case
    request.mixed_precision = "fp16"
    with pytest.raises(UpscaleError, match="auto/BF16/FP32"):
        Flux2KleinLoraTrainer(store).train(request)
    assert calls == [] and not request.output_dir.exists()


def test_cancelled_request_does_not_import_private_data(training_case):
    from rastermoves.errors import DownloadCancelled

    store, request, calls, _, _ = training_case
    with pytest.raises(DownloadCancelled, match="cancelled"):
        SD15LoraTrainer(store, cancelled=lambda: True).train(request)
    assert calls == [] and not request.output_dir.exists()
    assert not (store.project_root / "training").exists()


def test_failed_training_never_exports_an_adapter(training_case, monkeypatch):
    from rastermoves import training

    store, request, calls, _, _ = training_case

    def fail(*args, **kwargs):
        raise RuntimeError("Synthetic interrupted trainer")

    monkeypatch.setattr(training, "train_dataset", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        SD15LoraTrainer(store).train(request)
    assert calls == []
    assert list(request.output_dir.iterdir()) == []
    datasets = training.datasets(store.rastermoves_cache)
    assert len(datasets) == 1
    assert training.ready_adapter(datasets[0], "sd15", None, "repaint", store.rastermoves_cache) is None


def test_output_preflight_fails_before_training(training_case, monkeypatch):
    from rastermoves import temporary

    store, request, calls, _, _ = training_case

    def inaccessible(*args, **kwargs):
        raise OSError("Synthetic atomic rename denied")

    monkeypatch.setattr(temporary, "TemporaryDirectory", inaccessible)
    with pytest.raises(OSError, match="rename denied"):
        SD15LoraTrainer(store).train(request)
    assert calls == [] and not (store.project_root / "training").exists()


def test_adapter_modified_during_copy_is_not_exported(training_case, monkeypatch):
    from likenessforge.plugins.trainers import rastermoves as trainer_module

    store, request, _, _, _ = training_case
    copy = trainer_module.shutil.copyfile

    def mutate_source(source, destination, *args, **kwargs):
        result = copy(source, destination, *args, **kwargs)
        if Path(source).name == "adapter.safetensors":
            Path(source).write_bytes(b"changed during copy")
        return result

    monkeypatch.setattr(trainer_module.shutil, "copyfile", mutate_source)
    with pytest.raises(UpscaleError, match="checksum changed"):
        SD15LoraTrainer(store).train(request)
    assert list(request.output_dir.iterdir()) == []


def test_trainer_setup_uses_same_rastermoves_recipe(training_case, monkeypatch):
    store, _, _, _, _ = training_case
    calls = []
    monkeypatch.setattr(raster_backend, "prepare_model", lambda *args: calls.append(args) or store.root)
    monkeypatch.setattr(raster_backend, "is_model_cached", lambda *args: calls.append(args) or True)
    trainer = Flux2KleinLoraTrainer(store, offline=True)
    assert trainer.prepare_model() == store.root
    assert trainer.is_model_cached()
    assert calls == [(store, trainer.model, "edit", {"offline": True})] * 2


def test_old_trainer_imports_resolve_to_rastermoves_implementations():
    assert diffusers_scripts.SD15LoraTrainer is SD15LoraTrainer
    assert diffusers_scripts.SDXLLoraTrainer is SDXLLoraTrainer
    assert diffusers_scripts.Flux2KleinLoraTrainer is Flux2KleinLoraTrainer
