import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from likenessforge import cli
from likenessforge.model_store import ModelStore
from likenessforge.plugins.modifiers.diffusers_inpaint import SD15InpaintModifier
from likenessforge.plugins.modifiers.flux2_klein import Flux2KleinModifier
from likenessforge.plugins.trainers.diffusers_scripts import SD15LoraTrainer


def fake_snapshot(monkeypatch, store):
    from rastermoves import diffusion
    snapshot = store.root / "diffusion-hub" / "synthetic-snapshot"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"synthetic": true}', encoding="utf-8")
    calls = []

    def download(options, **runtime):
        calls.append((options, runtime))
        runtime["progress"](50.0, "Checking synthetic cached files")
        return snapshot, {"repo_id": "synthetic/model", "revision": "fixed", "files": [
            {"filename": "config.json", "size": (snapshot / "config.json").stat().st_size},
        ]}
    monkeypatch.setattr(diffusion, "download_pipeline", download)
    return snapshot, calls


def test_setup_and_readiness_use_canonical_recipe_and_same_training_base(monkeypatch, tmp_path):
    store = ModelStore(tmp_path)
    snapshot, calls = fake_snapshot(monkeypatch, store)
    modifier = SD15InpaintModifier(store, device="cuda", offline=True)
    assert not modifier.is_model_cached()
    assert modifier.prepare_model() == snapshot
    assert modifier.is_model_cached()
    assert len(calls) == 1
    options, runtime = calls[0]
    assert (options.model, options.mode) == ("sd15", "repaint")
    assert runtime["cache_dir"] == store.root and runtime["offline"] is True
    assert SD15LoraTrainer(store).is_model_cached()
    (snapshot / "config.json").write_text("truncated", encoding="utf-8")
    assert not modifier.is_model_cached()


def test_klein_setup_includes_gguf_and_forwards_progress(monkeypatch, tmp_path):
    from rastermoves import flux
    events = []
    store = ModelStore(tmp_path, progress_callback=events.append)
    snapshot, _ = fake_snapshot(monkeypatch, store)
    transformer = store.root / "checkpoints" / "synthetic.gguf"
    transformer.parent.mkdir()
    transformer.write_bytes(b"GGUF-synthetic")
    calls = []

    def acquire(cache, **kwargs):
        calls.append((cache, kwargs))
        kwargs["status"]("Verifying synthetic GGUF")
        kwargs["byte_progress"]("Synthetic transfer")(4, 16)
        kwargs["cancel"]()
        return transformer, {"repo_id": "synthetic/gguf", "revision": "fixed",
                             "filename": transformer.name, "size": transformer.stat().st_size}, transformer.stat()

    monkeypatch.setattr(flux, "acquire_gguf", acquire)
    modifier = Flux2KleinModifier(store, offline=True)
    assert modifier.prepare_model() == snapshot and modifier.is_model_cached()
    assert calls[0][1]["model"] == "flux2-klein-4b-q5-k-s"
    assert calls[0][1]["offline"] is True
    assert any(event.stage == "rastermoves_progress" and event.fraction == 0.5 for event in events)
    assert any(event.unit == "B" and event.fraction == 0.25 for event in events)
    assert events[-1].stage == "model_ready"
    transformer.unlink()
    assert not modifier.is_model_cached()


@pytest.mark.parametrize("options", [{"revision": "other"}, {"variant": "fp32"}, {"low_vram": "bnb4"}])
def test_legacy_recipe_overrides_fail_without_download(monkeypatch, tmp_path, options):
    from rastermoves import diffusion
    monkeypatch.setattr(diffusion, "download_pipeline", lambda *a, **kw: pytest.fail("download attempted"))
    with pytest.raises(ValueError):
        SD15InpaintModifier(ModelStore(tmp_path), **options).prepare_model()


def test_cli_model_download_uses_plugin_setup_and_config(monkeypatch, tmp_path, capsys):
    seen = {}

    def create(kind, name, store, **options):
        seen.update(kind=kind, name=name, options=options)
        return SimpleNamespace(prepare_model=lambda: tmp_path)

    config = tmp_path / "config.yaml"
    config.write_text("modifier:\n  name: sd15-inpaint-lowvram\n  options:\n    offline: true\n    device: cpu\n")
    monkeypatch.setattr(cli, "create", create)
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    assert cli.main(["models", "download", "sd15-inpaint-lowvram", "--config", str(config)]) == 0
    assert seen == {"kind": "modifier", "name": "sd15-inpaint-lowvram",
                    "options": {"offline": True, "device": "cpu"}}
    assert str(tmp_path) in capsys.readouterr().out


def test_cache_status_does_not_load_torch_for_automatic_device(monkeypatch, tmp_path):
    store = ModelStore(tmp_path)
    fake_snapshot(monkeypatch, store)
    modifier = SD15InpaintModifier(store)
    modifier.prepare_model()
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith(("torch", "diffusers", "rastermoves")):
            pytest.fail(f"Cache refresh imported model engine: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert modifier.is_model_cached()


def test_cache_receipt_cannot_point_outside_project(monkeypatch, tmp_path):
    store = ModelStore(tmp_path)
    fake_snapshot(monkeypatch, store)
    modifier = SD15InpaintModifier(store)
    modifier.prepare_model()
    path = next((store.root / "likenessforge-selections").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["files"][0]["path"] = "../../outside"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert not modifier.is_model_cached()


def test_setup_failure_reports_error_and_leaves_no_ready_receipt(monkeypatch, tmp_path):
    from rastermoves import diffusion
    events = []
    store = ModelStore(tmp_path, progress_callback=events.append)

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic download interrupted")

    monkeypatch.setattr(diffusion, "download_pipeline", fail)
    modifier = SD15InpaintModifier(store)
    with pytest.raises(RuntimeError, match="interrupted"):
        modifier.prepare_model()
    assert events[-1].stage == "model_error"
    assert not modifier.is_model_cached()


def test_project_temp_preflight_fails_before_model_download(monkeypatch, tmp_path):
    from rastermoves import diffusion, temporary
    original = Path.open

    def denied(path, *args, **kwargs):
        if path.name == ".access-probe":
            raise PermissionError("synthetic denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)
    monkeypatch.setattr(diffusion, "download_pipeline", lambda *a, **kw: pytest.fail("download attempted"))
    with pytest.raises(temporary.TemporaryStorageError, match="preflight"):
        SD15InpaintModifier(ModelStore(tmp_path)).prepare_model()


def test_completed_training_updates_model_availability_without_downloading(monkeypatch, tmp_path):
    from likenessforge import raster_backend

    store = ModelStore(tmp_path)
    snapshot = store.root / "diffusion-hub" / "synthetic"
    snapshot.mkdir(parents=True)
    component = snapshot / "config.json"
    component.write_bytes(b"synthetic")
    monkeypatch.setattr(raster_backend, "_cached_asset", lambda *a: component)
    run = tmp_path / "training" / "subject" / "runs" / ("a" * 32)
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({
        "status": "complete", "base_inventory": {"base": {
            "repo_id": "synthetic/model", "revision": "fixed",
            "files": [{"filename": "config.json", "size": component.stat().st_size}],
        }},
    }), encoding="utf-8")
    raster_backend.remember_training_assets(store, "sd15", "repaint", run / "adapter.safetensors")
    assert SD15LoraTrainer(store).is_model_cached()
