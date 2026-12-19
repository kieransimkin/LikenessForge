"""Frontend and workflow contracts without model downloads or GPU inference."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from likenessforge import cli
from likenessforge.config import (
    ForgeConfig,
    load_config,
    modifier_negative_prompt,
    validate_modifier_inputs,
    validate_training_pair,
)
from likenessforge.debug import DebugSink
from likenessforge.types import Box, FaceCandidate
from likenessforge.workflow import RepairWorkflow, TrainingWorkflow, wizard_variants


def _modifier(*, klein=False):
    return SimpleNamespace(
        info=SimpleNamespace(name="flux2-klein-4b" if klein else "sd15-inpaint-lowvram",
                             model_id="synthetic/model", lora_family="flux2-klein" if klein else "sd15"),
        supports_reference_images=False,
        supports_negative_prompt=not klein,
        supports_strength=not klein,
        preferred_size=64,
    )


@pytest.mark.parametrize("klein, explicit, expected", [
    (False, None, ForgeConfig().negative_prompt),
    (False, "", ""),
    (True, None, ""),
    (True, "explicit negative", "explicit negative"),
])
def test_negative_prompt_defaults_preserve_explicit_input(klein, explicit, expected):
    assert modifier_negative_prompt(_modifier(klein=klein), ForgeConfig(), explicit) == expected


def test_configured_negative_prompt_is_not_silently_ignored(tmp_path):
    config_path = tmp_path / "settings.yaml"
    config_path.write_text("negative_prompt: intentional negative\n", encoding="utf-8")
    config = load_config(config_path)
    modifier = _modifier(klein=True)
    negative = modifier_negative_prompt(modifier, config)
    assert negative == "intentional negative"
    with pytest.raises(ValueError, match="negative prompt"):
        validate_modifier_inputs(modifier, negative_prompt=negative)


@pytest.mark.parametrize("command", ["repair", "repair-wizard"])
def test_cli_rejects_extra_references_before_opening_images(monkeypatch, tmp_path, capsys, command):
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "create", lambda *args, **kwargs: _modifier())
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("image opened before validation"))
    with pytest.raises(SystemExit) as error:
        cli.main([command, "missing-source.png", str(tmp_path / "output"), "--reference", "missing-reference.png"])
    assert error.value.code == 2
    assert "does not support additional identity reference" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["repair", "repair-wizard", "train-wizard"])
def test_cli_klein_uses_empty_default_negative_prompt(monkeypatch, tmp_path, command):
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64), "blue").save(source)
    seen = {}
    modifier = _modifier(klein=True)
    monkeypatch.setattr(cli, "create", lambda *args, **kwargs: modifier)

    class Workflow:
        def __init__(self, *args):
            pass

        def repair(self, **kwargs):
            seen.update(kwargs)
            return kwargs["image"].copy()

        def wizard(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(comparison_face_path="face.png", comparison_full_path="full.png",
                                   manifest_path="report.json")

    monkeypatch.setattr(cli, "RepairWorkflow", Workflow)
    monkeypatch.setattr(cli, "TrainingWorkflow", Workflow)
    args = [command, str(source)]
    if command == "train-wizard":
        args.append(str(source))
    args.append(str(tmp_path / "out.png"))
    if command == "train-wizard":
        args += ["--trigger", "subject"]
    assert cli.main(args) == 0
    assert seen["negative_prompt"] == ""


@pytest.mark.parametrize("option,value,match", [
    ("--negative-prompt", "blur", "negative prompt"),
    ("--strength", "0.5", "strength does not apply"),
])
def test_cli_rejects_unsupported_klein_input_before_image_reads(monkeypatch, tmp_path, capsys, option, value, match):
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "create", lambda *args, **kwargs: _modifier(klein=True))
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("image opened before validation"))
    with pytest.raises(SystemExit):
        cli.main(["repair", "missing.png", "out.png", option, value])
    assert match in capsys.readouterr().err


def test_training_low_vram_boolean_does_not_override_inference_profile(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "create", lambda kind, name, store, **options: seen.update(options))
    config = ForgeConfig(low_vram="sequential")
    cli._plugin(SimpleNamespace(low_vram=True), config, object(), "modifier")
    assert seen["low_vram"] == "sequential"
    assert callable(seen["progress_callback"])


def test_external_modifier_inputs_remain_supported():
    external = SimpleNamespace()
    validate_modifier_inputs(external, reference_images=[object()], negative_prompt="blur", options={"strength": 0.5})
    assert modifier_negative_prompt(external, ForgeConfig()) == ForgeConfig().negative_prompt


def test_klein_wizard_presets_use_distilled_model_settings():
    from rastermoves.diffusion import DiffusionOptions

    for variant in wizard_variants("flux2-klein-4b-lowvram", "thorough"):
        assert "strength" not in variant.options
        assert variant.options["guidance"] == 1
        DiffusionOptions(mode="edit", model="flux2-klein-4b-q5-k-s", prompt="repair",
                         **variant.options).validate()


def test_workflow_rejects_references_before_detection():
    detector = SimpleNamespace(detect=lambda _: pytest.fail("detector called"))
    workflow = RepairWorkflow(detector, None, _modifier())
    with pytest.raises(ValueError, match="additional identity reference"):
        workflow.repair(Image.new("RGB", (64, 64)), 0, None, "repair", "",
                        reference_images=[Image.new("RGB", (64, 64))])


def test_training_pair_checks_exact_rastermoves_model():
    trainer = _modifier(klein=True)
    modifier = _modifier(klein=True)
    trainer.raster_model = "klein-base"
    modifier.raster_model = "klein-distilled"
    with pytest.raises(ValueError, match="does not match validation model"):
        validate_training_pair(trainer, modifier)


def test_workflow_validates_requests_and_records_generation_provenance():
    face = FaceCandidate(0, Box(16, 16, 48, 48))
    detector = SimpleNamespace(info=SimpleNamespace(name="synthetic"), detect=lambda _: [face])
    segmenter = SimpleNamespace(info=SimpleNamespace(name="synthetic"),
                                segment=lambda image, _: Image.new("L", image.size, 255))
    modifier = _modifier()
    calls = []
    modifier.validate_request = lambda request: calls.append(("validate", request.seed))

    def modify(request):
        calls.append(("render", request.seed))
        modifier.last_report = {"software": "RasterMoves", "software_version": "0.9.0", "seed": request.seed}
        return request.image.copy()

    modifier.modify = modify
    trace = DebugSink(False)
    workflow = RepairWorkflow(detector, segmenter, modifier, trace)
    workflow.repair(Image.new("RGB", (64, 64)), 0, None, "repair", "", seed=18)
    assert calls == [("validate", 18), ("render", 18)]
    report = next(record for record in trace.records if record["step"] == "generation_report")
    assert report["report"]["software"] == "RasterMoves"
    assert report["report"]["seed"] == 18


def test_training_validation_failure_precedes_training(monkeypatch, tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64)).save(source)
    face = FaceCandidate(0, Box(16, 16, 48, 48))
    detector = SimpleNamespace(info=SimpleNamespace(name="synthetic"), detect=lambda _: [face])
    segmenter = SimpleNamespace(info=SimpleNamespace(name="synthetic"),
                                segment=lambda image, _: Image.new("L", image.size, 255))
    modifier = _modifier()
    trainer = SimpleNamespace(info=SimpleNamespace(name="sd15-lora", lora_family="sd15"))
    training = TrainingWorkflow(detector, segmenter, trainer)
    monkeypatch.setattr(training, "train", lambda *args, **kwargs: pytest.fail("training must not start"))

    def reject(_request):
        raise ValueError("incompatible validation recipe")

    modifier.validate_request = reject
    repair = RepairWorkflow(detector, segmenter, modifier)
    with pytest.raises(ValueError, match="incompatible validation recipe"):
        training.wizard([source], Image.new("RGB", (64, 64)), repair, tmp_path / "results",
                        "subject", prompt="repair", negative_prompt="")


@pytest.mark.parametrize("command", ["repair", "repair-wizard", "train-wizard"])
def test_cli_forwards_ordered_guides_and_independent_references(monkeypatch, tmp_path, command):
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    source = tmp_path / "scene.png"
    Image.new("RGB", (80, 60), "blue").save(source)
    reference1, reference2 = tmp_path / "z-front.png", tmp_path / "a-profile.png"
    Image.new("RGB", (30, 50), "red").save(reference1)
    Image.new("RGB", (60, 20), "green").save(reference2)
    seen = {}

    class Workflow:
        def __init__(self, *args):
            pass

        def repair(self, **kwargs):
            seen.update(kwargs)
            return kwargs["image"].copy()

        def wizard(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(comparison_face_path="face.png", comparison_full_path="full.png",
                                   manifest_path="report.json")

    monkeypatch.setattr(cli, "RepairWorkflow", Workflow)
    monkeypatch.setattr(cli, "TrainingWorkflow", Workflow)
    args = [command, str(tmp_path if command == "train-wizard" else source)]
    if command == "train-wizard":
        args += [str(source)]
    args += [str(tmp_path / "output.png"), "--reference", str(reference1), "--reference", str(reference2),
             "--reference-adapter", "sd15-plus", "--reference-scale", "0.75",
             "--controlnet", "sd15-canny", "source", "--controlnet", "sd15-depth", str(source),
             "--control-scale", "0.4", "--control-scale", "0.7", "--control-end", "0.85",
             "--control-preprocessor", "canny", "--control-preprocessor", "none"]
    if command == "train-wizard":
        args += ["--trigger", "subject"]
    assert cli.main(args) == 0
    options = seen["modifier_options"]
    assert options["reference_adapter"] == "sd15-plus"
    assert options["reference_scale"] == 0.75
    assert [guide["model"] for guide in options["controlnets"]] == ["sd15-canny", "sd15-depth"]
    assert [guide["scale"] for guide in options["controlnets"]] == [0.4, 0.7]
    assert [guide["end"] for guide in options["controlnets"]] == [0.85, 0.85]
    assert [guide["preprocessor"] for guide in options["controlnets"]] == ["canny", "none"]
    assert options["controlnets"][0]["image"] == "source"
    assert [image.size for image in seen["reference_images"]] == [(30, 50), (60, 20)]
    assert seen["reference_images"][0].getpixel((0, 0)) == (255, 0, 0)
    if command == "train-wizard":
        assert seen["source_dir"] == tmp_path
        assert seen["validation_image"].size == (80, 60)


@pytest.mark.parametrize("arguments, message", [
    (["--control-scale", "0.4"], "requires --controlnet"),
    (["--controlnet", "sd15-canny", "source", "--control-scale", "0.4", "--control-scale", "0.5"],
     "one value per ControlNet"),
    (["--controlnet", "sdxl-canny", "source"], "requires sdxl"),
    (["--controlnet", "sd15-depth", "source", "--control-preprocessor", "canny"], "Canny preprocessing"),
    (["--reference-adapter", "sd15-plus"], "reference image"),
    (["--reference", "missing.png", "--reference-adapter", "sdxl-plus"], "does not match"),
    (["--modifier", "flux2-klein-4b", "--controlnet", "sd15-canny", "source"], "ControlNet"),
    (["--modifier", "flux2-klein-4b", "--reference", "missing.png", "--reference-scale", "0.4"], "scale"),
    (["--reference", "missing.png"] * 9, "eight"),
])
def test_cli_conditioning_errors_precede_private_image_reads(monkeypatch, tmp_path, capsys, arguments, message):
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "load_rgb_image", lambda *args: pytest.fail("read before validation"))
    with pytest.raises(SystemExit) as error:
        cli.main(["repair", "missing-source.png", "out.png", *arguments])
    assert error.value.code == 2
    assert message.lower() in capsys.readouterr().err.lower()


@pytest.mark.parametrize("command, expected", [("controlnet-models", 16), ("reference-adapters", 4)])
def test_cli_catalogue_uses_canonical_rastermoves_records_without_model_store(monkeypatch, capsys, command, expected):
    monkeypatch.setattr(cli, "ModelStore", lambda *args: pytest.fail("catalogue does not need a model cache"))
    assert cli.main([command, "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == expected
    assert {row["family"] for row in rows} == {"sd15", "sdxl"}
    assert all(len(row["revision"]) == 40 for row in rows)


def test_cli_output_cannot_replace_identity_reference_hardlink(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    source = tmp_path / "source.png"
    reference = tmp_path / "reference.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (64, 64), "blue").save(source)
    Image.new("RGB", (20, 30), "red").save(reference)
    output.hardlink_to(reference)
    before = reference.read_bytes()
    monkeypatch.setattr(cli, "load_rgb_image", lambda *args: pytest.fail("read before alias check"))
    with pytest.raises(SystemExit):
        cli.main(["repair", str(source), str(output), "--reference", str(reference)])
    assert "overwrite" in capsys.readouterr().err.lower()
    assert reference.read_bytes() == before
