"""Synthetic crop alignment, input ownership and wizard conditioning checks."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from likenessforge import conditioning
from likenessforge.config import validate_modifier_inputs
from likenessforge.image_ops import square_crop_box
from likenessforge.types import Box, FaceCandidate
from likenessforge.workflow import RepairWorkflow, TrainingWorkflow


class Detector:
    info = SimpleNamespace(name="synthetic-detector")

    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return [FaceCandidate(0, Box(100, 20, 150, 70))]


class Segmenter:
    info = SimpleNamespace(name="synthetic-segmenter")

    def segment(self, image, face):
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).ellipse(face.box.as_tuple(), fill=255)
        return mask


class Modifier:
    info = SimpleNamespace(name="sd15-inpaint-lowvram", model_id="synthetic/base", lora_family="sd15")
    raster_model = "sd15"
    preferred_size = 64

    def __init__(self, **options):
        self.options = options
        self.calls = []
        self.validated = []
        self.retained_controls = []

    def validate_conditioning_inputs(self, *, reference_images=None, options=None):
        settings = {**self.options, **(options or {})}
        for selection in conditioning.controlnet_selections(settings):
            selection.validate("sd15")

    def validate_request(self, request):
        self.validated.append((tuple(request.reference_images), len(request.control_images)))

    def modify(self, request):
        self.retained_controls.extend(request.control_images)
        self.calls.append({
            "source": np.array(request.image),
            "controls": [np.array(image) for image in request.control_images],
            "references": tuple(request.reference_images),
            "options": request.options,
        })
        return request.image.copy()


class Trainer:
    info = SimpleNamespace(name="sd15-lora", model_id="synthetic/base", lora_family="sd15")
    raster_model = "sd15"
    preferred_size = 64

    def __init__(self):
        self.calls = 0

    def train(self, request):
        self.calls += 1
        request.output_dir.mkdir(parents=True, exist_ok=True)
        path = request.output_dir / "adapter.safetensors"
        path.write_bytes(b"synthetic placeholder; not model weights")
        return path


def scene():
    ys, xs = np.indices((80, 160))
    return Image.fromarray(np.stack((xs, ys, (xs + ys) % 256), axis=-1).astype(np.uint8))


def guide_options(image="source", *, preprocessor="canny"):
    return {"controlnets": [{"model": "sd15-canny", "image": image, "preprocessor": preprocessor,
                             "scale": 0.7, "start": 0.1, "end": 0.8}]}


@pytest.mark.parametrize("value", [None, "sd15-canny", [{"model": "sd15-canny"}],
                                    [{"model": "sd15-canny", "image": ""}],
                                    [{"model": "sd15-canny", "image": "source", "typo": 1}],
                                    [{"model": "unlisted", "image": "source"}],
                                    [{"model": "sd15-depth", "image": "source", "preprocessor": "canny"}]])
def test_control_settings_reject_ambiguous_or_unknown_inputs(value):
    with pytest.raises((ValueError, TypeError)):
        conditioning.controlnet_selections({"controlnets": value})


def test_canny_source_crop_is_pixel_aligned_and_references_keep_independent_framing():
    image = scene()
    references = [Image.new("RGB", (19, 31), "red"), Image.new("RGB", (61, 17), "blue")]
    modifier = Modifier(**guide_options())
    workflow = RepairWorkflow(Detector(), Segmenter(), modifier)
    workflow.repair(image, 0, None, "portrait", "", crop_margin=0.8, reference_images=references)
    call = modifier.calls[0]
    assert np.array_equal(call["source"], call["controls"][0])
    assert call["references"] == tuple(references)
    assert [reference.size for reference in references] == [(19, 31), (61, 17)]
    assert references[0].getpixel((0, 0)) == (255, 0, 0)
    assert image.getpixel((159, 79)) == (159, 79, 238)
    with pytest.raises(ValueError, match="closed"):
        modifier.retained_controls[0].getpixel((0, 0))


def test_prepared_palette_map_uses_same_nonsquare_fit_without_blending_labels(tmp_path):
    image = scene()
    guide = Image.new("RGB", image.size, "black")
    ImageDraw.Draw(guide).rectangle((80, 0, 120, 79), fill=(0, 255, 0))
    path = tmp_path / "semantic.png"
    guide.save(path)
    options = guide_options(str(path), preprocessor="none")
    modifier = Modifier(**options)
    RepairWorkflow(Detector(), Segmenter(), modifier).repair(image, 0, None, "portrait", "", crop_margin=0.8)
    crop_box = square_crop_box(Box(100, 20, 150, 70), image.size, 0.8)
    assert crop_box.width != crop_box.height
    expected = ImageOps.fit(guide.crop(crop_box.as_tuple()), (64, 64), Image.Resampling.NEAREST)
    actual = modifier.calls[0]["controls"][0]
    assert np.array_equal(actual, np.array(expected))
    assert set(map(tuple, actual.reshape(-1, 3))) == {(0, 0, 0), (0, 255, 0)}


@pytest.mark.parametrize("mode,size", [("RGB", (79, 160)), ("RGBA", (160, 80)), ("I;16", (160, 80))])
def test_bad_guide_rejected_before_detection(tmp_path, mode, size):
    path = tmp_path / "bad.png"
    Image.new(mode, size).save(path)
    modifier = Modifier(**guide_options(str(path), preprocessor="none"))
    detector = Detector()
    with pytest.raises(ValueError):
        RepairWorkflow(detector, Segmenter(), modifier).repair(scene(), 0, None, "portrait", "")
    assert detector.calls == 0
    assert not modifier.calls


def test_animated_map_is_not_silently_reduced_to_first_frame(tmp_path):
    path = tmp_path / "animated.gif"
    Image.new("RGB", (160, 80), "red").save(
        path, save_all=True, append_images=[Image.new("RGB", (160, 80), "blue")], duration=50,
    )
    with pytest.raises(ValueError, match="single opaque"):
        conditioning.load_control_images(guide_options(path), scene())


def test_exif_orientation_is_applied_before_matching_source_and_guide(tmp_path):
    image = scene()
    image.getexif()[274] = 6
    path = tmp_path / "oriented.png"
    image.save(path, exif=image.getexif())
    loaded = conditioning.load_rgb_image(path)
    assert loaded.size == (80, 160)
    assert loaded.filename == str(path)
    controls = conditioning.load_control_images(guide_options(path), loaded)
    assert np.array_equal(np.array(loaded), np.array(controls[0]))
    assert image.size == (160, 80)
    assert image.getexif()[274] == 6


def test_repair_wizard_reads_guide_once_and_crops_it_for_every_candidate(tmp_path, monkeypatch):
    path = tmp_path / "guide.png"
    scene().save(path)
    opened = []
    original = Image.open

    def record_open(value, *args, **kwargs):
        if Path(value) == path:
            opened.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(conditioning.Image, "open", record_open)
    modifier = Modifier()
    refs = [Image.new("RGB", (20, 30))]
    run = RepairWorkflow(Detector(), Segmenter(), modifier).wizard(
        scene(), tmp_path / "sweep", 0, None, "portrait", "", preset="quick", reference_images=refs,
        modifier_options=guide_options(path),
    )
    assert len(opened) == 1
    assert len(modifier.calls) == 4
    assert all(np.array_equal(call["source"], call["controls"][0]) for call in modifier.calls)
    assert all(call["references"] == tuple(refs) for call in modifier.calls)
    assert not np.array_equal(modifier.calls[0]["source"], modifier.calls[2]["source"])
    manifest = json.loads(run.manifest_path.read_text())
    assert manifest["conditioning"]["controlnets"][0]["image"] == "file"
    assert str(path) not in json.dumps(manifest["conditioning"])


def test_training_validation_receives_guides_and_separate_references_before_first_train(tmp_path):
    training_photo = tmp_path / "training.png"
    scene().save(training_photo)
    references = [Image.new("RGB", (33, 17), "red")]
    detector, modifier, trainer = Detector(), Modifier(), Trainer()
    training = TrainingWorkflow(detector, Segmenter(), trainer)
    repair = RepairWorkflow(detector, Segmenter(), modifier)
    original_train = trainer.train

    def check_prevalidated(request):
        assert modifier.validated[0] == (tuple(references), 1)
        return original_train(request)

    trainer.train = check_prevalidated
    run = training.wizard(
        [training_photo], scene(), repair, tmp_path / "training-sweep", "subject",
        prompt="portrait", preset="quick", reference_images=references, modifier_options=guide_options(),
    )
    assert trainer.calls == 3
    assert len(modifier.calls) == 3
    assert all(call["references"] == tuple(references) for call in modifier.calls)
    assert all(np.array_equal(call["controls"][0], modifier.calls[0]["controls"][0]) for call in modifier.calls)
    assert json.loads(run.manifest_path.read_text())["validation_conditioning"]["reference_count"] == 1


def test_invalid_validation_map_fails_before_training_or_detection(tmp_path):
    source = tmp_path / "training.png"
    scene().save(source)
    wrong = tmp_path / "wrong.png"
    Image.new("RGB", (10, 10)).save(wrong)
    detector, trainer = Detector(), Trainer()
    training = TrainingWorkflow(detector, Segmenter(), trainer)
    repair = RepairWorkflow(detector, Segmenter(), Modifier())
    with pytest.raises(ValueError, match="dimensions"):
        training.wizard([source], scene(), repair, tmp_path / "sweep", "subject", prompt="portrait",
                        modifier_options=guide_options(wrong))
    assert trainer.calls == detector.calls == 0


def test_output_guards_reject_direct_paths_and_hardlinks(tmp_path):
    path = tmp_path / "reference.png"
    scene().save(path)
    alias = tmp_path / "alias.png"
    alias.hardlink_to(path)
    for output in (path, alias):
        with pytest.raises(ValueError, match="overwrite"):
            conditioning.validate_output_paths(output, reference_images=[path])
        with pytest.raises(ValueError, match="overwrite"):
            conditioning.validate_output_paths(output, options=guide_options(path))
    conditioning.validate_output_paths(tmp_path / "new.png", source=path)


def test_wizard_guards_output_before_detection(tmp_path):
    output = tmp_path / "sweep"
    output.mkdir()
    path = output / "comparison-face.png"
    scene().save(path)
    detector = Detector()
    with pytest.raises(ValueError, match="overwrite"):
        RepairWorkflow(detector, Segmenter(), Modifier()).wizard(
            scene(), output, 0, None, "portrait", "", modifier_options=guide_options(path),
        )
    assert detector.calls == 0


def test_custom_modifier_cannot_silently_ignore_guides():
    with pytest.raises(ValueError, match="does not support ControlNet"):
        validate_modifier_inputs(SimpleNamespace(options=guide_options()))


def test_failure_closes_owned_guide_copies_but_preserves_caller_images(monkeypatch):
    source = scene()
    references = [Image.new("RGB", (20, 30), "red")]
    retained = []
    load = conditioning.load_control_images

    def capture(options, image):
        result = load(options, image)
        retained.extend(result)
        return result

    monkeypatch.setattr(conditioning, "load_control_images", capture)
    modifier = Modifier(**guide_options())

    def fail(request):
        retained.extend(request.control_images)
        raise RuntimeError("Synthetic cancellation")

    modifier.modify = fail
    with pytest.raises(RuntimeError, match="Synthetic cancellation"):
        RepairWorkflow(Detector(), Segmenter(), modifier).repair(
            source, 0, None, "portrait", "", reference_images=references,
        )
    assert len(retained) == 2
    for owned in retained:
        with pytest.raises(ValueError, match="closed"):
            owned.getpixel((0, 0))
    assert source.getpixel((1, 2)) == (1, 2, 3)
    assert references[0].getpixel((0, 0)) == (255, 0, 0)
