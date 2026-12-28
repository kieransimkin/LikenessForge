import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PIL import Image
from PySide6.QtWidgets import QApplication

from likenessforge.gui.app import (
    DropFileLineEdit,
    DropFileListWidget,
    LikenessForgeWindow,
)


def test_gui_exposes_model_and_workflow_controls():
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    try:
        from likenessforge.config import ForgeConfig
        defaults = ForgeConfig()
        for kind in ("detector", "segmenter", "modifier", "trainer"):
            assert window.models.selected(kind) == getattr(defaults, kind).name
        assert "is compatible" in window.models.compatibility.text()
        assert not window.windowIcon().isNull()
        assert window.models.segmenter.count() >= 2
        assert window.models.modifier.count() >= 3
        assert window.models.trainer.count() >= 3
        assert window.tabs.count() == 4
        assert window.tabs.tabText(0) == "Train likeness LoRA"
        assert window.tabs.tabText(1) == "Training wizard"
        assert window.tabs.tabText(2) == "Repair photograph"
        assert window.tabs.tabText(3) == "Repair wizard"
        assert window.training_wizard.preset.count() == 3
        assert window.wizard.preset.count() == 3
    finally:
        window.close()
        app.processEvents()


def test_gui_model_setup_delegates_to_selected_plugins(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from likenessforge.gui import app as gui

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    window = LikenessForgeWindow()
    calls = []
    try:
        window.models.selected_model_plugins = lambda: [("modifier", "synthetic", "example/model")]
        monkeypatch.setattr(gui, "create", lambda kind, name, store, **options: SimpleNamespace(
            prepare_model=lambda: calls.append((kind, name, options)),
        ))
        worker = SimpleNamespace(model_event=SimpleNamespace(emit=lambda event: None), report=lambda text: None)
        window._start_worker = lambda task, done, failed, log: task(worker)
        window.download_selected_models()
        assert len(calls) == 1
        assert calls[0][:2] == ("modifier", "synthetic")
        assert calls[0][2]["low_vram"] == "auto"
        assert callable(calls[0][2]["progress_callback"])
    finally:
        window.close()
        app.processEvents()


def test_all_four_workflows_support_drop_targets_and_routing(tmp_path):
    app = QApplication.instance() or QApplication([])
    source = tmp_path / "source.png"
    reference = tmp_path / "reference.jpg"
    validation = tmp_path / "validation.webp"
    lora = tmp_path / "identity.safetensors"
    Image.new("RGB", (64, 64), (20, 30, 40)).save(source)
    Image.new("RGB", (64, 64), (40, 50, 60)).save(reference)
    Image.new("RGB", (64, 64), (60, 70, 80)).save(validation)
    lora.write_bytes(b"test")

    window = LikenessForgeWindow()
    try:
        assert window.acceptDrops()
        assert isinstance(window.training.images, DropFileListWidget)
        assert window.training.images.acceptDrops()
        assert isinstance(window.training_wizard.images, DropFileListWidget)
        assert isinstance(window.training_wizard.validation, DropFileLineEdit)
        assert window.training_wizard.validation.acceptDrops()
        assert isinstance(window.repair.source, DropFileLineEdit)
        assert isinstance(window.repair.lora, DropFileLineEdit)
        assert isinstance(window.repair.references, DropFileListWidget)
        assert isinstance(window.wizard.source, DropFileLineEdit)
        assert isinstance(window.wizard.lora, DropFileLineEdit)
        assert isinstance(window.wizard.references, DropFileListWidget)

        assert window.training.handle_dropped_files([source, reference])
        assert window.training.images.count() == 2

        assert window.training_wizard.handle_dropped_files([validation])
        assert Path(window.training_wizard.validation.text()) == validation.resolve()
        window.training_wizard.add_image_paths([source, reference])
        assert window.training_wizard.images.count() == 2

        assert window.repair.handle_dropped_files([source, reference, lora])
        assert Path(window.repair.source.text()) == source.resolve()
        assert Path(window.repair.lora.text()) == lora.resolve()
        assert window.repair.references.count() == 1
        assert "Review" in window.repair.status.text()

        assert window.wizard.handle_dropped_files([source, reference, lora])
        assert Path(window.wizard.source.text()) == source.resolve()
        assert Path(window.wizard.lora.text()) == lora.resolve()
        assert window.wizard.references.count() == 1
        assert "Review" in window.wizard.status.text()
    finally:
        window.close()
        app.processEvents()


def test_modifier_selection_updates_supported_controls_and_restores_sd_prompt(monkeypatch, tmp_path):
    from likenessforge.gui.app import _set_combo_plugin

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    try:
        window.repair.negative.setText("preserve this SD negative prompt")
        window.models.low_vram.setCurrentText("sequential")
        _set_combo_plugin(window.models.modifier, "flux2-klein-4b-lowvram")
        assert window.models.low_vram.currentText() == "auto"
        sequential = window.models.low_vram.findText("sequential")
        assert not window.models.low_vram.model().item(sequential).isEnabled()
        assert window.repair.steps.value() == 4
        assert window.repair.guidance.value() == 1
        assert not window.repair.guidance.isEnabled()
        assert not window.repair.strength.isEnabled()
        assert not window.repair.negative.isEnabled()
        assert window.repair.negative.text() == ""
        for tab in (window.repair, window.wizard):
            assert tab.references.isEnabled()
            assert tab.references.acceptDrops()
            assert tab.references_add.isEnabled()
            assert "ordered" in tab.references_label.text()
            assert "Native ordered Klein" in tab.conditioning.summary.text()
        assert window.models.low_vram.findText("bnb4") == -1
        assert window.models.low_vram.findText("sequential") >= 0

        _set_combo_plugin(window.models.modifier, "sd15-inpaint-lowvram")
        assert window.repair.steps.value() == 24
        assert window.repair.guidance.value() == 6
        assert window.repair.guidance.isEnabled()
        assert window.repair.strength.isEnabled()
        assert window.repair.negative.isEnabled()
        assert window.repair.negative.text() == "preserve this SD negative prompt"
        assert window.models.low_vram.model().item(sequential).isEnabled()
    finally:
        window.close()
        app.processEvents()


def test_gui_missing_reference_is_rejected_before_worker_and_can_be_removed(monkeypatch, tmp_path):
    from likenessforge.gui import app as gui

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64)).save(source)
    messages = []
    try:
        window.repair.set_source_path(source)
        window.repair.references.addItem("stale-reference.png")
        monkeypatch.setattr(gui.QMessageBox, "warning", lambda parent, title, text, *args: messages.append(text))
        window._start_worker = lambda *args: pytest.fail("worker must not start")
        window.start_repair()
        assert len(messages) == 1
        assert "reference does not exist" in messages[0]
        window.repair.references.setCurrentRow(0)
        window.repair.references_remove.click()
        assert window.repair.references.count() == 0
    finally:
        window.close()
        app.processEvents()


def test_gui_klein_request_omits_unsupported_inputs_and_reports_progress(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from likenessforge.gui import app as gui

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64)).save(source)
    seen = {}
    try:
        gui._set_combo_plugin(window.models.modifier, "flux2-klein-4b")
        window.repair.set_source_path(source)

        def create(kind, name, store, **options):
            if kind == "modifier":
                seen["options"] = options
            return object()

        def repair(**kwargs):
            seen["request"] = kwargs
            return kwargs["image"].copy()

        monkeypatch.setattr(gui, "create", create)
        monkeypatch.setattr(gui, "RepairWorkflow", lambda *args: SimpleNamespace(repair=repair))
        worker = SimpleNamespace(model_event=SimpleNamespace(emit=lambda _: None), report=lambda _: None)
        window._start_worker = lambda task, *args: task(worker)
        window.start_repair()
        assert seen["request"]["negative_prompt"] is None
        assert seen["request"]["modifier_options"] == {"steps": 4, "guidance": 1.0}
        assert seen["request"]["reference_images"] == []
        assert callable(seen["options"]["progress_callback"])
    finally:
        window.close()
        app.processEvents()


def test_rastermoves_progress_uses_percentages(monkeypatch, tmp_path):
    from likenessforge.model_store import ModelProgress

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    try:
        window.models.handle_model_event(ModelProgress(
            "rastermoves_progress", "sd15", "Denoising", current=35, total=100, unit="%",
        ))
        assert window.models.progress.value() == 35
        assert "35 / 100 %" in window.models.progress_label.text()
        window.models.handle_model_event(ModelProgress("rastermoves_progress", "sd15", "Loading"))
        assert window.models.progress.maximum() == 0
        assert "Loading" in window.models.progress_label.text()
    finally:
        window.close()
        app.processEvents()


def test_external_modifier_keeps_reference_and_legacy_weight_controls(monkeypatch, tmp_path):
    from likenessforge.gui import app as gui
    from likenessforge.plugins.base import PluginInfo

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    reference = tmp_path / "reference.png"
    Image.new("RGB", (64, 64)).save(reference)
    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"synthetic")

    class ExternalModifier:
        info = PluginInfo("external", "External plugin contract", lora_family="sd15")

    original_classes = gui.plugin_classes
    monkeypatch.setattr(gui, "plugin_classes", lambda kind: (
        {**original_classes(kind), "external": ExternalModifier} if kind == "modifier" else original_classes(kind)
    ))
    try:
        window.models.modifier.addItem("external", "external")
        gui._set_combo_plugin(window.models.modifier, "external")
        for tab in (window.repair, window.wizard):
            assert tab.references.isEnabled()
            assert tab.references.acceptDrops()
            assert tab.references_add.isEnabled()
            tab.add_reference_paths([reference])
            assert tab.references.count() == 1
            tab.set_lora_path(weights)
            assert Path(tab.lora.text()) == weights
    finally:
        window.close()
        app.processEvents()


def test_reference_lists_preserve_selection_order_and_support_reordering(monkeypatch, tmp_path):
    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    first, second = tmp_path / "z-first.png", tmp_path / "a-second.png"
    for path in (first, second):
        Image.new("RGB", (32, 40)).save(path)
    try:
        for tab in (window.repair, window.wizard, window.training_wizard):
            tab.add_reference_paths([first, second, first])
            assert tab.reference_paths() == [first, second]
            tab.references.setCurrentRow(1)
            tab.references_up.click()
            assert tab.reference_paths() == [second, first]
            tab.references_down.click()
            assert tab.reference_paths() == [first, second]
            assert tab.conditioning.options(2) == {"reference_scale": 0.6}
        assert window.training_wizard.image_paths() == []
    finally:
        window.close()
        app.processEvents()


def test_control_editor_uses_family_catalogue_and_keeps_changes_transactional(monkeypatch, tmp_path):
    from likenessforge.gui.conditioning import ConditioningDialog, ConditioningPanel

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    panel = ConditioningPanel()
    panel.set_model("sd15")
    dialog = ConditioningDialog(panel)
    try:
        assert all(dialog.control_model.itemData(i).startswith("sd15-")
                   for i in range(dialog.control_model.count()))
        dialog.control_model.setCurrentIndex(dialog.control_model.findData("sd15-canny"))
        dialog.preprocessor.setCurrentText("canny")
        dialog.control_scale.setValue(0.45)
        dialog.control_end.setValue(0.8)
        dialog.save_control(False)
        dialog.control_model.setCurrentIndex(dialog.control_model.findData("sd15-depth"))
        dialog.preprocessor.setCurrentText("none")
        dialog.save_control(False)
        assert [guide["model"] for guide in dialog.controls] == ["sd15-canny", "sd15-depth"]
        dialog.move_selected(-1)
        assert [guide["model"] for guide in dialog.controls] == ["sd15-depth", "sd15-canny"]
        dialog.remove_selected()
        assert len(dialog.controls) == 1
        assert dialog.controls[0]["preprocessor"] == "canny"
        assert dialog.controls[0]["image"] == "source"
        assert dialog.controls[0]["end"] == 0.8
        dialog.reject()
        assert panel.controls == []
    finally:
        dialog.close()
        panel.close()
        app.processEvents()


def test_model_change_preserves_guides_and_rejects_incompatible_selection_before_worker(monkeypatch, tmp_path):
    from likenessforge.gui import app as gui

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    source = tmp_path / "scene.png"
    Image.new("RGB", (64, 64)).save(source)
    messages = []
    try:
        window.repair.set_source_path(source)
        window.repair.conditioning.controls = [{"model": "sd15-canny", "image": "source"}]
        gui._set_combo_plugin(window.models.modifier, "flux2-klein-4b")
        assert window.repair.conditioning.controls == [{"model": "sd15-canny", "image": "source"}]
        assert "need review" in window.repair.conditioning.summary.text()
        monkeypatch.setattr(gui.QMessageBox, "warning", lambda parent, title, text, *args: messages.append(text))
        window._start_worker = lambda *args: pytest.fail("incompatible guide must fail before worker")
        window.start_repair()
        assert len(messages) == 1
        assert "ControlNet" in messages[0]
        gui._set_combo_plugin(window.models.modifier, "sd15-inpaint-lowvram")
        assert window.repair.conditioning.controls[0]["model"] == "sd15-canny"
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("tab_name", ["repair", "wizard", "training_wizard"])
def test_gui_forwards_conditioning_to_shared_workflows(monkeypatch, tmp_path, tab_name):
    from types import SimpleNamespace

    from likenessforge.gui import app as gui

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    source, reference = tmp_path / "scene.png", tmp_path / "reference.png"
    Image.new("RGB", (80, 64), "blue").save(source)
    Image.new("RGB", (28, 40), "red").save(reference)
    seen = {}

    class Workflow:
        def __init__(self, *args):
            pass

        def repair(self, **kwargs):
            seen.update(kwargs)
            return kwargs["image"].copy()

        def wizard(self, **kwargs):
            seen.update(kwargs)

    try:
        tab = getattr(window, tab_name)
        if tab_name == "training_wizard":
            tab.add_image_paths([source])
            tab.set_validation_path(source)
        else:
            tab.set_source_path(source)
        tab.add_reference_paths([reference])
        tab.conditioning.controls = [{"model": "sd15-canny", "image": "source", "preprocessor": "canny"}]
        tab.conditioning.reference_adapter = "sd15-plus"
        tab.conditioning.reference_scale = 0.7
        monkeypatch.setattr(gui, "RepairWorkflow", Workflow)
        monkeypatch.setattr(gui, "TrainingWorkflow", Workflow)
        worker = SimpleNamespace(model_event=SimpleNamespace(emit=lambda _: None), report=lambda _: None)
        window._start_worker = lambda task, *args: task(worker)
        getattr(window, {"repair": "start_repair", "wizard": "start_wizard",
                         "training_wizard": "start_training_wizard"}[tab_name])()
        assert seen["modifier_options"]["reference_adapter"] == "sd15-plus"
        assert seen["modifier_options"]["reference_scale"] == 0.7
        assert seen["modifier_options"]["controlnets"] == tab.conditioning.controls
        assert [image.size for image in seen["reference_images"]] == [(28, 40)]
        if tab_name == "training_wizard":
            assert seen["source_dir"] == [source]
            assert seen["validation_image"].size == (80, 64)
    finally:
        window.close()
        app.processEvents()


def test_gui_rejects_output_alias_of_reference_before_worker(monkeypatch, tmp_path):
    from likenessforge.gui import app as gui

    monkeypatch.setenv("LIKENESSFORGE_PROJECT_ROOT", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    source, reference, output = tmp_path / "scene.png", tmp_path / "reference.png", tmp_path / "output.png"
    Image.new("RGB", (64, 64)).save(source)
    Image.new("RGB", (32, 50), "red").save(reference)
    output.hardlink_to(reference)
    messages = []
    try:
        window.repair.set_source_path(source)
        window.repair.add_reference_paths([reference])
        window.repair.output.setText(str(output))
        monkeypatch.setattr(gui.QMessageBox, "warning", lambda parent, title, text, *args: messages.append(text))
        window._start_worker = lambda *args: pytest.fail("aliased output must fail before worker")
        window.start_repair()
        assert len(messages) == 1
        assert "overwrite" in messages[0]
        assert reference.read_bytes() == output.read_bytes()
    finally:
        window.close()
        app.processEvents()


def test_worker_status_uses_elapsed_time_and_clears_after_finish(monkeypatch):
    from likenessforge.gui import app as gui
    app = QApplication.instance() or QApplication([])
    window = LikenessForgeWindow()
    marker = object()
    try:
        monkeypatch.setattr(gui.time, "monotonic", lambda: 120.0)
        window._workers.add(marker)
        window._worker_started[marker] = 100.0
        window._worker_timer.start()
        window._refresh_worker_status()
        assert "1 active task(s)" in window.statusBar().currentMessage()
        assert "20s" in window.statusBar().currentMessage()
        window._worker_finished(marker)
        assert not window._worker_timer.isActive()
        assert window.statusBar().currentMessage() == ""
    finally:
        window.close()
        app.processEvents()
