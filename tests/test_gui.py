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
        assert window.repair.references.count() == 0
        assert "Train likeness LoRA" in window.repair.status.text()

        assert window.wizard.handle_dropped_files([source, reference, lora])
        assert Path(window.wizard.source.text()) == source.resolve()
        assert Path(window.wizard.lora.text()) == lora.resolve()
        assert window.wizard.references.count() == 0
        assert "Train likeness LoRA" in window.wizard.status.text()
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
            assert not tab.references.isEnabled()
            assert not tab.references.acceptDrops()
            assert not tab.references_add.isEnabled()
            assert "Train likeness LoRA" in tab.references_label.text()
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


def test_gui_stale_extra_references_are_rejected_before_worker_and_can_be_cleared(monkeypatch, tmp_path):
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
        assert "train a likeness LoRA" in messages[0]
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
