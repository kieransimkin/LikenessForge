"""Qt selection of RasterMoves conditioning; pixels stay in the shared workflow."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All files (*)"


class ConditioningPanel(QWidget):
    """Compact entry point, with a transactional editor for the larger settings."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.model = None
        self.controls = []
        self.reference_adapter = None
        self.reference_scale = 0.6
        self.edit = QPushButton("ControlNet and reference settings…")
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)
        layout.addWidget(self.summary, 1)
        self.edit.clicked.connect(self.open_editor)
        self.refresh()

    def set_model(self, model):
        # Keep incompatible selections visible so changing model cannot silently
        # discard a selected guide, adapter or strength.
        self.model = model
        self.refresh()

    def refresh(self):
        stable = self.model in {"sd15", "sdxl"}
        native = bool(self.model and self.model.startswith("flux2-klein-"))
        method = (self.reference_adapter or "Automatic Plus Face") if stable else "Native ordered Klein references"
        if not stable and not native:
            method = "Conditioning support is provided by the selected external plugin"
        count = len(self.controls)
        stale = bool(count and not stable) or bool(self.reference_adapter and not stable) or (
            self.reference_scale != 0.6 and not stable
        )
        if stable:
            from rastermoves.conditioning import CONTROLNETS, REFERENCE_ADAPTERS

            stale = any(CONTROLNETS.get(guide["model"]) is None
                        or CONTROLNETS[guide["model"]].family != self.model for guide in self.controls)
            if self.reference_adapter is not None:
                adapter = REFERENCE_ADAPTERS.get(self.reference_adapter)
                stale = stale or adapter is None or adapter.family != self.model
        suffix = " Selected settings need review for this model." if stale else ""
        self.summary.setText(f"{count} structural guide(s). {method}.{suffix}")

    def options(self, reference_count=0):
        result = {}
        if self.controls:
            result["controlnets"] = deepcopy(self.controls)
        if self.reference_adapter is not None:
            result["reference_adapter"] = self.reference_adapter
        if ((reference_count and self.model in {"sd15", "sdxl"})
                or self.reference_scale != 0.6 or self.reference_adapter is not None):
            result["reference_scale"] = self.reference_scale
        return result

    def open_editor(self):
        from likenessforge.raster_backend import require_runtime
        try:
            require_runtime()
            dialog = ConditioningDialog(self)
        except (ImportError, RuntimeError) as exc:
            QMessageBox.warning(self, "Conditioning runtime", str(exc))
            return
        if dialog.exec() == QDialog.Accepted:
            self.controls = deepcopy(dialog.controls)
            self.reference_adapter = dialog.adapter.currentData(Qt.UserRole)
            self.reference_scale = dialog.reference_strength.value()
            self.refresh()


class ConditioningDialog(QDialog):
    """Edit ordered structural selections without downloading or loading models."""

    def __init__(self, panel):
        super().__init__(panel)
        from rastermoves.conditioning import CONTROLNETS, REFERENCE_ADAPTERS

        self.setWindowTitle("ControlNet and identity references")
        self.resize(870, 680)
        self.model = panel.model
        self.controls = deepcopy(panel.controls)
        self.stable = self.model in {"sd15", "sdxl"}
        layout = QVBoxLayout(self)
        explanation = QLabel(
            "Guides must match the full photograph. LikenessForge follows the selected face crop for each guide. "
            "Choose 'source' to guide from the input photograph. Prepared depth, pose and other maps use 'none'; "
            "Canny extracts edges from a photograph. Reference portraits keep their independent framing and order."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setHeaderLabels(["Model", "Image", "Strength", "Start–end", "Preprocess"])
        self.table.setMinimumHeight(130)
        self.table.itemSelectionChanged.connect(self.load_selected)
        layout.addWidget(self.table, 1)
        row = QHBoxLayout()
        for label, callback in (("Remove selected", self.remove_selected),
                                ("Move up", lambda: self.move_selected(-1)),
                                ("Move down", lambda: self.move_selected(1))):
            button = QPushButton(label)
            button.clicked.connect(callback)
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        editor = QGroupBox("Add or update a structural guide")
        form = QFormLayout(editor)
        self.control_model = QComboBox()
        for key, spec in CONTROLNETS.items():
            if spec.family == self.model:
                self.control_model.addItem(f"{key} — {spec.name}", key)
        self.control_image = QLineEdit("source")
        self.control_image.setPlaceholderText("Full-scene guide path or source")
        image_row = QHBoxLayout()
        image_row.addWidget(self.control_image, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_image)
        use_source = QPushButton("Use source")
        use_source.clicked.connect(lambda: self.control_image.setText("source"))
        image_row.addWidget(browse)
        image_row.addWidget(use_source)
        self.control_scale = self.number(0, 2, 1)
        self.control_start = self.number(0, 1, 0)
        self.control_end = self.number(0, 1, 1)
        self.preprocessor = QComboBox()
        self.preprocessor.addItems(["none", "canny"])
        self.canny_low = QSpinBox()
        self.canny_low.setRange(0, 254)
        self.canny_low.setValue(100)
        self.canny_high = QSpinBox()
        self.canny_high.setRange(1, 255)
        self.canny_high.setValue(200)
        settings_row = QHBoxLayout()
        for label, widget in (("Strength", self.control_scale), ("Start", self.control_start),
                              ("End", self.control_end), ("Preprocess", self.preprocessor),
                              ("Canny low", self.canny_low), ("High", self.canny_high)):
            settings_row.addWidget(QLabel(label))
            settings_row.addWidget(widget)
        form.addRow("Model", self.control_model)
        form.addRow("Guide image", image_row)
        form.addRow(settings_row)
        actions = QHBoxLayout()
        self.add = QPushButton("Add guide")
        self.update = QPushButton("Update selected")
        self.add.clicked.connect(lambda: self.save_control(False))
        self.update.clicked.connect(lambda: self.save_control(True))
        actions.addWidget(self.add)
        actions.addWidget(self.update)
        actions.addStretch(1)
        form.addRow(actions)
        editor.setEnabled(self.stable)
        layout.addWidget(editor)
        if not self.stable:
            note = QLabel("ControlNet requires SD 1.5 or SDXL. Existing guides remain above until you remove them.")
            note.setWordWrap(True)
            layout.addWidget(note)

        references = QGroupBox("Reference images selected on the workflow tab")
        reference_form = QFormLayout(references)
        self.adapter = QComboBox()
        self.adapter.addItem("Automatic matching Plus Face" if self.stable else "Native references / no IP-Adapter", None)
        for key, spec in REFERENCE_ADAPTERS.items():
            if spec.family == self.model:
                self.adapter.addItem(spec.name, key)
        selected = self.adapter.findData(panel.reference_adapter)
        if panel.reference_adapter is not None and selected < 0:
            self.adapter.addItem(f"Incompatible selection: {panel.reference_adapter}", panel.reference_adapter)
            selected = self.adapter.count() - 1
        self.adapter.setCurrentIndex(max(0, selected))
        self.reference_strength = self.number(0, 2, panel.reference_scale)
        self.reference_strength.setEnabled(self.stable)
        reset = QPushButton("Reset reference settings for this model")
        reset.clicked.connect(self.reset_reference)
        reference_form.addRow("Reference method", self.adapter)
        reference_form.addRow("SD reference strength", self.reference_strength)
        reference_form.addRow(reset)
        label = QLabel(
            "SD Plus Face is image guidance, not FaceID. Klein receives the source followed by up to eight "
            "additional images, with no separate reference-strength control. Additional components are "
            "acquired on first generation. More conditioning increases memory use."
        )
        label.setWordWrap(True)
        reference_form.addRow(label)
        layout.addWidget(references)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh_controls()

    @staticmethod
    def number(low, high, value):
        widget = QDoubleSpinBox()
        widget.setRange(low, high)
        widget.setDecimals(3)
        widget.setSingleStep(0.05)
        widget.setValue(value)
        return widget

    def reset_reference(self):
        self.adapter.setCurrentIndex(0)
        self.reference_strength.setValue(0.6)

    def refresh_controls(self, selected=-1):
        self.table.clear()
        for guide in self.controls:
            self.table.addTopLevelItem(QTreeWidgetItem([
                guide["model"], str(guide["image"]), f"{guide.get('scale', 1):g}",
                f"{guide.get('start', 0):g}–{guide.get('end', 1):g}", guide.get("preprocessor", "none"),
            ]))
        if 0 <= selected < len(self.controls):
            self.table.setCurrentItem(self.table.topLevelItem(selected))
        self.table.resizeColumnToContents(0)

    def selected_index(self):
        return self.table.indexOfTopLevelItem(self.table.currentItem())

    def load_selected(self):
        index = self.selected_index()
        if index < 0:
            return
        guide = self.controls[index]
        model_index = self.control_model.findData(guide["model"])
        self.control_model.setCurrentIndex(model_index)
        self.control_image.setText(str(guide["image"]))
        self.control_scale.setValue(guide.get("scale", 1))
        self.control_start.setValue(guide.get("start", 0))
        self.control_end.setValue(guide.get("end", 1))
        self.preprocessor.setCurrentText(guide.get("preprocessor", "none"))
        self.canny_low.setValue(guide.get("canny_low", 100))
        self.canny_high.setValue(guide.get("canny_high", 200))

    def browse_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select full-scene structural guide", "", IMAGE_FILTER)
        if path:
            self.control_image.setText(path)

    def save_control(self, update):
        from rastermoves.conditioning import ControlNetSelection
        from rastermoves.errors import UpscaleError

        index = self.selected_index()
        if update and index < 0:
            QMessageBox.warning(self, "Select guide", "Select the guide to update first.")
            return
        guide = {"model": self.control_model.currentData(), "image": self.control_image.text().strip(),
                 "scale": self.control_scale.value(), "start": self.control_start.value(),
                 "end": self.control_end.value(), "preprocessor": self.preprocessor.currentText(),
                 "canny_low": self.canny_low.value(), "canny_high": self.canny_high.value()}
        try:
            ControlNetSelection(**{key: value for key, value in guide.items() if key != "image"}).validate(self.model)
            if guide["image"] != "source" and not Path(guide["image"]).expanduser().is_file():
                raise ValueError("Choose an existing guide image, or use source.")
        except (ValueError, UpscaleError) as exc:
            QMessageBox.warning(self, "Invalid guide", str(exc))
            return
        if update:
            self.controls[index] = guide
        else:
            self.controls.append(guide)
            index = len(self.controls) - 1
        self.refresh_controls(index)

    def remove_selected(self):
        index = self.selected_index()
        if index >= 0:
            self.controls.pop(index)
            self.refresh_controls(min(index, len(self.controls) - 1))

    def move_selected(self, delta):
        index = self.selected_index()
        target = index + delta
        if index >= 0 and 0 <= target < len(self.controls):
            self.controls[index], self.controls[target] = self.controls[target], self.controls[index]
            self.refresh_controls(target)
