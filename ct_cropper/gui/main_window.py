"""Main application window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ct_cropper.crop import save_cropped_tom
from ct_cropper.geometry import Profile, compute_bounds, output_dimensions, sort_profiles
from ct_cropper.gui.layer_canvas import LayerCanvas
from ct_cropper.volume import DEFAULT_HEADER_LENGTH, TomVolume


def _comma(n: int) -> str:
    return f"{n:,}"


class SaveTomDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        default_name: str,
        dimensions: tuple[int, int, int],
        file_size: int,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save As (.tom)")
        layout = QFormLayout(self)

        self.filename_edit = QLineEdit(default_name)
        layout.addRow("Name:", self.filename_edit)

        dims_txt = "x".join(str(d) for d in dimensions)
        layout.addRow("File dimensions (XYZ):", QLabel(f"{dims_txt} px"))
        layout.addRow("File size:", QLabel(f"{_comma(file_size)} bytes"))

        self.fill_edit = QLineEdit("0")
        layout.addRow("Fill empty regions with:", self.fill_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

        self.fill_value = 0

    def accept(self) -> None:
        try:
            self.fill_value = int(float(self.fill_edit.text()))
        except ValueError:
            QMessageBox.warning(self, "Invalid value", "Fill value must be a number.")
            return
        super().accept()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CTCropper")
        self.resize(1200, 800)

        self._volume: TomVolume | None = None
        self._header_length = DEFAULT_HEADER_LENGTH

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        self.canvas = LayerCanvas()
        splitter.addWidget(self.canvas)

        controls = self._build_controls()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(320)
        scroll.setMaximumWidth(400)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)

        self._wire_signals()
        self._set_file_loaded(False)

    def _build_controls(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        about_btn = QPushButton("About")
        about_btn.clicked.connect(self._show_about)
        layout.addWidget(about_btn)

        open_btn = QPushButton("Select File")
        open_btn.clicked.connect(self._open_file)
        layout.addWidget(open_btn)

        self.file_group = QGroupBox("File")
        file_form = QFormLayout(self.file_group)
        self.name_label = QLabel("—")
        self.size_label = QLabel("—")
        file_form.addRow("Name:", self.name_label)
        file_form.addRow("Length:", self.size_label)
        layout.addWidget(self.file_group)

        vol_group = QGroupBox("Volume")
        vol_form = QFormLayout(vol_group)
        self.size_x = QSpinBox()
        self.size_y = QSpinBox()
        self.size_z = QSpinBox()
        for spin in (self.size_x, self.size_y, self.size_z):
            spin.setRange(1, 1_000_000)
            spin.valueChanged.connect(self._on_dimensions_changed)
        vol_form.addRow("Size X:", self.size_x)
        vol_form.addRow("Size Y:", self.size_y)
        vol_form.addRow("Size Z:", self.size_z)
        self.header_spin = QSpinBox()
        self.header_spin.setRange(0, 1_000_000)
        self.header_spin.setValue(DEFAULT_HEADER_LENGTH)
        self.header_spin.valueChanged.connect(self._on_header_changed)
        vol_form.addRow("Header length (bytes):", self.header_spin)
        layout.addWidget(vol_group)

        layer_group = QGroupBox("Layer")
        layer_form = QFormLayout(layer_group)
        self.layer_spin = QSpinBox()
        self.layer_spin.valueChanged.connect(self._on_layer_changed)
        layer_form.addRow("Current layer:", self.layer_spin)
        self.layer_slider = QSlider(Qt.Orientation.Vertical)
        self.layer_slider.valueChanged.connect(self.layer_spin.setValue)
        self.layer_spin.valueChanged.connect(self.layer_slider.setValue)
        layer_row = QHBoxLayout()
        up_btn = QPushButton("▲")
        down_btn = QPushButton("▼")
        up_btn.setFixedWidth(36)
        down_btn.setFixedWidth(36)
        up_btn.clicked.connect(lambda: self.layer_spin.setValue(self.layer_spin.value() + 1))
        down_btn.clicked.connect(lambda: self.layer_spin.setValue(self.layer_spin.value() - 1))
        layer_row.addWidget(up_btn)
        layer_row.addWidget(self.layer_slider, stretch=1)
        layer_row.addWidget(down_btn)
        layer_form.addRow(layer_row)
        layout.addWidget(layer_group)

        self.boundary_group = QGroupBox("Boundary")
        boundary_layout = QVBoxLayout(self.boundary_group)
        start_row = QHBoxLayout()
        self.vertex_spin = QSpinBox()
        self.vertex_spin.setRange(3, 256)
        self.vertex_spin.setValue(6)
        start_btn = QPushButton("Add Boundary")
        start_btn.clicked.connect(self._start_boundary)
        start_row.addWidget(start_btn)
        start_row.addWidget(QLabel("Vertices:"))
        start_row.addWidget(self.vertex_spin)
        boundary_layout.addLayout(start_row)
        layout.addWidget(self.boundary_group)

        self.profile_list = QListWidget()
        self.profile_list.itemClicked.connect(self._on_profile_clicked)
        layout.addWidget(QLabel("Profiles:"))
        layout.addWidget(self.profile_list)

        bounds_group = QGroupBox("Z bounds")
        bounds_form = QFormLayout(bounds_group)
        self.upper_spin = QSpinBox()
        self.lower_spin = QSpinBox()
        for spin in (self.upper_spin, self.lower_spin):
            spin.valueChanged.connect(self._on_z_bounds_changed)
        bounds_form.addRow("Upper bound:", self.upper_spin)
        bounds_form.addRow("Lower bound:", self.lower_spin)
        layout.addWidget(bounds_group)

        png_btn = QPushButton("Save Current Layer as PNG")
        png_btn.clicked.connect(self._save_png)
        layout.addWidget(png_btn)

        self.save_btn = QPushButton("Save Cropped .tom As…")
        self.save_btn.clicked.connect(self._save_tom)
        layout.addWidget(self.save_btn)

        layout.addStretch()
        return panel

    def _wire_signals(self) -> None:
        self.canvas.profile_changed.connect(self._refresh_profile_list)

    def _set_file_loaded(self, loaded: bool) -> None:
        self.file_group.setEnabled(loaded)
        self.save_btn.setEnabled(loaded and bool(self.canvas.profiles()))
        for w in (
            self.size_x,
            self.size_y,
            self.size_z,
            self.layer_spin,
            self.layer_slider,
            self.upper_spin,
            self.lower_spin,
        ):
            w.setEnabled(loaded)

    def _show_about(self) -> None:
        QMessageBox.information(
            self,
            "About CTCropper",
            (
                "CTCropper\n\n"
                "Tool for cropping and masking arbitrary profiles from CT volumetric "
                "data in .tom file format.\n\n"
                "Originally by Amanda Ghassaei; Python port."
            ),
        )

    def _open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open .tom file",
            "",
            "TOM volumes (*.tom);;All files (*)",
        )
        if not path:
            return
        try:
            volume = TomVolume.from_path(Path(path), header_length=self._header_length)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Open failed", str(exc))
            return

        self._volume = volume
        self.name_label.setText(volume.path.name if volume.path else path)
        self.size_label.setText(f"{_comma(volume.file_size)} bytes")

        sx, sy, sz = volume.size
        self.size_x.setValue(sx)
        self.size_y.setValue(sy)
        self.size_z.setValue(sz)
        self.canvas.set_volume_size(volume.size)
        self.canvas.clear_profiles()

        self.layer_slider.setMaximum(sz - 1)
        self.layer_spin.setMaximum(sz - 1)
        self.upper_spin.setMaximum(sz - 1)
        self.lower_spin.setMaximum(sz - 1)
        self.upper_spin.setValue(sz - 1)
        self.lower_spin.setValue(0)
        self.canvas.set_z_bounds(0, sz - 1)

        self.layer_spin.setValue(0)
        self._set_file_loaded(True)
        self._load_current_layer()

    def _on_header_changed(self, value: int) -> None:
        self._header_length = value
        if self._volume and self._volume.path:
            try:
                self._volume = TomVolume.from_path(self._volume.path, header_length=value)
                self._load_current_layer()
            except ValueError as exc:
                QMessageBox.warning(self, "Header", str(exc))

    def _on_layer_changed(self, layer: int) -> None:
        self.canvas.set_layer_index(layer)
        self._load_current_layer()

    def _on_z_bounds_changed(self) -> None:
        lower = self.lower_spin.value()
        upper = self.upper_spin.value()
        if upper < lower:
            return
        self.canvas.set_z_bounds(lower, upper)
        self.canvas.refresh_boundary()

    def _on_dimensions_changed(self) -> None:
        if self._volume is None or self._volume.path is None:
            return
        x, y, z = self.size_x.value(), self.size_y.value(), self.size_z.value()
        raw = self._volume.path.read_bytes()
        needed = self._header_length + x * y * z
        if len(raw) < needed:
            QMessageBox.warning(
                self,
                "Dimensions",
                f"File has only {len(raw)} bytes; need at least {needed} for {x}x{y}x{z}.",
            )
            return
        voxels = np.frombuffer(raw, dtype=np.int8, count=x * y * z, offset=self._header_length)
        self._volume.data = voxels.reshape(z, y, x).copy()
        header = bytearray(self._volume.header)
        while len(header) < 6:
            header.append(0)
        header[0], header[1] = x & 255, (x >> 8) & 255
        header[2], header[3] = y & 255, (y >> 8) & 255
        header[4], header[5] = z & 255, (z >> 8) & 255
        self._volume.header = bytes(header)
        self._volume.write_header_dimensions((x, y, z))
        self.canvas.set_volume_size((x, y, z))
        self.layer_slider.setMaximum(z - 1)
        self.layer_spin.setMaximum(z - 1)
        self.upper_spin.setMaximum(z - 1)
        self.lower_spin.setMaximum(z - 1)
        if self.layer_spin.value() > z - 1:
            self.layer_spin.setValue(z - 1)
        self._load_current_layer()

    def _load_current_layer(self) -> None:
        if self._volume is None:
            return
        z = self.layer_spin.value()
        sx, sy, sz = self._volume.size
        if z < 0 or z >= sz:
            return
        self.canvas.set_layer_image(self._volume.layer(z))

    def _start_boundary(self) -> None:
        self.canvas.start_boundary(self.vertex_spin.value())
        self.boundary_group.setEnabled(False)
        self._refresh_profile_list()

    def _refresh_profile_list(self) -> None:
        self.profile_list.clear()
        for profile in sort_profiles(self.canvas.profiles()):
            item = QListWidgetItem(f"Layer {profile.layer_number}")
            item.setData(Qt.ItemDataRole.UserRole, profile.layer_number)
            self.profile_list.addItem(item)
        has_profiles = bool(self.canvas.profiles())
        self.save_btn.setEnabled(self._volume is not None and has_profiles)
        if not has_profiles:
            self.boundary_group.setEnabled(True)

    def _on_profile_clicked(self, item: QListWidgetItem) -> None:
        layer = int(item.data(Qt.ItemDataRole.UserRole))
        self.layer_spin.setValue(layer)

    def _save_png(self) -> None:
        if self._volume is None:
            return
        default = f"{self._volume.path.stem}_layer_{self.layer_spin.value()}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save PNG", default, "PNG (*.png)")
        if not path:
            return
        layer = self._volume.layer(self.layer_spin.value())
        Image.fromarray(layer, mode="L").save(path)

    def _save_tom(self) -> None:
        if self._volume is None:
            return
        bounds = compute_bounds(
            self.canvas.profiles(),
            self._volume.size,
            self.lower_spin.value(),
            self.upper_spin.value(),
        )
        if bounds is None:
            QMessageBox.warning(self, "Save", "Could not compute crop bounds.")
            return

        dimensions = output_dimensions(bounds)
        header_len = self._volume.header_length
        file_size = dimensions[0] * dimensions[1] * dimensions[2] + header_len
        stem = self._volume.path.stem if self._volume.path else "cropped"
        default_name = f"{stem}_{'x'.join(map(str, dimensions))}.tom"

        dialog = SaveTomDialog(self, default_name, dimensions, file_size)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save cropped .tom",
            dialog.filename_edit.text(),
            "TOM volumes (*.tom)",
        )
        if not path:
            return

        try:
            save_cropped_tom(
                self._volume,
                Path(path),
                self.canvas.profiles(),
                self.lower_spin.value(),
                self.upper_spin.value(),
                fill_value=dialog.fill_value,
            )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return

        QMessageBox.information(self, "Saved", f"Cropped volume written to:\n{path}")


def run_app() -> None:
    import sys

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
