"""Interactive layer view with draggable boundary control points."""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
)

from ct_cropper.geometry import Profile, interpolate_vertices

HANDLE_RADIUS = 6.0
BOUNDARY_COLOR = QColor(255, 0, 255)
HIGHLIGHT_COLOR = QColor(255, 170, 255)


class LayerCanvas(QGraphicsView):
    profile_changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(0xF4, 0xF4, 0xF4))

        self._volume_size: tuple[int, int, int] = (1, 1, 1)
        self._layer_index = 0
        self._lower_bound = 0
        self._upper_bound = 0
        self._profiles: list[Profile] = []
        self._handles: list[QGraphicsEllipseItem] = []
        self._boundary_lines: list[QGraphicsLineItem] = []
        self._image_item: QGraphicsPixmapItem | None = None
        self._drag_index: int | None = None
        self._zoom = 0.3

        self.resetTransform()
        self.scale(self._zoom, self._zoom)

    def set_volume_size(self, size: tuple[int, int, int]) -> None:
        self._volume_size = size
        self._upper_bound = size[2] - 1

    def set_layer_index(self, index: int) -> None:
        self._layer_index = index
        self._refresh_boundary()

    def set_z_bounds(self, lower: int, upper: int) -> None:
        self._lower_bound = lower
        self._upper_bound = upper
        self._refresh_boundary()

    def profiles(self) -> list[Profile]:
        return self._profiles

    def set_profiles(self, profiles: list[Profile]) -> None:
        self._profiles = profiles
        self._refresh_boundary()

    def clear_profiles(self) -> None:
        self._profiles = []
        self._clear_boundary_graphics()
        self.profile_changed.emit()

    def start_boundary(self, num_vertices: int) -> None:
        from ct_cropper.geometry import initial_polygon_vertices

        verts = initial_polygon_vertices(num_vertices)
        self._profiles = [Profile(layer_number=self._layer_index, vertices=verts)]
        self._rebuild_handles()
        self.profile_changed.emit()

    def refresh_boundary(self) -> None:
        self._refresh_boundary()

    def set_layer_image(self, layer: np.ndarray) -> None:
        h, w = layer.shape
        data = np.ascontiguousarray(layer, dtype=np.uint8)
        image = QImage(data.data, w, h, w, QImage.Format.Format_Grayscale8)
        pixmap = QPixmap.fromImage(image.copy())
        if self._image_item is None:
            self._image_item = QGraphicsPixmapItem(pixmap)
            self._image_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
            self.scene().addItem(self._image_item)
        else:
            self._image_item.setPixmap(pixmap)
        self._center_view_on_image(w, h)
        self._refresh_boundary()

    def _center_view_on_image(self, w: int, h: int) -> None:
        cx, cy = w / 2, h / 2
        self.centerOn(cx, cy)

    def _scene_center(self) -> tuple[float, float]:
        sx, sy, _ = self._volume_size
        return sx / 2, sy / 2

    def _vertex_to_scene(self, vx: float, vy: float) -> QPointF:
        cx, cy = self._scene_center()
        return QPointF(vx + cx, vy + cy)

    def _scene_to_vertex(self, point: QPointF) -> tuple[float, float]:
        cx, cy = self._scene_center()
        return point.x() - cx, point.y() - cy

    def _clear_boundary_graphics(self) -> None:
        for item in self._handles + self._boundary_lines:
            self.scene().removeItem(item)
        self._handles = []
        self._boundary_lines = []

    def _rebuild_handles(self) -> None:
        self._clear_boundary_graphics()
        if not self._profiles:
            return

        verts = self._current_vertices()
        if not verts:
            return

        pen = QPen(BOUNDARY_COLOR, 2)
        closed = verts + [verts[0]]
        for i in range(len(closed) - 1):
            x0, y0 = closed[i]
            x1, y1 = closed[i + 1]
            p0 = self._vertex_to_scene(x0, y0)
            p1 = self._vertex_to_scene(x1, y1)
            line = QGraphicsLineItem(p0.x(), p0.y(), p1.x(), p1.y())
            line.setPen(pen)
            line.setZValue(10)
            self.scene().addItem(line)
            self._boundary_lines.append(line)

        for i, (vx, vy) in enumerate(verts):
            center = self._vertex_to_scene(vx, vy)
            handle = QGraphicsEllipseItem(
                center.x() - HANDLE_RADIUS,
                center.y() - HANDLE_RADIUS,
                HANDLE_RADIUS * 2,
                HANDLE_RADIUS * 2,
            )
            handle.setBrush(BOUNDARY_COLOR)
            handle.setPen(QPen(Qt.PenStyle.NoPen))
            handle.setZValue(20)
            handle.setData(0, i)
            self.scene().addItem(handle)
            self._handles.append(handle)

        self._update_boundary_visibility()

    def _current_vertices(self) -> list[tuple[float, float]]:
        if not self._profiles:
            return []
        if self._layer_index < self._lower_bound or self._layer_index > self._upper_bound:
            return []
        return interpolate_vertices(self._layer_index, self._profiles)

    def _update_boundary_visibility(self) -> None:
        visible = bool(self._current_vertices())
        for item in self._handles + self._boundary_lines:
            item.setVisible(visible)

    def _refresh_boundary(self) -> None:
        if not self._profiles:
            return
        verts = self._current_vertices()
        if not verts:
            self._update_boundary_visibility()
            return

        if len(self._handles) != len(verts):
            self._rebuild_handles()
            return

        closed = verts + [verts[0]]
        line_idx = 0
        for i in range(len(closed) - 1):
            x0, y0 = closed[i]
            x1, y1 = closed[i + 1]
            p0 = self._vertex_to_scene(x0, y0)
            p1 = self._vertex_to_scene(x1, y1)
            if line_idx < len(self._boundary_lines):
                self._boundary_lines[line_idx].setLine(p0.x(), p0.y(), p1.x(), p1.y())
            line_idx += 1

        for i, (vx, vy) in enumerate(verts):
            center = self._vertex_to_scene(vx, vy)
            self._handles[i].setRect(
                center.x() - HANDLE_RADIUS,
                center.y() - HANDLE_RADIUS,
                HANDLE_RADIUS * 2,
                HANDLE_RADIUS * 2,
            )

        self._update_boundary_visibility()

    def _profile_for_layer(self) -> Profile | None:
        for profile in self._profiles:
            if profile.layer_number == self._layer_index:
                return profile
        return None

    def _commit_vertices(self, vertices: list[tuple[float, float]]) -> None:
        profile = self._profile_for_layer()
        if profile is None:
            self._profiles.append(Profile(layer_number=self._layer_index, vertices=list(vertices)))
        else:
            profile.vertices = list(vertices)
        self.profile_changed.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else 1 / 1.15
        self._zoom = max(0.05, min(5.0, self._zoom * factor))
        self.resetTransform()
        self.scale(self._zoom, self._zoom)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.position().toPoint())
            self._drag_index = self._hit_handle(scene_pos)
            if self._drag_index is not None:
                self._handles[self._drag_index].setBrush(HIGHLIGHT_COLOR)
                event.accept()
                return
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_index is not None:
            scene_pos = self.mapToScene(event.position().toPoint())
            vx, vy = self._scene_to_vertex(scene_pos)
            profile = self._profile_for_layer()
            if profile is None:
                verts = self._current_vertices()
                if not verts:
                    return
                profile = Profile(layer_number=self._layer_index, vertices=list(verts))
                self._profiles.append(profile)
            profile.vertices[self._drag_index] = (vx, vy)
            self._refresh_boundary()
            self._commit_vertices(profile.vertices)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_index is not None:
            self._handles[self._drag_index].setBrush(BOUNDARY_COLOR)
            self._drag_index = None
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
        super().mouseReleaseEvent(event)

    def _hit_handle(self, scene_pos: QPointF) -> int | None:
        best: int | None = None
        best_dist = HANDLE_RADIUS * 2
        for i, handle in enumerate(self._handles):
            center = handle.sceneBoundingRect().center()
            dx = scene_pos.x() - center.x()
            dy = scene_pos.y() - center.y()
            dist = math.hypot(dx, dy)
            if dist < best_dist:
                best_dist = dist
                best = i
        return best
