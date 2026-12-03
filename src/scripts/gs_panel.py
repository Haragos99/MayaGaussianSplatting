"""Splat Manager: a dockable panel for the Gaussian splat nodes in the scene.

Lists the splat nodes, shows the selected one's .ply file and what is in it,
edits its display settings live, and converts it to a mesh. The panel and
Maya stay in sync both ways: selecting a node in either selects it in the
other, and attribute changes made anywhere (Attribute Editor, undo, scripts)
show up here.
"""

import os

import maya.api.OpenMaya as om
import maya.cmds as cmds
from maya.app.general.mayaMixin import MayaQWidgetDockableMixin

try:
    from PySide6 import QtCore, QtWidgets
except ImportError:
    from PySide2 import QtCore, QtWidgets

import gs_menu

NODE_TYPE = gs_menu.NODE_TYPE
OBJECT_NAME = "gsSplatManager"
WORKSPACE_CONTROL = OBJECT_NAME + "WorkspaceControl"

# Scene events after which the node list is rebuilt.
SCENE_EVENTS = ("DagObjectCreated", "NameChanged", "SceneOpened", "NewSceneOpened", "Undo", "Redo")

_panel = None


# ------------------------------------------------------------ splat nodes --

def splat_nodes():
    """Long names of every splat shape in the scene, sorted by transform name."""
    shapes = cmds.ls(type=NODE_TYPE, long=True) or []
    return sorted(shapes, key=lambda shape: display_name(shape).lower())


def display_name(shape):
    """The transform's short name: what the Outliner shows for the node."""
    parents = cmds.listRelatives(shape, parent=True) or []
    return parents[0] if parents else shape.split("|")[-1]


def transform_of(shape):
    parents = cmds.listRelatives(shape, parent=True, fullPath=True) or []
    return parents[0] if parents else shape


def selected_splat_node():
    """The first selected splat shape (or the one under a selected transform)."""
    for node in cmds.ls(selection=True, long=True) or []:
        if cmds.objectType(node, isType=NODE_TYPE):
            return node
        for shape in cmds.listRelatives(node, shapes=True, fullPath=True) or []:
            if cmds.objectType(shape, isType=NODE_TYPE):
                return shape
    return None


_info_cache = {}


def ply_info(path):
    """One line describing a splat .ply from its header, or why it cannot be read."""
    if not path:
        return "No file: the node shows the sample model."
    if not os.path.isfile(path):
        return "File not found."

    key = (path, os.path.getmtime(path))
    if key not in _info_cache:
        _info_cache.clear()
        _info_cache[key] = _read_ply_info(path)
    return _info_cache[key]


def _read_ply_info(path):
    count, fmt, names = None, "", []
    try:
        with open(path, "rb") as handle:
            for _ in range(1000):
                line = handle.readline().decode("ascii", "replace").strip()
                if not line or line == "end_header":
                    break
                words = line.split()
                if words[0] == "format" and len(words) > 1:
                    fmt = words[1]
                elif words[0] == "element" and len(words) > 2 and words[1] == "vertex":
                    count = int(words[2])
                elif words[0] == "property" and count is not None and len(words) > 2:
                    names.append(words[-1])
    except (OSError, ValueError):
        return "Could not read the file header."

    if count is None:
        return "Not a splat .ply (no vertex element)."

    parts = ["{0:,} splats".format(count), _format_size(os.path.getsize(path))]
    if "packed_position" in names:
        parts.append("compressed")
    else:
        rest = sum(1 for name in names if name.startswith("f_rest_"))
        degree = {0: 0, 9: 1, 24: 2, 45: 3}.get(rest)
        if degree:
            parts.append("SH degree {0}{1}".format(degree, " (degree 1 shown)" if degree > 1 else ""))
        elif "f_dc_0" in names or "red" in names:
            parts.append("base colour only")
    if fmt and fmt != "binary_little_endian":
        parts.append(fmt)
    return "  ·  ".join(parts)


def _format_size(size):
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return "{0:.0f} {1}".format(size, unit) if unit == "bytes" else "{0:.1f} {1}".format(size, unit)
        size /= 1024.0


def _safely(function):
    """A Maya callback that does nothing once Qt has deleted the panel."""
    def call(*_):
        try:
            function()
        except RuntimeError:
            pass
    return call


# --------------------------------------------------------------------- ui --

class AttributeBinding(object):
    """Keeps one Qt control and one node attribute in step."""

    def __init__(self, attribute, widget, signal, read, write):
        self.attribute = attribute
        self.widget = widget
        self.read = read      # widget -> value
        self.write = write    # value -> widget
        self.signal = signal


class SplatManagerPanel(MayaQWidgetDockableMixin, QtWidgets.QWidget):

    def __init__(self, parent=None):
        super(SplatManagerPanel, self).__init__(parent=parent)
        self.setObjectName(OBJECT_NAME)
        self.setWindowTitle("Gaussian Splat Manager")
        self.setMinimumWidth(320)

        self._handle = None          # MObjectHandle of the shape being edited
        self._syncing = False        # True while widgets are filled from the node
        self._node_callbacks = []    # attribute changes of the current node
        self._scene_callbacks = []   # scene events, node deletion

        # Maya callbacks run in the middle of commands: act on the next Qt
        # tick instead, which also coalesces bursts of events into one refresh.
        self._refresh_timer = self._single_shot(self._refresh_list)
        self._node_timer = self._single_shot(self._read_node)
        self._selection_timer = self._single_shot(self._follow_maya_selection)

        self._build()
        self._start_listening()
        self._refresh_list()
        self._follow_maya_selection()

    @property
    def node(self):
        """Long name of the shape being edited, None if there is none.

        Follows renames: the node is tracked by its handle, not its name.
        """
        if self._handle is None or not self._handle.isValid():
            return None
        return om.MDagPath.getAPathTo(self._handle.object()).fullPathName()

    def _single_shot(self, slot):
        timer = QtCore.QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(0)
        timer.timeout.connect(slot)
        return timer

    # ---------------------------------------------------------------- build --

    def _build(self):
        layout = QtWidgets.QVBoxLayout(self)

        # Nodes
        nodes = QtWidgets.QGroupBox("Splat nodes")
        box = QtWidgets.QVBoxLayout(nodes)
        self.node_list = QtWidgets.QListWidget()
        self.node_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.node_list.setMinimumHeight(90)
        self.node_list.itemSelectionChanged.connect(self._on_list_selection)
        box.addWidget(self.node_list)

        buttons = QtWidgets.QHBoxLayout()
        load_button = QtWidgets.QPushButton("Load .ply...")
        load_button.setToolTip("Create a splat node from a .ply file")
        load_button.clicked.connect(lambda: gs_menu.load_ply())
        new_button = QtWidgets.QPushButton("New")
        new_button.setToolTip("Create a splat node without a file (shows the sample model)")
        new_button.clicked.connect(lambda: gs_menu.create_splat_node())
        self.delete_button = QtWidgets.QPushButton("Delete")
        self.delete_button.setToolTip("Delete the selected splat node")
        self.delete_button.clicked.connect(self._delete_node)
        buttons.addWidget(load_button, 2)
        buttons.addWidget(new_button, 1)
        buttons.addWidget(self.delete_button, 1)
        box.addLayout(buttons)
        layout.addWidget(nodes)

        # File
        self.file_group = QtWidgets.QGroupBox("File")
        box = QtWidgets.QVBoxLayout(self.file_group)
        row = QtWidgets.QHBoxLayout()
        self.file_edit = QtWidgets.QLineEdit()
        self.file_edit.setPlaceholderText("path to a .ply file")
        self.file_edit.editingFinished.connect(self._on_file_edited)
        browse = QtWidgets.QPushButton("...")
        browse.setFixedWidth(30)
        browse.setToolTip("Choose a .ply file")
        browse.clicked.connect(self._browse_file)
        reload_button = QtWidgets.QPushButton("Reload")
        reload_button.setToolTip("Read the file again, e.g. after it was rewritten")
        reload_button.clicked.connect(self._reload_file)
        row.addWidget(self.file_edit)
        row.addWidget(browse)
        row.addWidget(reload_button)
        box.addLayout(row)
        self.file_info = QtWidgets.QLabel()
        self.file_info.setWordWrap(True)
        self.file_info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        box.addWidget(self.file_info)
        layout.addWidget(self.file_group)

        # Display
        self.display_group = QtWidgets.QGroupBox("Display")
        form = QtWidgets.QFormLayout(self.display_group)

        self.splat_size = QtWidgets.QDoubleSpinBox()
        self.splat_size.setRange(0.1, 2.0)
        self.splat_size.setSingleStep(0.05)
        self.splat_size.setDecimals(2)
        self.splat_size.setToolTip("Scales every splat. 1 = as trained.")
        self.splat_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.splat_slider.setRange(10, 200)   # hundredths of splatSize
        self.splat_slider.valueChanged.connect(lambda value: self.splat_size.setValue(value / 100.0))
        self.splat_size.valueChanged.connect(
            lambda value: self._quietly(self.splat_slider, lambda: self.splat_slider.setValue(int(round(value * 100)))))
        size_row = QtWidgets.QHBoxLayout()
        size_row.addWidget(self.splat_slider, 1)
        size_row.addWidget(self.splat_size)
        form.addRow("Splat size", size_row)

        self.view_dependent = QtWidgets.QCheckBox("View dependent color")
        self.view_dependent.setToolTip("Color changes with the viewing angle (spherical harmonics).")
        form.addRow(self.view_dependent)

        self.wireframe_points = QtWidgets.QCheckBox("Points in wireframe (4)")
        self.wireframe_points.setToolTip("In wireframe display, draw one point per splat, like particles.")
        form.addRow(self.wireframe_points)

        self.point_size = QtWidgets.QDoubleSpinBox()
        self.point_size.setRange(1.0, 20.0)
        self.point_size.setSingleStep(1.0)
        self.point_size.setDecimals(1)
        self.point_size.setSuffix(" px")
        form.addRow("Point size", self.point_size)

        self.bounding_box = QtWidgets.QCheckBox("Bounding box")
        self.info = QtWidgets.QCheckBox("Info label (splat count, FPS)")
        form.addRow(self.bounding_box)
        form.addRow(self.info)
        layout.addWidget(self.display_group)

        self.bindings = [
            AttributeBinding("splatSize", self.splat_size, self.splat_size.valueChanged,
                             self.splat_size.value, self.splat_size.setValue),
            AttributeBinding("viewDependentColor", self.view_dependent, self.view_dependent.toggled,
                             self.view_dependent.isChecked, self.view_dependent.setChecked),
            AttributeBinding("wireframeAsPoints", self.wireframe_points, self.wireframe_points.toggled,
                             self.wireframe_points.isChecked, self.wireframe_points.setChecked),
            AttributeBinding("pointSize", self.point_size, self.point_size.valueChanged,
                             self.point_size.value, self.point_size.setValue),
            AttributeBinding("enableBoundingBox", self.bounding_box, self.bounding_box.toggled,
                             self.bounding_box.isChecked, self.bounding_box.setChecked),
            AttributeBinding("enableInfo", self.info, self.info.toggled,
                             self.info.isChecked, self.info.setChecked),
        ]
        for binding in self.bindings:
            binding.signal.connect(lambda *_, b=binding: self._on_widget_changed(b))
        self.wireframe_points.toggled.connect(self.point_size.setEnabled)

        # Convert
        self.convert_group = QtWidgets.QGroupBox("Convert to mesh")
        form = QtWidgets.QFormLayout(self.convert_group)
        self.resolution = QtWidgets.QSpinBox()
        self.resolution.setRange(8, 1024)
        self.resolution.setSingleStep(32)
        self.resolution.setValue(128)
        self.resolution.setToolTip("Voxel grid resolution. Higher means more detail and slower conversion.")
        form.addRow("Resolution", self.resolution)
        self.iso_level = QtWidgets.QDoubleSpinBox()
        self.iso_level.setRange(0.01, 1.0)
        self.iso_level.setSingleStep(0.01)
        self.iso_level.setDecimals(3)
        self.iso_level.setValue(0.2)
        self.iso_level.setToolTip("Density threshold of the surface. Lower means a thicker mesh.")
        form.addRow("Iso level", self.iso_level)
        convert_button = QtWidgets.QPushButton("Convert to Mesh")
        convert_button.clicked.connect(self._convert)
        form.addRow(convert_button)
        layout.addWidget(self.convert_group)

        layout.addStretch(1)

    @staticmethod
    def _quietly(widget, change):
        widget.blockSignals(True)
        try:
            change()
        finally:
            widget.blockSignals(False)

    # ------------------------------------------------------------ listening --

    def _start_listening(self):
        for event in SCENE_EVENTS:
            self._scene_callbacks.append(
                om.MEventMessage.addEventCallback(event, _safely(self._refresh_timer.start)))
        self._scene_callbacks.append(
            om.MEventMessage.addEventCallback("SelectionChanged", _safely(self._selection_timer.start)))
        # Deleting a node: it still exists inside the callback, so refresh afterwards.
        self._scene_callbacks.append(
            om.MDGMessage.addNodeRemovedCallback(_safely(self._refresh_timer.start), NODE_TYPE))

    def _stop_listening(self):
        self._watch_node(None)
        for callback in self._scene_callbacks:
            om.MMessage.removeCallback(callback)
        self._scene_callbacks = []

    def _watch_node(self, shape):
        """Follow attribute changes of `shape` (None stops following)."""
        for callback in self._node_callbacks:
            om.MMessage.removeCallback(callback)
        self._node_callbacks = []
        if shape and cmds.objExists(shape):
            node = om.MSelectionList().add(shape).getDependNode(0)
            self._node_callbacks.append(
                om.MNodeMessage.addAttributeChangedCallback(node, _safely(self._node_timer.start)))

    # --------------------------------------------------------- scene -> ui --

    def _refresh_list(self):
        shapes = splat_nodes()
        if self.node not in shapes:
            self._handle = None

        self.node_list.blockSignals(True)
        try:
            self.node_list.clear()
            for shape in shapes:
                item = QtWidgets.QListWidgetItem(display_name(shape))
                item.setData(QtCore.Qt.UserRole, shape)
                item.setToolTip(cmds.getAttr(shape + ".fileName") or "no file (sample model)")
                self.node_list.addItem(item)
                if shape == self.node:
                    item.setSelected(True)
        finally:
            self.node_list.blockSignals(False)

        if self.node is None and len(shapes) == 1:
            self._set_node(shapes[0])
        else:
            self._set_node(self.node)

    def _follow_maya_selection(self):
        shape = selected_splat_node()
        if shape and shape != self.node:
            self._set_node(shape)
            self._select_in_list(shape)

    def _select_in_list(self, shape):
        self.node_list.blockSignals(True)
        try:
            for row in range(self.node_list.count()):
                item = self.node_list.item(row)
                item.setSelected(item.data(QtCore.Qt.UserRole) == shape)
        finally:
            self.node_list.blockSignals(False)

    def _set_node(self, shape):
        if shape is not None and not cmds.objExists(shape):
            shape = None
        if shape != self.node or not self._node_callbacks:
            self._handle = (om.MObjectHandle(om.MSelectionList().add(shape).getDependNode(0))
                            if shape else None)
            self._watch_node(shape)
        has_node = shape is not None
        for group in (self.file_group, self.display_group, self.convert_group):
            group.setEnabled(has_node)
        self.delete_button.setEnabled(has_node)
        self._read_node()

    def _read_node(self):
        """Fill every control from the current node."""
        if self.node is None or not cmds.objExists(self.node):
            self.file_edit.clear()
            self.file_info.setText("Select or create a splat node.")
            return

        self._syncing = True
        try:
            path = cmds.getAttr(self.node + ".fileName") or ""
            if not self.file_edit.hasFocus():
                self.file_edit.setText(path)
            self.file_info.setText(ply_info(path))
            for binding in self.bindings:
                value = cmds.getAttr(self.node + "." + binding.attribute)
                binding.write(value)
            self.point_size.setEnabled(self.wireframe_points.isChecked())
        finally:
            self._syncing = False

    # --------------------------------------------------------- ui -> scene --

    def _on_list_selection(self):
        items = self.node_list.selectedItems()
        if not items:
            return
        shape = items[0].data(QtCore.Qt.UserRole)
        if cmds.objExists(shape):
            self._set_node(shape)
            cmds.select(transform_of(shape), replace=True)

    def _on_widget_changed(self, binding):
        if self._syncing or self.node is None or not cmds.objExists(self.node):
            return
        cmds.setAttr(self.node + "." + binding.attribute, binding.read())

    def _set_file(self, path):
        if self.node is None:
            return
        cmds.setAttr(self.node + ".fileName", path, type="string")
        self._read_node()
        self._refresh_timer.start()   # tooltip of the list entry

    def _on_file_edited(self):
        if self.node is None:
            return
        path = self.file_edit.text().strip()
        if path != (cmds.getAttr(self.node + ".fileName") or ""):
            self._set_file(path)

    def _browse_file(self):
        current = self.file_edit.text().strip()
        start = os.path.dirname(current) if current and os.path.isdir(os.path.dirname(current)) else None
        path = gs_menu.browse_ply(start)
        if path:
            self._set_file(path)

    def _reload_file(self):
        # Setting fileName again, even to the same path, makes the node reload.
        if self.node is not None:
            self._set_file(cmds.getAttr(self.node + ".fileName") or "")

    def _delete_node(self):
        if self.node is not None and cmds.objExists(self.node):
            cmds.delete(transform_of(self.node))

    def _convert(self):
        if self.node is None or not cmds.objExists(self.node):
            return
        import splat_to_mesh
        cmds.select(transform_of(self.node), replace=True)
        splat_to_mesh.convert(self.resolution.value(), self.iso_level.value())

    # ---------------------------------------------------------------- close --

    def dockCloseEventTriggered(self):
        self._stop_listening()

    def closeEvent(self, event):
        self._stop_listening()
        super(SplatManagerPanel, self).closeEvent(event)


def close():
    """Close the panel if it is open."""
    global _panel
    if _panel is not None:
        try:
            _panel._stop_listening()
        except RuntimeError:
            pass   # Qt object already deleted
        _panel = None
    if cmds.workspaceControl(WORKSPACE_CONTROL, query=True, exists=True):
        cmds.workspaceControl(WORKSPACE_CONTROL, edit=True, close=True)
        # With retain=False closing already deleted it; a docked one may remain.
        if cmds.workspaceControl(WORKSPACE_CONTROL, query=True, exists=True):
            cmds.deleteUI(WORKSPACE_CONTROL, control=True)


def show():
    """Open the Splat Manager (dockable), replacing an open one."""
    global _panel
    close()
    _panel = SplatManagerPanel()
    _panel.show(dockable=True, floating=True, width=360, height=640, retain=False)
    return _panel


if __name__ == "__main__":
    show()
