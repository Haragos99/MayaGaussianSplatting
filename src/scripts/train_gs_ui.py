"""Train a Gaussian Splatting model from Maya."""

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import maya.cmds as cmds
from maya import OpenMayaUI as omui
from maya.app.general.mayaMixin import MayaQWidgetDockableMixin

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from shiboken6 import wrapInstance
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    from shiboken2 import wrapInstance

NODE_TYPE = "GaussianSplattingLocator"
OBJECT_NAME = "gsTrainPanel"
WORKSPACE_CONTROL = OBJECT_NAME + "WorkspaceControl"
POLL_MS = 500
STOP_GRACE_S = 30.0

# Filled in by CMake (configure_file); used when the optionVar is not set.
_TRAINER_DIR_TEMPLATE = r"@GS_TRAINER_DIR@"

FINAL_STATES = ("done", "stopped", "cancelled", "error")

# optionVar name -> default, for every persisted field.
OPTION_PREFIX = "gsTrain_"

_session = None
_panel = None


# ------------------------------------------------------------------ paths --

def default_trainer_dir():
    """The `training` folder that contains the gstrain package."""
    if cmds.optionVar(exists="gsTrainerDir"):
        return Path(cmds.optionVar(query="gsTrainerDir"))
    if not _TRAINER_DIR_TEMPLATE.startswith("@"):
        return Path(_TRAINER_DIR_TEMPLATE)
    # Run straight from the source tree: <repo>/src/scripts/train_gs_ui.py.
    try:
        return Path(__file__).resolve().parents[2] / "training"
    except NameError:
        return Path()


def venv_python(trainer_dir):
    if sys.platform == "win32":
        return Path(trainer_dir) / ".venv" / "Scripts" / "python.exe"
    return Path(trainer_dir) / ".venv" / "bin" / "python"


def child_environment():
    """Environment for the trainer without Maya's Python and Qt variables.

    Left in place they make the external interpreter load Maya's stdlib or Qt
    plugins, and it fails to start or crashes on import.
    """
    blocked = {
        "PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE", "PYTHONNOUSERSITE",
        "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QML2_IMPORT_PATH",
        "QT_AUTO_SCREEN_SCALE_FACTOR", "LD_LIBRARY_PATH", "LD_PRELOAD",
    }
    env = {key: value for key, value in os.environ.items() if key.upper() not in blocked}
    env["PYTHONUNBUFFERED"] = "1"  # train_log.txt fills as it runs
    return env


def maya_main_window():
    pointer = omui.MQtUtil.mainWindow()
    return wrapInstance(int(pointer), QtWidgets.QWidget) if pointer else None


# ------------------------------------------------------------ splat nodes --

def plugin_ready():
    return NODE_TYPE in (cmds.allNodeTypes() or [])


def find_selected_splat_node():
    """The first selected splat locator shape (or the one under a selected transform)."""
    for node in cmds.ls(selection=True, long=True) or []:
        if cmds.objectType(node, isType=NODE_TYPE):
            return node
        for shape in cmds.listRelatives(node, shapes=True, fullPath=True) or []:
            if cmds.objectType(shape, isType=NODE_TYPE):
                return shape
    return None


def create_splat_node(label):
    """A new splat locator named after the training run. Returns the shape."""
    safe = "".join(c if c.isalnum() else "_" for c in label).strip("_") or "run"
    transform = cmds.createNode("transform", name="gsTrained_" + safe)
    shape = cmds.createNode(NODE_TYPE, name=transform.split("|")[-1] + "Shape", parent=transform)
    return cmds.ls(shape, long=True)[0]


def set_splat_file(node, path):
    """Point the locator at `path` and make it reload, even if the path is unchanged.

    The node reloads when fileName is dirtied (setDependentsDirty) and reads
    the file at the next draw, so the empty value in between is never loaded.
    """
    cmds.setAttr(node + ".fileName", "", type="string")
    cmds.setAttr(node + ".fileName", str(path), type="string")


def newest_snapshot(output, newer_than=0.0):
    """(iteration, path) of the newest point_cloud/iteration_N/point_cloud.ply, or (0, None).

    `newer_than` (a time.time() value) skips snapshots left by an earlier run.
    """
    best = (0, None)
    folder = Path(output) / "point_cloud"
    if not folder.is_dir():
        return best
    for entry in folder.iterdir():
        if not entry.name.startswith("iteration_"):
            continue
        try:
            iteration = int(entry.name[len("iteration_"):])
            ply = entry / "point_cloud.ply"
            if ply.stat().st_mtime < newer_than:
                continue
        except (ValueError, OSError):
            continue
        if iteration > best[0]:
            best = (iteration, ply)
    return best


def short_name(node):
    return (node or "").split("|")[-1]


# ---------------------------------------------------------------- session --

class TrainingSession(object):
    """One trainer process and what has been read from its output folder."""

    def __init__(self, command, trainer_dir, output, total):
        self.command = command
        self.output = Path(output)
        self.total = total
        self.started = time.time()
        self.stop_requested_at = None
        self.terminated = False
        self.latest = None          # newest training record (has "loss")
        self.last_event = ""
        self.state = "starting"
        self.message = ""
        self.final_iteration = None
        self.node = None             # splat locator shape this run loads into
        self.loaded_iteration = 0    # newest snapshot already loaded
        self.final_loaded = False
        self._progress_offset = 0
        self._progress_rest = b""

        # Remove the previous run's final status so it is not read as ours.
        for name in ("status.json", "STOP"):
            try:
                (self.output / name).unlink()
            except OSError:
                pass
        # progress.jsonl is appended across runs (resume): only read what is new.
        progress = self.output / "progress.jsonl"
        if progress.is_file():
            self._progress_offset = progress.stat().st_size

        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        self.log_path = self.output / "train_log.txt"
        self._log = open(str(self.log_path), "w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(trainer_dir),
                env=child_environment(),
                stdout=self._log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
            )
        except OSError:
            self._close_log()
            raise

    # -- state ------------------------------------------------------------

    @property
    def running(self):
        return self.process.poll() is None

    @property
    def returncode(self):
        return self.process.poll()

    def poll(self):
        """Read new progress and status; enforce the stop grace period."""
        self._read_progress()
        self._read_status()
        if (self.running and self.stop_requested_at is not None and not self.terminated
                and time.time() - self.stop_requested_at > STOP_GRACE_S):
            self.terminate()
        if not self.running:
            self._close_log()
            if self.state not in FINAL_STATES:
                # Died without a final status (crash, kill, missing torch...).
                self.state = "error"
                self.message = self.message or "trainer exited with code {0}: {1}".format(
                    self.returncode, self._last_log_line())

    def _last_log_line(self):
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return ""
        return lines[-1] if lines else ""

    def _read_progress(self):
        path = self.output / "progress.jsonl"
        try:
            with open(str(path), "rb") as handle:
                handle.seek(self._progress_offset)
                chunk = handle.read()
        except OSError:
            return
        if not chunk:
            return
        self._progress_offset += len(chunk)
        data = self._progress_rest + chunk
        lines = data.split(b"\n")
        self._progress_rest = lines.pop()  # partial last line, finished next time
        for line in lines:
            try:
                record = json.loads(line.decode("utf-8"))
            except ValueError:
                continue
            if "loss" in record:
                self.latest = record
            elif "event" in record:
                self.last_event = record["event"]

    def _read_status(self):
        try:
            with open(str(self.output / "status.json"), "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return
        self.state = payload.get("state", self.state)
        if self.state in FINAL_STATES and "iteration" in payload:
            self.final_iteration = int(payload["iteration"])
        if self.state == "error":
            self.message = payload.get("message", "")
        elif "ply" in payload:
            self.message = payload["ply"]

    # -- control ----------------------------------------------------------

    def request_stop(self):
        """Graceful: the trainer finishes the iteration and still exports."""
        (self.output / "STOP").write_text("", encoding="utf-8")
        self.stop_requested_at = time.time()

    def terminate(self):
        self.terminated = True
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def _close_log(self):
        if self._log is not None:
            self._log.close()
            self._log = None


# --------------------------------------------------------------------- ui --

class PathRow(QtWidgets.QWidget):
    """Line edit plus a browse button, for a file or a directory."""

    def __init__(self, caption, pick_directory=True, file_filter="", parent=None):
        super(PathRow, self).__init__(parent)
        self.caption = caption
        self.pick_directory = pick_directory
        self.file_filter = file_filter

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QtWidgets.QLineEdit()
        button = QtWidgets.QPushButton("...")
        button.setFixedWidth(30)
        button.clicked.connect(self._browse)
        layout.addWidget(self.edit)
        layout.addWidget(button)

    def _browse(self):
        start = self.text() or str(Path.home())
        if self.pick_directory:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(self, self.caption, start)
        else:
            chosen, _ = QtWidgets.QFileDialog.getOpenFileName(self, self.caption, start, self.file_filter)
        if chosen:
            self.setText(chosen)

    def text(self):
        return self.edit.text().strip()

    def setText(self, value):
        self.edit.setText(value or "")


class TrainPanel(MayaQWidgetDockableMixin, QtWidgets.QWidget):

    def __init__(self, parent=None):
        super(TrainPanel, self).__init__(parent=parent)
        self.setObjectName(OBJECT_NAME)
        self.setWindowTitle("Gaussian Splatting Training")
        self.setMinimumWidth(380)

        self._pixmap = None
        self._preview_stamp = None
        self._shown_final = None

        self._build()
        self._restore_settings()

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)

        # Reattach to a run started before the panel was last closed.
        if _session is not None:
            self.output.setText(str(_session.output))
            self.progress.setMaximum(_session.total)
            self._timer.start()
            self._poll()
        self._set_running(_session is not None and _session.running)

    # ---------------------------------------------------------------- build --

    def _build(self):
        layout = QtWidgets.QVBoxLayout(self)

        scene = QtWidgets.QGroupBox("Scene")
        form = QtWidgets.QFormLayout(scene)
        self.source = PathRow("COLMAP project folder")
        self.output = PathRow("Training output folder")
        self.source.edit.setPlaceholderText("folder with sparse/0 and images/")
        self.output.edit.setPlaceholderText("where point_cloud.ply is written")
        self.source.edit.editingFinished.connect(self._suggest_output)
        form.addRow("COLMAP", self.source)
        form.addRow("Output", self.output)
        layout.addWidget(scene)

        settings = QtWidgets.QGroupBox("Training")
        form = QtWidgets.QFormLayout(settings)
        self.iterations = QtWidgets.QSpinBox()
        self.iterations.setRange(10, 200000)
        self.iterations.setSingleStep(1000)
        self.iterations.setValue(7000)
        form.addRow("Iterations", self.iterations)

        self.max_edge = QtWidgets.QSpinBox()
        self.max_edge.setRange(32, 8192)
        self.max_edge.setSingleStep(160)
        self.max_edge.setValue(480)
        self.max_edge.setSuffix(" px")
        self.max_edge.setToolTip("Long side of the training images. Larger is sharper but slower.")
        form.addRow("Image size", self.max_edge)

        self.strategy = QtWidgets.QComboBox()
        self.strategy.addItem("default (3DGS densify)", "default")
        self.strategy.addItem("mcmc (capped splat count)", "mcmc")
        form.addRow("Strategy", self.strategy)

        self.sh_degree = QtWidgets.QComboBox()
        for degree in (0, 1, 2, 3):
            self.sh_degree.addItem(str(degree), degree)
        self.sh_degree.setCurrentIndex(3)
        self.sh_degree.setToolTip("Spherical harmonics: 0 = flat colour, 3 = view-dependent shading.")
        form.addRow("SH degree", self.sh_degree)

        self.up_axis = QtWidgets.QComboBox()
        self.up_axis.addItem("COLMAP (as captured)", "colmap")
        self.up_axis.addItem("Maya Y-up", "maya-y")
        form.addRow("Up axis", self.up_axis)

        self.preview_every = QtWidgets.QSpinBox()
        self.preview_every.setRange(0, 100000)
        self.preview_every.setSingleStep(100)
        self.preview_every.setValue(250)
        self.preview_every.setSpecialValueText("off")
        self.preview_every.setSuffix(" iter")
        form.addRow("Preview every", self.preview_every)
        layout.addWidget(settings)

        maya_box = QtWidgets.QGroupBox("Maya")
        form = QtWidgets.QFormLayout(maya_box)
        self.snapshot_every = QtWidgets.QSpinBox()
        self.snapshot_every.setRange(0, 100000)
        self.snapshot_every.setSingleStep(500)
        self.snapshot_every.setValue(1000)
        self.snapshot_every.setSpecialValueText("off")
        self.snapshot_every.setSuffix(" iter")
        self.snapshot_every.setToolTip("Export point_cloud/iteration_N/point_cloud.ply this often.")
        form.addRow("Snapshot every", self.snapshot_every)
        self.live_load = QtWidgets.QCheckBox("Load snapshots while training")
        self.live_load.setChecked(True)
        self.live_load.setToolTip("Update the splat locator with every new snapshot.")
        self.final_load = QtWidgets.QCheckBox("Load the result when finished")
        self.final_load.setChecked(True)
        form.addRow(self.live_load)
        form.addRow(self.final_load)
        layout.addWidget(maya_box)

        advanced = QtWidgets.QGroupBox("Advanced")
        advanced.setCheckable(True)
        advanced.setChecked(False)
        inner = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(inner)
        form.setContentsMargins(0, 0, 0, 0)
        self.python = PathRow("Trainer python.exe", pick_directory=False, file_filter="Python (python*.exe python*)")
        self.trainer_dir = PathRow("Folder that contains gstrain/")
        self.extra_args = QtWidgets.QLineEdit()
        self.extra_args.setPlaceholderText("e.g. --cap-max 500000 --background random")
        form.addRow("Python", self.python)
        form.addRow("Trainer", self.trainer_dir)
        form.addRow("Extra args", self.extra_args)
        box = QtWidgets.QVBoxLayout(advanced)
        box.addWidget(inner)
        inner.setVisible(False)
        advanced.toggled.connect(inner.setVisible)
        layout.addWidget(advanced)
        self._settings_widgets = (scene, settings, advanced)

        buttons = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("Start training")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.setToolTip("Finish the current iteration and export what is trained so far.")
        self.stop_button.clicked.connect(self.stop)
        self.load_button = QtWidgets.QPushButton("Load into Maya")
        self.load_button.setToolTip("Load the newest exported .ply into the selected splat locator "
                                    "(or the one this run created, or a new one).")
        self.load_button.clicked.connect(self.load_latest)
        self.log_button = QtWidgets.QPushButton("Open log")
        self.log_button.clicked.connect(self.open_log)
        buttons.addWidget(self.start_button, 2)
        buttons.addWidget(self.stop_button, 1)
        buttons.addWidget(self.load_button, 2)
        buttons.addWidget(self.log_button, 1)
        layout.addLayout(buttons)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setFormat("%v / %m")
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status = QtWidgets.QLabel("idle")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.metrics = QtWidgets.QLabel("-")
        self.metrics.setStyleSheet("font-family: monospace;")
        self.metrics.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.metrics)

        self.preview = QtWidgets.QLabel("no preview yet")
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumHeight(160)
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.preview.setStyleSheet("background: #2b2b2b; border: 1px solid #1a1a1a; color: #888;")
        self.preview.setToolTip("target | render | error")
        layout.addWidget(self.preview, 1)

    def _set_running(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running and (_session is None or _session.stop_requested_at is None))
        for widget in self._settings_widgets + (self.snapshot_every,):
            widget.setEnabled(not running)

    def _suggest_output(self):
        if self.source.text() and not self.output.text():
            self.output.setText(str(Path(self.source.text()) / "gstrain_output"))

    # ------------------------------------------------------------- settings --

    def _fields(self):
        """(optionVar suffix, getter, setter) for every persisted field."""
        def combo(widget):
            return (lambda: str(widget.currentData()),
                    lambda value: widget.setCurrentIndex(max(0, widget.findData(type(widget.currentData())(value)))))

        def spin(widget):
            return (lambda: str(widget.value()), lambda value: widget.setValue(int(value)))

        def line(widget):
            return (widget.text, widget.setText)

        def check(widget):
            return (lambda: "1" if widget.isChecked() else "0", lambda value: widget.setChecked(value == "1"))

        return {
            "source": line(self.source),
            "output": line(self.output),
            "python": line(self.python),
            "trainerDir": line(self.trainer_dir),
            "extraArgs": line(self.extra_args),
            "iterations": spin(self.iterations),
            "maxEdge": spin(self.max_edge),
            "previewEvery": spin(self.preview_every),
            "snapshotEvery": spin(self.snapshot_every),
            "liveLoad": check(self.live_load),
            "finalLoad": check(self.final_load),
            "strategy": combo(self.strategy),
            "shDegree": combo(self.sh_degree),
            "upAxis": combo(self.up_axis),
        }

    def _restore_settings(self):
        for name, (_, setter) in self._fields().items():
            key = OPTION_PREFIX + name
            if cmds.optionVar(exists=key):
                try:
                    setter(cmds.optionVar(query=key))
                except (TypeError, ValueError):
                    pass
        if not self.trainer_dir.text():
            self.trainer_dir.setText(str(default_trainer_dir()))
        if not self.python.text():
            self.python.setText(str(venv_python(self.trainer_dir.text())))

    def _store_settings(self):
        for name, (getter, _) in self._fields().items():
            cmds.optionVar(stringValue=(OPTION_PREFIX + name, getter()))

    # -------------------------------------------------------------- command --

    def build_command(self):
        command = [
            self.python.text(), "-m", "gstrain.cli", "train",
            "-s", self.source.text(),
            "-m", self.output.text(),
            "--iterations", str(self.iterations.value()),
            "--max-edge", str(self.max_edge.value()),
            "--strategy", self.strategy.currentData(),
            "--sh-degree", str(self.sh_degree.currentData()),
            "--up-axis", self.up_axis.currentData(),
            "--preview-every", str(self.preview_every.value()),
            "--save-iterations",
        ]
        # The final iteration is always exported; snapshots are the steps before it.
        every = self.snapshot_every.value()
        if every:
            command += [str(i) for i in range(every, self.iterations.value(), every)]
        if self.extra_args.text():
            command += shlex.split(self.extra_args.text(), posix=(sys.platform != "win32"))
        return command

    def _validate(self):
        source = Path(self.source.text())
        trainer = Path(self.trainer_dir.text())
        if not self.source.text():
            return "Choose the COLMAP project folder."
        if not source.is_dir():
            return "COLMAP project folder does not exist:\n{0}".format(source)
        if not ((source / "sparse").is_dir() or (source / "cameras.bin").is_file()
                or (source / "cameras.txt").is_file()):
            return "No COLMAP model in:\n{0}\n(expected sparse/0 inside it)".format(source)
        if not self.output.text():
            return "Choose an output folder."
        if not Path(self.python.text()).is_file():
            return ("Trainer Python not found:\n{0}\n\nCreate the training venv (see training/README.md) "
                    "or set it under Advanced.".format(self.python.text()))
        if not (trainer / "gstrain" / "cli.py").is_file():
            return "gstrain package not found in:\n{0}\nSet it under Advanced.".format(trainer)
        return None

    # -------------------------------------------------------------- actions --

    def start(self):
        global _session
        if _session is not None and _session.running:
            return self._warn("A training run is already in progress.")
        problem = self._validate()
        if problem:
            return self._warn(problem)

        output = Path(self.output.text())
        try:
            output.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            return self._warn("Cannot create the output folder:\n{0}".format(error))
        self._store_settings()

        try:
            _session = TrainingSession(self.build_command(), self.trainer_dir.text(), output,
                                       self.iterations.value())
        except OSError as error:
            _session = None
            return self._warn("Could not start the trainer:\n{0}".format(error))

        self._pixmap = None
        self._preview_stamp = None
        self._shown_final = None
        self.preview.clear()
        self.preview.setText("waiting for the first preview")
        self.progress.setMaximum(self.iterations.value())
        self.progress.setValue(0)
        self.metrics.setText("-")
        self.status.setText("starting (loading the images can take a while)")
        self._set_running(True)
        self._timer.start()

    def stop(self):
        if _session is None or not _session.running:
            return
        try:
            _session.request_stop()
        except OSError as error:
            return self._warn("Could not write the STOP file:\n{0}".format(error))
        self.status.setText("stopping after the current iteration, then exporting...")
        self.stop_button.setEnabled(False)

    def open_log(self):
        path = _session.log_path if _session is not None else Path(self.output.text()) / "train_log.txt"
        if not path.is_file():
            return self._warn("No log yet:\n{0}".format(path))
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    # ----------------------------------------------------------------- poll --

    def _poll(self):
        session = _session
        if session is None:
            self._timer.stop()
            return
        session.poll()
        self._show_progress(session)
        self._refresh_preview(session.output / "previews" / "latest.jpg")
        if session.running and self.live_load.isChecked():
            self._load_new_snapshot(session)
        if not session.running:
            self._timer.stop()
            self._set_running(False)
            self._show_final(session)
            self.finished(session)

    def _show_progress(self, session):
        record = session.latest
        if record:
            iteration = int(record.get("iteration", 0))
            if iteration > self.progress.maximum():
                self.progress.setMaximum(iteration)  # prune fine-tune runs past --iterations
            self.progress.setValue(iteration)
            self.metrics.setText(
                "loss {0:.4f}   PSNR {1:.2f} dB   {2:,} splats   SH {3}   {4}".format(
                    record.get("loss", 0.0), record.get("psnr", 0.0), int(record.get("splats", 0)),
                    record.get("sh_degree", "-"), _format_seconds(record.get("elapsed_s", 0.0))))
        if not session.running:
            if session.final_iteration:
                self.progress.setValue(min(session.final_iteration, self.progress.maximum()))
            return
        if session.stop_requested_at is not None:
            self.status.setText("stopping after the current iteration, then exporting...")
        elif session.state == "running":
            text = "training"
            if session.last_event:
                text += "  -  " + session.last_event
            self.status.setText(text)

    def _show_final(self, session):
        if self._shown_final is session:
            return
        self._shown_final = session
        state = session.state
        if state == "done":
            self.status.setText("done: {0}".format(session.message))
        elif state == "stopped":
            self.status.setText("stopped early, exported: {0}".format(session.message))
        elif state == "cancelled" or session.terminated:
            self.status.setText("cancelled (no export)")
        else:
            self.status.setText("error: {0}  (Open log for details)".format(session.message))
        if state == "error" and not session.terminated:
            cmds.warning("Gaussian Splatting training failed: {0}  Log: {1}".format(
                session.message, session.log_path))

    def finished(self, session):
        """Called once when a run has ended."""
        if session.state in ("done", "stopped") and self.final_load.isChecked() and not session.final_loaded:
            session.final_loaded = True
            node = self.load_into_maya(session.output / "point_cloud.ply", session)
            if node:
                self.status.setText(self.status.text() + "\nloaded into " + short_name(node))

    # ----------------------------------------------------------------- maya --

    def load_latest(self):
        """Button: the final export if there is one, else the newest snapshot."""
        session = _session if _session is not None and _session.output == Path(self.output.text()) else None
        output = Path(self.output.text())
        final = output / "point_cloud.ply"
        if final.is_file() and not (session is not None and session.running):
            path = final
        else:
            path = newest_snapshot(output)[1] or (final if final.is_file() else None)
        if path is None:
            return self._warn("Nothing exported yet in:\n{0}".format(output))
        self.load_into_maya(path, session, prefer_selection=True)

    def _load_new_snapshot(self, session):
        iteration, path = newest_snapshot(session.output, newer_than=session.started - 1.0)
        if path is None or iteration <= session.loaded_iteration:
            return
        session.loaded_iteration = iteration
        if self.load_into_maya(path, session):
            self.status.setText("training  -  loaded snapshot of iteration {0} into {1}".format(
                iteration, short_name(session.node)))

    def load_into_maya(self, path, session=None, prefer_selection=False):
        """Point a splat locator at `path`. Returns the shape node, or None."""
        if not plugin_ready():
            cmds.warning("Load the MayaGaussianSplatting plugin to view the trained splats.")
            return None

        node = None
        if prefer_selection:
            node = find_selected_splat_node()
        if node is None and session is not None and session.node and cmds.objExists(session.node):
            node = session.node
        if node is None and not prefer_selection:
            node = find_selected_splat_node()
        run_folder = path.parents[2] if path.parent.name.startswith("iteration_") else path.parent
        if node is None:
            node = create_splat_node(run_folder.name)
        if session is not None:
            session.node = node

        set_splat_file(node, path)
        label = path.parent.name.replace("_", " ") if path.parent != run_folder else "final"
        try:
            cmds.inViewMessage(assistMessage="Gaussian splats loaded: {0} ({1})".format(run_folder.name, label),
                               position="topCenter", fade=True)
        except RuntimeError:
            pass  # no viewport (batch mode)
        return node

    def _refresh_preview(self, path):
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return
        if stamp == self._preview_stamp:
            return
        pixmap = QtGui.QPixmap(str(path))
        if pixmap.isNull():
            return  # unreadable right now; the next tick tries again
        self._preview_stamp = stamp
        self._pixmap = pixmap
        self._fit_preview()

    def _fit_preview(self):
        if self._pixmap is None:
            return
        self.preview.setPixmap(self._pixmap.scaled(
            self.preview.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super(TrainPanel, self).resizeEvent(event)
        self._fit_preview()

    def _warn(self, message):
        cmds.warning(message.replace("\n", " "))
        QtWidgets.QMessageBox.warning(self, "Gaussian Splatting Training", message)

    # ---------------------------------------------------------------- close --

    def dockCloseEventTriggered(self):
        self._on_close()

    def closeEvent(self, event):
        self._on_close()
        super(TrainPanel, self).closeEvent(event)

    def _on_close(self):
        self._timer.stop()
        if _session is not None and _session.running:
            cmds.warning("Gaussian Splatting training keeps running in the background; "
                         "reopen the training panel to follow or stop it.")


def _format_seconds(seconds):
    seconds = int(seconds)
    if seconds < 3600:
        return "{0}:{1:02d}".format(seconds // 60, seconds % 60)
    return "{0}:{1:02d}:{2:02d}".format(seconds // 3600, seconds // 60 % 60, seconds % 60)


def session():
    """The current (or last) training run, or None."""
    return _session


def show():
    """Open the training panel (dockable), replacing an open one."""
    global _panel
    if cmds.workspaceControl(WORKSPACE_CONTROL, query=True, exists=True):
        cmds.workspaceControl(WORKSPACE_CONTROL, edit=True, close=True)
        # With retain=False closing already deleted it; a docked one may remain.
        if cmds.workspaceControl(WORKSPACE_CONTROL, query=True, exists=True):
            cmds.deleteUI(WORKSPACE_CONTROL, control=True)
    _panel = TrainPanel()
    _panel.show(dockable=True, floating=True, width=420, height=760, retain=False)
    return _panel


if __name__ == "__main__":
    show()
