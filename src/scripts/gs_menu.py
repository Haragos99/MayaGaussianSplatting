"""The "Gaussian Splatting" menu in Maya's main menu bar."""

import maya.cmds as cmds

MENU_NAME = "gsMainMenu"
MENU_LABEL = "Gaussian Splatting"
NODE_TYPE = "GaussianSplattingLocator"
PLY_FILTER = "Gaussian splats (*.ply);;All files (*.*)"


def create():
    """(Re)build the menu. Does nothing in batch mode."""
    if cmds.about(batch=True):
        return None
    delete()
    menu = cmds.menu(MENU_NAME, label=MENU_LABEL, parent="MayaWindow", tearOff=True)

    cmds.menuItem(divider=True, dividerLabel="Splats", parent=menu)
    cmds.menuItem(label="Create Splat Locator", parent=menu,
                  annotation="Create an empty Gaussian splat locator",
                  command=lambda *_: create_locator())
    cmds.menuItem(label="Load .ply...", parent=menu,
                  annotation="Create a splat locator from a .ply file",
                  command=lambda *_: load_ply())

    cmds.menuItem(divider=True, dividerLabel="Training", parent=menu)
    cmds.menuItem(label="Train from COLMAP...", parent=menu,
                  annotation="Train a Gaussian splat model from a COLMAP project",
                  command=lambda *_: _show("train_gs_ui"))

    cmds.menuItem(divider=True, dividerLabel="Convert", parent=menu)
    cmds.menuItem(label="Splat to Mesh...", parent=menu,
                  annotation="Turn the selected splat locator into a polygon mesh",
                  command=lambda *_: _show("splat_to_mesh"))
    return menu


def delete():
    if cmds.menu(MENU_NAME, exists=True):
        cmds.deleteUI(MENU_NAME, menu=True)


def create_locator(path=None, name="gsSplats"):
    """A new splat locator (transform + shape), optionally showing `path`. Returns the shape."""
    if NODE_TYPE not in (cmds.allNodeTypes() or []):
        cmds.warning("Load the MayaGaussianSplatting plug-in first (Windows > Settings/Preferences > Plug-in Manager).")
        return None
    transform = cmds.createNode("transform", name=name)
    shape = cmds.createNode(NODE_TYPE, name=transform.split("|")[-1] + "Shape", parent=transform)
    if path:
        cmds.setAttr(shape + ".fileName", str(path), type="string")
    cmds.select(transform, replace=True)
    return shape


def load_ply():
    chosen = cmds.fileDialog2(fileFilter=PLY_FILTER, fileMode=1, caption="Load Gaussian splats")
    if not chosen:
        return None
    path = chosen[0]
    stem = path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    safe = "".join(c if c.isalnum() else "_" for c in stem).strip("_") or "gsSplats"
    return create_locator(path, name=safe if not safe[0].isdigit() else "gs_" + safe)


def _show(module_name):
    # Imported on first use, so a broken optional tool cannot break the menu.
    module = __import__(module_name)
    return module.show()
