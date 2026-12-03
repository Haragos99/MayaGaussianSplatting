"""The "Gaussian Splatting" menu in Maya's main menu bar.

The plug-in builds it when it loads (MFnPlugin::registerUI in src/Main.cpp)
and removes it when it unloads.
"""

import maya.cmds as cmds

MENU_NAME = "gsMainMenu"
MENU_LABEL = "Gaussian Splatting"
NODE_TYPE = "GaussianSplattingLocator"
PLY_FILTER = "Gaussian Splat PLY (*.ply);;All Files (*.*)"


def create():
    """(Re)build the menu. Does nothing in batch mode."""
    if cmds.about(batch=True):
        return None
    delete()
    menu = cmds.menu(MENU_NAME, label=MENU_LABEL, parent="MayaWindow", tearOff=True)

    cmds.menuItem(label="Splat Manager...", parent=menu,
                  annotation="Dockable panel: splat nodes, their files, display settings and mesh conversion",
                  command=lambda *_: _show("gs_panel"))

    cmds.menuItem(divider=True, dividerLabel="Splats", parent=menu)
    cmds.menuItem(label="Load .ply...", parent=menu,
                  annotation="Create a splat node from a .ply file",
                  command=lambda *_: load_ply())
    cmds.menuItem(label="Create Splat Node", parent=menu,
                  annotation="Create a splat node without a file (shows the sample model)",
                  command=lambda *_: create_splat_node())

    cmds.menuItem(divider=True, dividerLabel="Convert", parent=menu)
    cmds.menuItem(label="Splat to Mesh...", parent=menu,
                  annotation="Turn the selected splat node into a polygon mesh",
                  command=lambda *_: _show("splat_to_mesh"))
    return menu


def delete():
    """Remove the menu and close the Splat Manager (used when the plug-in unloads)."""
    import sys
    panel_module = sys.modules.get("gs_panel")
    if panel_module is not None:
        panel_module.close()
    if cmds.menu(MENU_NAME, exists=True):
        cmds.deleteUI(MENU_NAME, menu=True)


def plugin_ready():
    return NODE_TYPE in (cmds.allNodeTypes() or [])


def create_splat_node(path=None):
    """A new splat node, optionally showing `path` and named after it. Returns the shape."""
    if not plugin_ready():
        cmds.warning("Load the MayaGaussianSplatting plug-in first "
                     "(Windows > Settings/Preferences > Plug-in Manager).")
        return None

    cmds.undoInfo(openChunk=True, chunkName="gsCreateSplatNode")
    try:
        # The plug-in names it gaussianSplat# / gaussianSplatShape#.
        shape = cmds.createNode(NODE_TYPE)
        transform = cmds.listRelatives(shape, parent=True)[0]
        if path:
            cmds.setAttr(shape + ".fileName", str(path), type="string")
            name = _node_name(path)
            transform = cmds.rename(transform, name)
            shape = cmds.listRelatives(transform, shapes=True)[0]
            shape = cmds.rename(shape, transform.split("|")[-1] + "Shape")
        cmds.select(transform, replace=True)
    finally:
        cmds.undoInfo(closeChunk=True)
    return cmds.ls(shape, long=True)[0]


def browse_ply(start=None):
    """Ask for a .ply file. Returns the path or None."""
    kwargs = {}
    if start:
        kwargs["startingDirectory"] = start
    chosen = cmds.fileDialog2(fileFilter=PLY_FILTER, fileMode=1,
                              caption="Load Gaussian Splat", **kwargs)
    return chosen[0] if chosen else None


def load_ply():
    path = browse_ply()
    return create_splat_node(path) if path else None


def _node_name(path):
    """A valid node name from a file name: scan-01.ply -> scan_01."""
    stem = str(path).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    safe = "".join(c if c.isalnum() else "_" for c in stem).strip("_") or "gaussianSplat"
    return safe if not safe[0].isdigit() else "gs_" + safe


def _show(module_name):
    # Imported on first use, so a broken optional tool cannot break the menu.
    module = __import__(module_name)
    return module.show()
