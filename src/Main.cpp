#include <maya/MFnPlugin.h>
#include <maya/MDrawRegistry.h>
#include <maya/MFileObject.h>
#include <maya/MGlobal.h>
#include "GaussianSplattingNode.h"
#include "GaussianSplattingDrawerOverrider.h"
#include "Data.h"
#include "meshconverter/SplatToMeshCommand.h"

namespace
{
    // The Python UI (src/scripts) is copied next to the .mll by CMake.
    // Called by Maya through MFnPlugin::registerUI when the plug-in loads and unloads.
    const char* kMenuProcs =
        "global proc gsCreateMenu() { python(\"import importlib, gs_menu; importlib.reload(gs_menu); gs_menu.create()\"); }\n"
        "global proc gsDeleteMenu() { python(\"import gs_menu; gs_menu.delete()\"); }\n";

    // Puts <plug-in folder>/scripts on sys.path so `import gs_menu` and friends work.
    MStatus addScriptsToPythonPath(const MFnPlugin& plugin)
    {
        MString scripts = plugin.loadPath() + "/scripts";

        MFileObject folder;
        folder.setRawFullName(scripts);
        if (!folder.exists())
        {
            MGlobal::displayWarning("Gaussian Splatting: no scripts folder at " + scripts +
                                    "; the menu is not available.");
            return MS::kFailure;
        }

        // Python single-quoted string: escape backslashes and quotes.
        std::string path = scripts.asChar();
        std::string quoted;
        for (char c : path)
        {
            if (c == '\\' || c == '\'')
                quoted += '\\';
            quoted += c;
        }

        const MString command = MString(
            "import os, sys\n"
            "_gs_scripts = os.path.normpath('") + quoted.c_str() + "')\n"
            "if _gs_scripts not in sys.path:\n"
            "    sys.path.insert(0, _gs_scripts)\n"
            "del _gs_scripts\n";
        return MGlobal::executePythonCommand(command);
    }

    void registerMenu(MFnPlugin& plugin)
    {
        if (!addScriptsToPythonPath(plugin))
            return;

        MStatus status = MGlobal::executeCommand(kMenuProcs);
        if (status)
            status = plugin.registerUI("gsCreateMenu", "gsDeleteMenu");
        if (!status)
            MGlobal::displayWarning("Gaussian Splatting: could not create the menu.");
    }
}



MStatus initializePlugin(MObject obj)
{
	MFnPlugin plugin(obj, "Haragos", "1.0", "Any");
    MStatus status;
    const MString myClassification("drawdb/subscene/GaussianSplattingLocator");
    status = plugin.registerNode(
        "GaussianSplattingLocator",               // name used in Maya (createNode myLocator)
        GaussianSplattingLocator::id,             // unique type ID
        GaussianSplattingLocator::creator,        // function pointer that creates an instance
        GaussianSplattingLocator::initialize,     // initialization (attributes, etc.)
        MPxNode::kLocatorNode,      // tells Maya it's a locator
        &myClassification
    );
    status.perror("registerNode"); // This will print an error if registration fails

    status.perror("REWGregisterNode"); // This will print an error if registration fails

    status = MHWRender::MDrawRegistry::registerSubSceneOverrideCreator(
        "drawdb/subscene/GaussianSplattingLocator",
        "GaussianSplattingSubSceneOverride",
        GaussianSplattingSubSceneOverride::creator);

    status = plugin.registerCommand(
        GS::Mesh::SplatToMeshCommand::kName,
        GS::Mesh::SplatToMeshCommand::creator,
        GS::Mesh::SplatToMeshCommand::newSyntax);
    status.perror("registerCommand gsSplatToMesh");

    // The UI is optional: a missing or broken script must not fail the plug-in load.
    registerMenu(plugin);

	return MS::kSuccess;
}


MStatus uninitializePlugin(MObject obj)
{
	MFnPlugin plugin(obj);
    plugin.deregisterCommand(GS::Mesh::SplatToMeshCommand::kName);
    plugin.deregisterNode(GaussianSplattingLocator::id);

    MHWRender::MDrawRegistry::deregisterSubSceneOverrideCreator(
        "drawdb/subscene/GaussianSplattingLocator",
        "GaussianSplattingSubSceneOverride");

	return MS::kSuccess;
}