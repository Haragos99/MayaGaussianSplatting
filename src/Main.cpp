#include <maya/MFnPlugin.h>
#include <maya/MDrawRegistry.h>
#include <maya/MDGMessage.h>
#include <maya/MGlobal.h>
#include "GaussianSplattingNode.h"
#include "GaussianSplattingDrawerOverrider.h"
#include "Data.h"
#include "meshconverter/SplatToMeshCommand.h"
#include "AETemplate.h"


namespace
{
    // Gives new splat nodes gaussianSplat# / gaussianSplatShape# names.
    MCallbackId g_nameNewNodeCallback = 0;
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

    g_nameNewNodeCallback = MDGMessage::addNodeAddedCallback(
        GaussianSplattingLocator::nameNewNode, "GaussianSplattingLocator", nullptr, &status);
    status.perror("addNodeAddedCallback");

    // Attribute Editor template (file browser filtered to .ply). Rebuild any
    // template the Attribute Editor cached before this load.
    status = MGlobal::executeCommand(MString(kGaussianSplatAETemplate), false, false);
    if (!status)
    {
        status.perror("Attribute Editor template");
    }

    if (MGlobal::mayaState() == MGlobal::kInteractive)
    {
        MGlobal::executeCommandOnIdle("refreshEditorTemplates");
    }

    status = MHWRender::MDrawRegistry::registerSubSceneOverrideCreator(
        "drawdb/subscene/GaussianSplattingLocator",
        "GaussianSplattingSubSceneOverride",
        GaussianSplattingSubSceneOverride::creator);

    status = plugin.registerCommand(
        GS::Mesh::SplatToMeshCommand::kName,
        GS::Mesh::SplatToMeshCommand::creator,
        GS::Mesh::SplatToMeshCommand::newSyntax);
    status.perror("registerCommand gsSplatToMesh");

	return MS::kSuccess;
}


MStatus uninitializePlugin(MObject obj)
{
	MFnPlugin plugin(obj);

    if (g_nameNewNodeCallback != 0)
    {
        MMessage::removeCallback(g_nameNewNodeCallback);
        g_nameNewNodeCallback = 0;
    }

    plugin.deregisterCommand(GS::Mesh::SplatToMeshCommand::kName);
    plugin.deregisterNode(GaussianSplattingLocator::id);

    MHWRender::MDrawRegistry::deregisterSubSceneOverrideCreator(
        "drawdb/subscene/GaussianSplattingLocator",
        "GaussianSplattingSubSceneOverride");

	return MS::kSuccess;
}