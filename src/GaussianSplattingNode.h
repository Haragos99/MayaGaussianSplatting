#pragma once
#include <maya/MPxLocatorNode.h>
#include "Data.h"
#include <maya/MGlobal.h>
#include "scene/SplatDataSource.h"

// MyLocator node is drawn using MyLocatorDrawOverride
// It manages the loading and storage of splat data from a specified file. 
// The node provides attributes for splat size, file path, and options to enable bounding box and splat info display. 
// It also handles connections and updates to ensure the splat data is synchronized with the specified file.
class GaussianSplattingLocator : public MPxLocatorNode
{
public:
    GaussianSplattingLocator();
    static MTypeId id;
    static MObject locatorMsgAttr;
    static void* creator() { return new GaussianSplattingLocator(); }
    static MStatus initialize();

    // MDGMessage node added callback: renames a node created with Maya's
    // default names (transform1 / GaussianSplattingLocator1) to
    // gaussianSplat1 / gaussianSplatShape1. Names given explicitly, and
    // nodes read from a file, are left alone.
    static void nameNewNode(MObject& node, void* clientData);
    MStatus connectionMade(const MPlug& plug, const MPlug& otherPlug, bool asSrc) override;
    MStatus compute(const MPlug& plug, MDataBlock& dataBlock);
    MStatus setDependentsDirty(const MPlug& plug, MPlugArray& affectedPlugs);
    static MObject aSplatSize;
	static MObject aFileName;
    static MObject outputAttr;
	static MObject aEnableBoundingBox;
    static MObject aEnbelSplatinfo;
    static MObject aViewDependentColor;
    static MObject aWireframeAsPoints;
    static MObject aPointSize;
    bool isBounded() const override { return true; }

    // Bounds of the loaded splats, so Frame Selected (F), viewFit and
    // culling see the real extent instead of an infinite box.
    MBoundingBox boundingBox() const override;

    // Reloads the file when the path attribute changed. Returns the data version.
    unsigned int syncSplatData();

    bool needsReload() const { return m_fileDirty; }

    unsigned int dataVersion() const { return m_data.version(); }

    const std::vector<GS::GaussianSplat>& splats() const { return m_data.splats(); }

    const MBoundingBox& splatBounds() const { return m_data.bounds(); }

private:

    GS::SplatDataSource m_data;
    bool m_fileDirty;
};
