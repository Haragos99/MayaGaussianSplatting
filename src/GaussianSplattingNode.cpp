#include <maya/MFnDagNode.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFileIO.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MPlug.h>
#include <maya/MViewport2Renderer.h>
#include "GaussianSplattingNode.h"

#include <string>

MTypeId GaussianSplattingLocator::id(0x7802aaaa);
MObject GaussianSplattingLocator::locatorMsgAttr;
MObject GaussianSplattingLocator::aSplatSize;
MObject GaussianSplattingLocator::outputAttr;
MObject GaussianSplattingLocator::aFileName;
MObject GaussianSplattingLocator::aEnableBoundingBox;
MObject GaussianSplattingLocator::aEnbelSplatinfo;
MObject GaussianSplattingLocator::aViewDependentColor;
MObject GaussianSplattingLocator::aWireframeAsPoints;
MObject GaussianSplattingLocator::aPointSize;

GaussianSplattingLocator::GaussianSplattingLocator()
    : m_fileDirty(true)
{
}


MStatus GaussianSplattingLocator::connectionMade(const MPlug& plug, const MPlug& otherPlug, bool asSrc)
{
    // Check if the connection is made to the locatorMsgAttr
    if (plug == locatorMsgAttr || otherPlug == locatorMsgAttr) {
        MGlobal::displayInfo("Connection made to locatorMsgAttr.");
    }
    return MPxLocatorNode::connectionMade(plug, otherPlug, asSrc);
}

namespace
{
    // True for prefix followed by nothing but digits, e.g. "transform12".
    bool isDefaultName(const MString& name, const char* prefix)
    {
        const std::string text = name.asChar();
        const std::string start = prefix;

        if (text.compare(0, start.size(), start) != 0)
        {
            return false;
        }

        return text.find_first_not_of("0123456789", start.size()) == std::string::npos;
    }
}

void GaussianSplattingLocator::nameNewNode(MObject& node, void* /*clientData*/)
{
    // A scene being opened, imported or referenced names its own nodes, and
    // its later commands refer to them by those names.
    if (MFileIO::isReadingFile())
    {
        return;
    }

    MFnDagNode shape(node);

    if (!isDefaultName(shape.name(), "GaussianSplattingLocator") || shape.parentCount() != 1)
    {
        return;
    }

    MFnDagNode transform(shape.parent(0));

    if (!isDefaultName(transform.name(), "transform"))
    {
        return;
    }

    // "#" lets Maya pick the next free number.
    const MString transformName = transform.setName("gaussianSplat#");

    MString number = transformName.substring(
        static_cast<int>(std::string("gaussianSplat").size()),
        static_cast<int>(transformName.length()) - 1);

    shape.setName("gaussianSplatShape" + number);
}

MStatus GaussianSplattingLocator::initialize()
{
    MFnNumericAttribute  typedAttr;

    aSplatSize = typedAttr.create("splatSize", "splatSize", MFnNumericData::kFloat, 1.0);
    typedAttr.setMin(0.1f);     // slider min
    typedAttr.setMax(2.0f);    // slider max
    typedAttr.setKeyable(true);
    typedAttr.setStorable(true);
    typedAttr.setReadable(true);
    typedAttr.setWritable(true);
    addAttribute(aSplatSize);



    MFnNumericAttribute nAttr;

    aEnableBoundingBox = nAttr.create(
        "enableBoundingBox",
        "ef",
        MFnNumericData::kBoolean,
        true
    );

    nAttr.setKeyable(true);
    nAttr.setStorable(true);
    addAttribute(aEnableBoundingBox);


    aEnbelSplatinfo = nAttr.create(
        "enableInfo", "ei",
        MFnNumericData::kBoolean, true
    );
    nAttr.setKeyable(true);
    nAttr.setStorable(true);
    addAttribute(aEnbelSplatinfo);

    // Degree 1 spherical harmonics: color changes with the viewing angle.
    // Has no effect on files without f_rest data.
    aViewDependentColor = nAttr.create(
        "viewDependentColor", "vdc",
        MFnNumericData::kBoolean, true
    );
    nAttr.setKeyable(true);
    nAttr.setStorable(true);
    addAttribute(aViewDependentColor);

    // In wireframe display (4), draw a point per splat, like particles,
    // instead of the splats themselves.
    aWireframeAsPoints = nAttr.create(
        "wireframeAsPoints", "wap",
        MFnNumericData::kBoolean, true
    );
    nAttr.setKeyable(true);
    nAttr.setStorable(true);
    addAttribute(aWireframeAsPoints);

    // Screen size of those points in pixels, as particles' pointSize.
    aPointSize = nAttr.create(
        "pointSize", "psz",
        MFnNumericData::kFloat, 2.0
    );
    nAttr.setMin(1.0);
    nAttr.setSoftMax(10.0);
    nAttr.setKeyable(true);
    nAttr.setStorable(true);
    addAttribute(aPointSize);

    MFnTypedAttribute tAttr;

    aFileName = tAttr.create(
        "fileName",
        "fn",
        MFnData::kString
    );


    tAttr.setStorable(true);
    tAttr.setWritable(true);
    tAttr.setReadable(true);
    tAttr.setKeyable(true);
    tAttr.setUsedAsFilename(true);

    addAttribute(aFileName);

    outputAttr = typedAttr.create(
        "output",
        "out",
        MFnNumericData::kFloat,
        0.0
    );

    typedAttr.setWritable(false);
    typedAttr.setReadable(true);

    addAttribute(outputAttr);

    // Filename change -> output becomes dirty
    attributeAffects(aFileName, outputAttr);


    return MS::kSuccess;
}

MBoundingBox GaussianSplattingLocator::boundingBox() const
{
    // Maya can ask for the bounds before the viewport has drawn the node
    // (framing a freshly loaded file), so load the file here if needed.
    const_cast<GaussianSplattingLocator*>(this)->syncSplatData();

    const MBoundingBox& bounds = m_data.bounds();

    if (bounds.width() <= 0.0 && bounds.height() <= 0.0 && bounds.depth() <= 0.0)
    {
        // Nothing loaded: a small box at the origin keeps the node frameable.
        return MBoundingBox(MPoint(-0.5, -0.5, -0.5), MPoint(0.5, 0.5, 0.5));
    }

    return bounds;
}


unsigned int GaussianSplattingLocator::syncSplatData()
{
    if (m_fileDirty)
    {
        m_fileDirty = false;

        const MPlug filePlug(thisMObject(), aFileName);

        m_data.loadFromFile(filePlug.asString());
    }

    return m_data.version();
}


MStatus GaussianSplattingLocator::compute(const MPlug& plug, MDataBlock& dataBlock)
{
    if (plug == outputAttr)
    {
        MString fileName =
            dataBlock.inputValue(aFileName).asString();

        MDataHandle outputHandle =
            dataBlock.outputValue(outputAttr);

        outputHandle.setClean();

        return MS::kSuccess;
    }

    return MS::kUnknownParameter;
}


MStatus GaussianSplattingLocator::setDependentsDirty(const MPlug& plug, MPlugArray& affectedPlugs)
{
    if (plug == aFileName)
    {
        m_fileDirty = true;

        // Forces the sub-scene override to run update() and rebuild its buffers.
        MHWRender::MRenderer::setGeometryDrawDirty(thisMObject(), true);
    }
    else if (plug == aViewDependentColor ||
             plug == aWireframeAsPoints ||
             plug == aPointSize ||
             plug == aEnableBoundingBox ||
             plug == aEnbelSplatinfo)
    {
        // Only shader parameters or draw modes change, the buffers stay valid.
        MHWRender::MRenderer::setGeometryDrawDirty(thisMObject(), false);
    }

    return MPxLocatorNode::setDependentsDirty(plug, affectedPlugs);
}