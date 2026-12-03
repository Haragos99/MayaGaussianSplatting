#include "GaussianSplattingDrawerOverrider.h"
#include <maya/MFnTypedAttribute.h>
#include <maya/MFnNumericAttribute.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include "GaussianSplatPlyLoader.h"
#include <maya/MQuaternion.h>
#include <maya/MPointArray.h>
#include "SplatCalculator.h"
#include "ProjectPaths.h"

const MString GaussianSplattingSubSceneOverride::kRenderItemName("gaussianSplatRenderItem");
const MString GaussianSplattingSubSceneOverride::kPointItemName("gaussianSplatPointItem");

GaussianSplattingSubSceneOverride::GaussianSplattingSubSceneOverride(const MObject& obj)
    : MPxSubSceneOverride(obj)
{
    initialize(obj);
}

void GaussianSplattingSubSceneOverride::initialize(const MObject& obj)
{
    m_node = nullptr;
    m_nodeObj = obj;
    m_dirty = true;
    m_geometryDirty = true;
    m_shaderDirty = true;
    m_uiDirty = true;
    m_vertexBufferDirty = true;
    m_indexBufferDirty = true;
    sliderDirty = true;
    m_lastFrame = std::chrono::high_resolution_clock::now();
    m_fps = 0.0;
    m_locator = nullptr;
    m_dataVersion = 0;
    m_splatSize = 1.0f;
    m_viewDependent = true;
    m_wireframeAsPoints = true;
    m_pointSize = 2.0f;
    m_selected = false;
    m_drawnBoundingBox = false;
    m_drawnInfo = false;
    m_pointShader = nullptr;
    m_pointSelectedShader = nullptr;
    m_splatShader = nullptr;

    MStatus status;
    MFnDagNode dagNode(obj, &status);
    if (status)
    {
        dagNode.getPath(m_dagPath);
    }
    MFnDependencyNode fnNode(obj);
    m_locator = dynamic_cast<GaussianSplattingLocator*>(fnNode.userNode());
    if (!m_locator)
    {
		MGlobal::displayError("Failed to get GaussianSplattingLocator node from MObject.");
    }
}

const std::vector<GS::GaussianSplat>& GaussianSplattingSubSceneOverride::splats() const
{
    static const std::vector<GS::GaussianSplat> kNoSplats;

    return m_locator ? m_locator->splats() : kNoSplats;
}

void GaussianSplattingSubSceneOverride::discardCachedGeometry()
{
    m_buffers.releaseAll();
    m_points.release();
    m_camera.invalidate();
    m_sorter.clear();
    m_boundingBox.clear();

    m_vertexBufferDirty = true;
    m_indexBufferDirty = true;
    m_uiDirty = true;
}

float GaussianSplattingSubSceneOverride::getSpaltSize() const
{
    MPlug plug(m_nodeObj, GaussianSplattingLocator::aSplatSize);

    return plug.asFloat();
}

bool  GaussianSplattingSubSceneOverride::isBoundingBoxActive() const
{
    MPlug plug(m_nodeObj, GaussianSplattingLocator::aEnableBoundingBox);
	return plug.asBool();
}

bool  GaussianSplattingSubSceneOverride::isSpaltInfoActive() const
{
    MPlug plug(m_nodeObj, GaussianSplattingLocator::aEnbelSplatinfo);
    return plug.asBool();
}

bool GaussianSplattingSubSceneOverride::isViewDependentColorActive() const
{
    MPlug plug(m_nodeObj, GaussianSplattingLocator::aViewDependentColor);
    return plug.asBool();
}

bool GaussianSplattingSubSceneOverride::isWireframeAsPointsActive() const
{
    MPlug plug(m_nodeObj, GaussianSplattingLocator::aWireframeAsPoints);
    return plug.asBool();
}

float GaussianSplattingSubSceneOverride::getPointSize() const
{
    MPlug plug(m_nodeObj, GaussianSplattingLocator::aPointSize);
    return std::max(1.0f, plug.asFloat());
}

bool GaussianSplattingSubSceneOverride::isSelected() const
{
    if (!m_dagPath.isValid())
    {
        return false;
    }

    const MHWRender::DisplayStatus status = MHWRender::MGeometryUtilities::displayStatus(m_dagPath);

    return status == MHWRender::kActive || status == MHWRender::kLead;
}

GaussianSplattingSubSceneOverride::~GaussianSplattingSubSceneOverride()
{
    releaseShader();
    releasePointShaders();

    m_buffers.releaseAll();
    m_points.release();
}

MHWRender::DrawAPI GaussianSplattingSubSceneOverride::supportedDrawAPIs() const
{
    return MHWRender::kOpenGLCoreProfile | MHWRender::kDirectX11;
}

bool GaussianSplattingSubSceneOverride::requiresUpdate(
    const MHWRender::MSubSceneContainer& container,
    const MHWRender::MFrameContext& frameContext) const
{
    GS::CameraState camera;

    const bool cameraNeedsResort =
        GS::ViewportCamera::readActive(camera) &&
        m_camera.needsResort(camera);

    return
        container.count() == 0 ||
        m_splatSize != getSpaltSize()||
        m_viewDependent != isViewDependentColorActive() ||
        m_wireframeAsPoints != isWireframeAsPointsActive() ||
        m_pointSize != getPointSize() ||
        m_selected != isSelected() ||
        m_dirty ||
        m_vertexBufferDirty ||
        m_indexBufferDirty ||
        m_shaderDirty ||
        cameraNeedsResort ||
        sliderDirty ||
        !m_locator ||
        m_locator->needsReload() ||
        m_locator->dataVersion() != m_dataVersion ||
        !m_buffers.isRenderable();
}

void GaussianSplattingSubSceneOverride::update(
    MHWRender::MSubSceneContainer& container,
    const MHWRender::MFrameContext& frameContext)
{
    auto now = std::chrono::high_resolution_clock::now();

    double dt = std::chrono::duration<double>(now - m_lastFrame).count();

    m_fps = 1.0 / dt;

    sliderDirty = m_splatSize != getSpaltSize();


    m_splatSize = getSpaltSize();
	m_splatSize = std::max(0.1f, std::min(m_splatSize, 2.0f));

    // A new file path invalidates every cached buffer.
    if (m_locator)
    {
        const unsigned int dataVersion = m_locator->syncSplatData();

        if (dataVersion != m_dataVersion)
        {
            m_dataVersion = dataVersion;
            discardCachedGeometry();
        }
    }

    createOrUpdateRenderItem(container);

    MHWRender::MRenderItem* item = container.find(kRenderItemName);
    if (!item)
    {
        return;
    }

    if (!m_splatShader || m_shaderDirty)
    {
        createShader();
        item->setShader(m_splatShader);
    }

    applyShaderParameters();

    // Falls back to the CameraState defaults when no viewport camera is available.
    GS::CameraState camera;
    GS::ViewportCamera::readActive(camera);

    // The quads are camera independent now, so this only reacts to data changes.
    if (m_vertexBufferDirty ||
        sliderDirty ||
        !m_buffers.hasVertices())
    {
        buildVertexBuffers();

        // If vertices changed, the index buffer must also be rebuilt.
        m_indexBufferDirty = true;
    }
    
    // Rebuild only the sorted index buffer when the camera changed enough.
    if (m_indexBufferDirty ||
        !m_buffers.hasIndices() ||
        m_camera.needsResort(camera))
    {
        rebuildSortedIndexBufferOnly(camera);
    }

    bindGeometry(*item);

    item->enable(m_buffers.isRenderable());

    // With wireframeAsPoints the splats skip wireframe display, where the
    // point item takes over.
    m_wireframeAsPoints = isWireframeAsPointsActive();
    item->setDrawMode(m_wireframeAsPoints
        ? static_cast<MGeometry::DrawMode>(MGeometry::kShaded | MGeometry::kTextured | MGeometry::kBoundingBox)
        : MGeometry::kAll);

    updatePointItem(container);

    m_dirty = false;
    m_vertexBufferDirty = false;
    m_indexBufferDirty = false;
    m_shaderDirty = false;
    m_uiDirty = true;
    m_lastFrame = now;
}

bool GaussianSplattingSubSceneOverride::furtherUpdateRequired(
    const MHWRender::MFrameContext& frameContext)
{
    // Return true only if you are doing progressive/async loading.
    // Be careful: always returning true can hurt Maya interactivity.
    return false;
}

bool GaussianSplattingSubSceneOverride::hasUIDrawables() const
{
    return true;
}

bool GaussianSplattingSubSceneOverride::areUIDrawablesDirty() const
{
    // Toggling the overlays changes no render item, so update() does not run
    // for it: compare against what was last drawn instead.
    return
        m_uiDirty ||
        m_drawnBoundingBox != isBoundingBoxActive() ||
        m_drawnInfo != isSpaltInfoActive();
}

void GaussianSplattingSubSceneOverride::addUIDrawables(
    MHWRender::MUIDrawManager& drawManager,
    const MHWRender::MFrameContext& frameContext)
{
    m_drawnBoundingBox = isBoundingBoxActive();
    m_drawnInfo = isSpaltInfoActive();

    drawManager.beginDrawable();

    const bool hasBounds = m_boundingBox.width() > 0.0 || m_boundingBox.height() > 0.0 || m_boundingBox.depth() > 0.0;

    if (m_drawnInfo)
    {
        drawManager.setColor(MColor(1.0f, 0.8f, 0.1f, 1.0f));

        MString label;
        label += "Gaussian splats: ";
        label += static_cast<int>(splats().size());
        label += "   FPS: ";
        label += static_cast<int>(m_fps);

        // Just above the splats, so it stays in view whatever the scene's scale.
        const MPoint anchor = hasBounds
            ? MPoint(m_boundingBox.center().x, m_boundingBox.max().y, m_boundingBox.center().z)
            : MPoint(0.0, 0.0, 0.0);

        drawManager.text(anchor, label, MHWRender::MUIDrawManager::kCenter);
    }

    if (m_drawnBoundingBox && hasBounds)
    {
        drawManager.setColor(MColor(0.2f, 0.8f, 1.0f, 1.0f));

        // The 12 edges of the box, as segment pairs.
        const MPoint lo = m_boundingBox.min();
        const MPoint hi = m_boundingBox.max();
        const MPoint corners[8] =
        {
            MPoint(lo.x, lo.y, lo.z), MPoint(hi.x, lo.y, lo.z),
            MPoint(hi.x, hi.y, lo.z), MPoint(lo.x, hi.y, lo.z),
            MPoint(lo.x, lo.y, hi.z), MPoint(hi.x, lo.y, hi.z),
            MPoint(hi.x, hi.y, hi.z), MPoint(lo.x, hi.y, hi.z)
        };
        static constexpr int kEdges[12][2] =
        {
            { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 },
            { 4, 5 }, { 5, 6 }, { 6, 7 }, { 7, 4 },
            { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 }
        };

        MPointArray segments;
        for (const auto& edge : kEdges)
        {
            segments.append(corners[edge[0]]);
            segments.append(corners[edge[1]]);
        }

        drawManager.lineList(segments, false);
    }

    drawManager.endDrawable();

    m_uiDirty = false;
}

bool GaussianSplattingSubSceneOverride::enableUpdateForSelection() const
{
    return true;
}

bool GaussianSplattingSubSceneOverride::getSelectionPath(
    const MHWRender::MRenderItem& renderItem,
    MDagPath& dagPath) const
{
    if (!m_dagPath.isValid())
    {
        return false;
    }

    dagPath = m_dagPath;
    return true;
}

bool GaussianSplattingSubSceneOverride::getInstancedSelectionPath(
    const MHWRender::MRenderItem& renderItem,
    const MHWRender::MIntersection& intersection,
    MDagPath& dagPath) const
{
    if (!m_dagPath.isValid())
    {
        return false;
    }

    dagPath = m_dagPath;
    return true;
}

void GaussianSplattingSubSceneOverride::updateSelectionGranularity(
    const MDagPath& path,
    MHWRender::MSelectionContext& selectionContext)
{
    selectionContext.setSelectionLevel(MHWRender::MSelectionContext::kObject);
}

void GaussianSplattingSubSceneOverride::markDirty()
{
    m_dirty = true;
    m_geometryDirty = true;
    m_uiDirty = true;
}

void GaussianSplattingSubSceneOverride::createOrUpdateRenderItem(MHWRender::MSubSceneContainer& container)
{
    MRenderItem* item = container.find(kRenderItemName);

    if (!item)
    {
        item = MRenderItem::Create(
            kRenderItemName,
            MRenderItem::DecorationItem,
            MGeometry::kTriangles
        );

        if (!item)
        {
            return;
        }

        item->setDrawMode(MGeometry::kAll);
        item->enable(true);

        // If your Maya version supports these, they are useful for transparent splats.
        item->setTreatAsTransparent(true);
        item->castsShadows(false);
        item->receivesShadows(false);

        container.add(item);
    }
}

void GaussianSplattingSubSceneOverride::createShader()
{
    releaseShader();

    MRenderer* renderer = MRenderer::theRenderer();
    if (!renderer)
    {
        return;
    }

    const MShaderManager* shaderManager = renderer->getShaderManager();
    if (!shaderManager)
    {
        return;
    }

    auto api = renderer->drawAPI();
    if (api != MHWRender::kOpenGLCoreProfile)
    {
        MGlobal::displayError(
            "GaussianSplat.ogsfx requires "
            "Maya OpenGL Core Profile."
        );

        return;
    }

    const MString shaderPath = MString(GS_BUILD_SHADER_DIR) + "/" + GS_SHADER_FILE_NAME;
    if (!createEffectsTechnique(shaderManager, shaderPath))
    {
        return;
    }
   
    if (!createShaderInstance(shaderManager, shaderPath))
    {
		return;
    }
    MGlobal::displayInfo("Gaussian splat OGSFX shader loaded.");
    printShaderBufferInfo();

    // Build the vertex streams from the shader's own descriptors, so every
    // stream it declares (including the SH ones) is bound by semantic.
    MHWRender::MVertexBufferDescriptorList requiredBuffers;
    m_splatShader->requiredVertexBuffers(requiredBuffers);
    m_buffers.setLayout(requiredBuffers);
    m_vertexBufferDirty = true;
}

void GaussianSplattingSubSceneOverride::applyShaderParameters()
{
    m_viewDependent = isViewDependentColorActive();

    if (!m_splatShader)
    {
        return;
    }

    static bool warned = false;

    if (!m_splatShader->setParameter("gViewDependent", m_viewDependent ? 1.0f : 0.0f) && !warned)
    {
        warned = true;
        MGlobal::displayWarning("GaussianSplat.ogsfx has no gViewDependent parameter.");
    }
}


bool GaussianSplattingSubSceneOverride::createShaderInstance(const MShaderManager* shaderManager, const MString shaderPath)
{
    m_splatShader =shaderManager->getEffectsFileShader(shaderPath,"Main", nullptr,0, false);
    if (!m_splatShader)
    {
        MGlobal::displayError("getEffectsFileShader() returned null.");
        MGlobal::displayError(shaderManager->getLastError());
        MGlobal::displayError(shaderManager->getLastErrorSource(true, true, 10));

        return false;
    }

	return true;
}


bool GaussianSplattingSubSceneOverride::createEffectsTechnique(const MShaderManager* shaderManager, const MString shaderPath)
{
    MStringArray techniques;
    shaderManager->getEffectsTechniques(shaderPath, techniques, nullptr, 0, false);

    if (techniques.length() == 0)
    {
        MGlobal::displayError("Maya found no techniques in GaussianSplat.ogsfx.");
        MGlobal::displayError(shaderManager->getLastError());
        MGlobal::displayError(shaderManager->getLastErrorSource(true, true, 10));

        return false;
    };

    MGlobal::displayInfo("GaussianSplat.ogsfx techniques:");
    for (unsigned int i = 0; i < techniques.length(); ++i)
    {
        MGlobal::displayInfo("  " + techniques[i]);
    }
	return true;
}

void GaussianSplattingSubSceneOverride::printShaderBufferInfo()
{
   // The streams SplatBufferManager fills must match this list, otherwise the draw silently produces nothing.
    MHWRender::MVertexBufferDescriptorList requiredBuffers;
    if (m_splatShader->requiredVertexBuffers(requiredBuffers))
    {
        for (int i = 0; i < requiredBuffers.length(); ++i)
        {
            MHWRender::MVertexBufferDescriptor descriptor;

            if (!requiredBuffers.getDescriptor(i, descriptor))
            {
                continue;
            }

            MString line = "  stream: ";
            line += descriptor.name();
            line += " semantic ";
            line += descriptor.semanticName();
            line += " dimension ";
            line += descriptor.dimension();

            MGlobal::displayInfo(line);
        }
    }
}

void GaussianSplattingSubSceneOverride::releaseShader()
{
    if (!m_splatShader)
    {
        return;
    }

    MRenderer* renderer = MRenderer::theRenderer();
    if (renderer)
    {
        const MShaderManager* shaderManager = renderer->getShaderManager();
        if (shaderManager)
        {
            shaderManager->releaseShader(m_splatShader);
        }
    }

    m_splatShader = nullptr;
}

void GaussianSplattingSubSceneOverride::bindGeometry(
    MHWRender::MRenderItem& item)
{
    if (!m_buffers.isRenderable())
    {
        return;
    }

    MHWRender::MVertexBufferArray vertexBuffers;

    if (!m_buffers.fillVertexBufferArray(vertexBuffers))
    {
        return;
    }

    setGeometryForRenderItem(
        item,
        vertexBuffers,
        *m_buffers.indexBuffer(),
        &m_boundingBox
    );
}


GS::CameraState GaussianSplattingSubSceneOverride::objectSpaceCamera(const GS::CameraState& camera) const
{
    if (!m_dagPath.isValid())
    {
        return camera;
    }

    return GS::ViewportCamera::toSpace(camera, m_dagPath.inclusiveMatrixInverse());
}


void GaussianSplattingSubSceneOverride::rebuildSortedIndexBufferOnly(const GS::CameraState& camera)
{
    // The splat centers are cached in object space, so the camera is brought
    // into that space once instead of transforming every splat per frame.
    const GS::CameraState localCamera = objectSpaceCamera(camera);

    // Back-to-front order, required for correct alpha blending.
    const std::vector<unsigned int>& quadOrder = m_sorter.sortBackToFront(localCamera.forward);

    m_buffers.uploadQuadIndices(quadOrder);

    m_indexBufferDirty = false;

    m_camera.commit(camera);
}

void GaussianSplattingSubSceneOverride::buildVertexBuffers()
{
    const std::vector<GS::GaussianSplat>& splatList = splats();

    std::vector<GS::SplatVertex> vertices;

    vertices.reserve(splatList.size() * GS::kVerticesPerSplatQuad);

    m_boundingBox.clear();

    m_sorter.clear();
    m_sorter.reserve(splatList.size());

    m_points.begin(splatList.size());

    for (const GS::GaussianSplat& splat : splatList)
    {
        // Culled splats produce no quad, so they cost no sorting work either.
        if (SplatCalculator::buildSplatVertices(
                splat,
                vertices,
                m_splatSize,
                m_boundingBox)
        )
        {
            m_sorter.addCenter(splat.center);
            m_points.add(splat);
        }
    }

    m_buffers.uploadVertices(vertices);
    m_points.upload();

    m_vertexBufferDirty = false;
}


void GaussianSplattingSubSceneOverride::createPointShaders()
{
    releasePointShaders();

    MRenderer* renderer = MRenderer::theRenderer();
    const MShaderManager* shaderManager = renderer ? renderer->getShaderManager() : nullptr;
    if (!shaderManager)
    {
        return;
    }

    m_pointShader = shaderManager->getStockShader(MShaderManager::k3dCPVFatPointShader);
    m_pointSelectedShader = shaderManager->getStockShader(MShaderManager::k3dFatPointShader);

    if (!m_pointShader)
    {
        MGlobal::displayWarning("Gaussian splat: the stock point shader is unavailable, wireframe points are disabled.");
    }
}

void GaussianSplattingSubSceneOverride::releasePointShaders()
{
    MRenderer* renderer = MRenderer::theRenderer();
    const MShaderManager* shaderManager = renderer ? renderer->getShaderManager() : nullptr;

    for (MShaderInstance** shader : { &m_pointShader, &m_pointSelectedShader })
    {
        if (*shader && shaderManager)
        {
            shaderManager->releaseShader(*shader);
        }
        *shader = nullptr;
    }
}

void GaussianSplattingSubSceneOverride::updatePointItem(MHWRender::MSubSceneContainer& container)
{
    MRenderItem* points = container.find(kPointItemName);

    if (!points)
    {
        points = MRenderItem::Create(
            kPointItemName,
            MRenderItem::DecorationItem,
            MGeometry::kPoints
        );

        if (!points)
        {
            return;
        }

        points->setDrawMode(MGeometry::kWireframe);
        points->castsShadows(false);
        points->receivesShadows(false);

        container.add(points);
    }

    if (!m_pointShader)
    {
        createPointShaders();
    }

    m_pointSize = getPointSize();
    m_selected = isSelected();

    // Selected: one solid selection color, like selected particles.
    MShaderInstance* shader =
        (m_selected && m_pointSelectedShader) ? m_pointSelectedShader : m_pointShader;

    if (!shader || !m_points.isRenderable())
    {
        points->enable(false);
        return;
    }

    const float pointSize[2] = { m_pointSize, m_pointSize };
    shader->setParameter("pointSize", pointSize);

    if (shader == m_pointSelectedShader)
    {
        const MColor color = MHWRender::MGeometryUtilities::wireframeColor(m_dagPath);
        const float solidColor[4] = { color.r, color.g, color.b, 1.0f };
        shader->setParameter("solidColor", solidColor);
    }

    points->setShader(shader);

    MHWRender::MVertexBufferArray buffers;
    if (m_points.fillVertexBufferArray(buffers))
    {
        setGeometryForRenderItem(*points, buffers, *m_points.indexBuffer(), &m_boundingBox);
    }

    points->enable(m_wireframeAsPoints);
}
