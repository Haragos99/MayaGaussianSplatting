#pragma once

#include <maya/MHWGeometry.h>

#include <memory>
#include <vector>

#include "../Data.h"

namespace GS
{
    // GPU buffers of the wireframe "particle" render item: one point per
    // splat center, colored with the splat's view independent color. Drawn
    // with Maya's stock fat point shaders, which bind POSITION and COLOR.
    class SplatPointBuffers
    {
    public:
        SplatPointBuffers();
        ~SplatPointBuffers() = default;

        SplatPointBuffers(const SplatPointBuffers&) = delete;
        SplatPointBuffers& operator=(const SplatPointBuffers&) = delete;

        // Starts a new CPU side batch, then add() each splat, then upload().
        void begin(std::size_t expectedCount);
        void add(const GaussianSplat& splat);
        bool upload();

        bool isRenderable() const;

        // Collects the vertex streams for MPxSubSceneOverride::setGeometryForRenderItem.
        bool fillVertexBufferArray(MHWRender::MVertexBufferArray& buffers) const;

        MHWRender::MIndexBuffer* indexBuffer() const { return m_indexBuffer.get(); }

        void release();

    private:
        std::vector<float> m_positions;  // xyz per point, staging only.
        std::vector<float> m_colors;     // rgba per point, staging only.

        std::unique_ptr<MHWRender::MVertexBuffer> m_positionBuffer;  // POSITION
        std::unique_ptr<MHWRender::MVertexBuffer> m_colorBuffer;     // COLOR0
        std::unique_ptr<MHWRender::MIndexBuffer>  m_indexBuffer;

        unsigned int m_pointCount;
    };
}
