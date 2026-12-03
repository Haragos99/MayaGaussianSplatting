#include "SplatPointBuffers.h"

#include <algorithm>

namespace GS
{
    SplatPointBuffers::SplatPointBuffers()
        : m_pointCount(0)
    {
    }


    void SplatPointBuffers::begin(std::size_t expectedCount)
    {
        release();

        m_positions.clear();
        m_colors.clear();
        m_positions.reserve(expectedCount * 3);
        m_colors.reserve(expectedCount * 4);
    }


    void SplatPointBuffers::add(const GaussianSplat& splat)
    {
        m_positions.push_back(static_cast<float>(splat.center.x));
        m_positions.push_back(static_cast<float>(splat.center.y));
        m_positions.push_back(static_cast<float>(splat.center.z));

        // Opaque, like particle points: a faint splat still shows where it is.
        m_colors.push_back(splat.color.r);
        m_colors.push_back(splat.color.g);
        m_colors.push_back(splat.color.b);
        m_colors.push_back(1.0f);
    }


    bool SplatPointBuffers::upload()
    {
        const unsigned int pointCount = static_cast<unsigned int>(m_positions.size() / 3);

        if (pointCount == 0)
        {
            release();
            return false;
        }

        const MHWRender::MVertexBufferDescriptor positionDesc(
            "", MHWRender::MGeometry::kPosition, MHWRender::MGeometry::kFloat, 3);

        const MHWRender::MVertexBufferDescriptor colorDesc(
            "", MHWRender::MGeometry::kColor, MHWRender::MGeometry::kFloat, 4);

        m_positionBuffer = std::make_unique<MHWRender::MVertexBuffer>(positionDesc);
        m_colorBuffer = std::make_unique<MHWRender::MVertexBuffer>(colorDesc);
        m_indexBuffer = std::make_unique<MHWRender::MIndexBuffer>(MHWRender::MGeometry::kUnsignedInt32);

        float* positions = static_cast<float*>(m_positionBuffer->acquire(pointCount, true));
        float* colors = static_cast<float*>(m_colorBuffer->acquire(pointCount, true));
        unsigned int* indices = static_cast<unsigned int*>(m_indexBuffer->acquire(pointCount, true));

        if (!positions || !colors || !indices)
        {
            release();
            return false;
        }

        std::copy(m_positions.begin(), m_positions.end(), positions);
        std::copy(m_colors.begin(), m_colors.end(), colors);

        for (unsigned int i = 0; i < pointCount; ++i)
        {
            indices[i] = i;
        }

        m_positionBuffer->commit(positions);
        m_colorBuffer->commit(colors);
        m_indexBuffer->commit(indices);

        m_pointCount = pointCount;

        // The GPU holds the data now.
        std::vector<float>().swap(m_positions);
        std::vector<float>().swap(m_colors);

        return true;
    }


    bool SplatPointBuffers::isRenderable() const
    {
        return m_positionBuffer && m_colorBuffer && m_indexBuffer && m_pointCount > 0;
    }


    bool SplatPointBuffers::fillVertexBufferArray(MHWRender::MVertexBufferArray& buffers) const
    {
        if (!isRenderable())
        {
            return false;
        }

        buffers.addBuffer("pointPositions", m_positionBuffer.get());
        buffers.addBuffer("pointColors", m_colorBuffer.get());

        return true;
    }


    void SplatPointBuffers::release()
    {
        m_positionBuffer.reset();
        m_colorBuffer.reset();
        m_indexBuffer.reset();
        m_pointCount = 0;
    }
}
