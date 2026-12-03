#pragma once

#include <maya/MHWGeometry.h>

#include <memory>
#include <vector>

#include "../Data.h"

namespace GS
{
    // Owns the GPU buffers of the splat render item.
    // The override feeds it CPU-side data and never touches MVertexBuffer directly.
    class SplatBufferManager
    {
    public:
        SplatBufferManager();
        ~SplatBufferManager() = default;

        SplatBufferManager(const SplatBufferManager&) = delete;
        SplatBufferManager& operator=(const SplatBufferManager&) = delete;

        // Takes the vertex streams the shader asks for (MShaderInstance::
        // requiredVertexBuffers), so every buffer carries exactly the
        // descriptor Maya binds against. An empty list selects the built-in
        // layout that mirrors GaussianSplat.ogsfx. Drops the current vertices.
        void setLayout(const MHWRender::MVertexBufferDescriptorList& required);

        // Uploads the camera independent splat streams. Only has to run when
        // the splat data or the splat size changes, never on camera movement.
        bool uploadVertices(const std::vector<SplatVertex>& vertices);

        // Expands a back-to-front quad order into triangle indices, writing
        // directly into the mapped GPU buffer.
        bool uploadQuadIndices(const std::vector<unsigned int>& quadOrder);

        // True when every stream plus the index buffer holds drawable data.
        bool isRenderable() const;

        bool hasVertices() const;
        bool hasIndices() const;

        unsigned int vertexCount() const { return m_vertexCount; }
        unsigned int indexCount() const { return m_indexCount; }

        // Collects the vertex streams for MPxSubSceneOverride::setGeometryForRenderItem.
        bool fillVertexBufferArray(MHWRender::MVertexBufferArray& buffers) const;

        MHWRender::MIndexBuffer* indexBuffer() const { return m_indexBuffer.get(); }

        void releaseVertices();
        void releaseIndices();
        void releaseAll();

    private:
        // Which SplatVertex field feeds a stream. NORMAL, TANGENT and
        // TEXCOORD1-3 are used as raw float channels, they do not carry a
        // normal, a tangent or texture coordinates.
        enum class Stream
        {
            Center,     // POSITION
            CovA,       // NORMAL
            CovB,       // TANGENT
            Corner,     // TEXCOORD0
            Color,      // COLOR0
            Sh1Basis0,  // TEXCOORD1
            Sh1Basis1,  // TEXCOORD2
            Sh1Basis2,  // TEXCOORD3
            Unknown     // Not produced here, uploaded as zeros.
        };

        struct StreamBuffer
        {
            Stream stream;
            MHWRender::MVertexBufferDescriptor descriptor;
            std::unique_ptr<MHWRender::MVertexBuffer> buffer;
        };

        static void useDefaultLayout(std::vector<StreamBuffer>& streams);

        std::vector<StreamBuffer> m_streams;
        std::unique_ptr<MHWRender::MIndexBuffer>  m_indexBuffer;

        unsigned int m_vertexCount;
        unsigned int m_indexCount;
    };
}
