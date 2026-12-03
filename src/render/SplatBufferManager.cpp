#include "SplatBufferManager.h"

#include <maya/MGlobal.h>

#include <algorithm>
#include <cctype>
#include <string>

namespace GS
{
    namespace
    {
        // Trailing number of a semantic such as "TEXCOORD2", or -1.
        int trailingIndex(const MString& text)
        {
            const std::string value = text.asChar();

            std::size_t start = value.size();
            while (start > 0 && std::isdigit(static_cast<unsigned char>(value[start - 1])))
            {
                --start;
            }

            return start < value.size() ? std::stoi(value.substr(start)) : -1;
        }
    }

    SplatBufferManager::SplatBufferManager()
        : m_vertexCount(0)
        , m_indexCount(0)
    {
        useDefaultLayout(m_streams);
    }


    void SplatBufferManager::useDefaultLayout(std::vector<StreamBuffer>& streams)
    {
        using MHWRender::MGeometry;
        using MHWRender::MVertexBufferDescriptor;

        streams.clear();
        streams.push_back({ Stream::Center, MVertexBufferDescriptor("", MGeometry::kPosition, MGeometry::kFloat, 3), nullptr });
        streams.push_back({ Stream::CovA, MVertexBufferDescriptor("", MGeometry::kNormal, MGeometry::kFloat, 3), nullptr });
        streams.push_back({ Stream::CovB, MVertexBufferDescriptor("", MGeometry::kTangent, MGeometry::kFloat, 3), nullptr });
        streams.push_back({ Stream::Corner, MVertexBufferDescriptor("", MGeometry::kTexture, "TEXCOORD0", MGeometry::kFloat, 2), nullptr });
        streams.push_back({ Stream::Color, MVertexBufferDescriptor("", MGeometry::kColor, MGeometry::kFloat, 4), nullptr });
        streams.push_back({ Stream::Sh1Basis0, MVertexBufferDescriptor("", MGeometry::kTexture, "TEXCOORD1", MGeometry::kFloat, 3), nullptr });
        streams.push_back({ Stream::Sh1Basis1, MVertexBufferDescriptor("", MGeometry::kTexture, "TEXCOORD2", MGeometry::kFloat, 3), nullptr });
        streams.push_back({ Stream::Sh1Basis2, MVertexBufferDescriptor("", MGeometry::kTexture, "TEXCOORD3", MGeometry::kFloat, 3), nullptr });
    }


    void SplatBufferManager::setLayout(const MHWRender::MVertexBufferDescriptorList& required)
    {
        releaseVertices();

        if (required.length() == 0)
        {
            useDefaultLayout(m_streams);
            return;
        }

        m_streams.clear();

        int textureOrdinal = 0;

        for (int i = 0; i < required.length(); ++i)
        {
            MHWRender::MVertexBufferDescriptor descriptor;
            if (!required.getDescriptor(i, descriptor))
            {
                continue;
            }

            Stream stream = Stream::Unknown;

            switch (descriptor.semantic())
            {
            case MHWRender::MGeometry::kPosition: stream = Stream::Center; break;
            case MHWRender::MGeometry::kNormal:   stream = Stream::CovA;   break;
            case MHWRender::MGeometry::kTangent:  stream = Stream::CovB;   break;
            case MHWRender::MGeometry::kColor:    stream = Stream::Color;  break;
            case MHWRender::MGeometry::kTexture:
            {
                // TEXCOORDn picks the channel; without a number, fall back to
                // the order the shader declares them in.
                int index = trailingIndex(descriptor.semanticName());
                if (index < 0)
                {
                    index = textureOrdinal;
                }
                ++textureOrdinal;

                static constexpr Stream kTextureStreams[] =
                    { Stream::Corner, Stream::Sh1Basis0, Stream::Sh1Basis1, Stream::Sh1Basis2 };

                if (index < static_cast<int>(std::size(kTextureStreams)))
                {
                    stream = kTextureStreams[index];
                }
                break;
            }
            default:
                break;
            }

            if (stream == Stream::Unknown)
            {
                MGlobal::displayWarning(
                    "GaussianSplat.ogsfx requires an unexpected vertex stream (semantic " +
                    descriptor.semanticName() + "), it will be filled with zeros.");
            }

            m_streams.push_back({ stream, descriptor, nullptr });
        }
    }


    bool SplatBufferManager::uploadVertices(const std::vector<SplatVertex>& vertices)
    {
        releaseVertices();

        const unsigned int vertexCount = static_cast<unsigned int>(vertices.size());

        if (vertexCount == 0 || m_streams.empty())
        {
            return false;
        }

        for (StreamBuffer& streamBuffer : m_streams)
        {
            streamBuffer.buffer = std::make_unique<MHWRender::MVertexBuffer>(streamBuffer.descriptor);

            const unsigned int dimension = static_cast<unsigned int>(std::max(0, streamBuffer.descriptor.dimension()));

            float* destination = static_cast<float*>(streamBuffer.buffer->acquire(vertexCount, true));

            if (!destination || dimension == 0)
            {
                releaseVertices();
                return false;
            }

            for (unsigned int i = 0; i < vertexCount; ++i)
            {
                const SplatVertex& vertex = vertices[i];

                const float* source = nullptr;
                unsigned int sourceCount = 0;

                switch (streamBuffer.stream)
                {
                case Stream::Center:    source = vertex.center;  sourceCount = 3; break;
                case Stream::CovA:      source = vertex.covA;    sourceCount = 3; break;
                case Stream::CovB:      source = vertex.covB;    sourceCount = 3; break;
                case Stream::Corner:    source = vertex.corner;  sourceCount = 2; break;
                case Stream::Color:     source = vertex.color;   sourceCount = 4; break;
                case Stream::Sh1Basis0: source = vertex.sh1[0];  sourceCount = 3; break;
                case Stream::Sh1Basis1: source = vertex.sh1[1];  sourceCount = 3; break;
                case Stream::Sh1Basis2: source = vertex.sh1[2];  sourceCount = 3; break;
                case Stream::Unknown:   break;
                }

                float* target = destination + static_cast<std::size_t>(i) * dimension;

                for (unsigned int component = 0; component < dimension; ++component)
                {
                    target[component] = component < sourceCount ? source[component] : 0.0f;
                }
            }

            streamBuffer.buffer->commit(destination);
        }

        m_vertexCount = vertexCount;

        return true;
    }


    bool SplatBufferManager::uploadQuadIndices(const std::vector<unsigned int>& quadOrder)
    {
        releaseIndices();

        const unsigned int quadCount = static_cast<unsigned int>(quadOrder.size());

        if (quadCount == 0)
        {
            return false;
        }

        const unsigned int indexCount = quadCount * kIndicesPerSplatQuad;

        m_indexBuffer = std::make_unique<MHWRender::MIndexBuffer>(MHWRender::MGeometry::kUnsignedInt32);

        unsigned int* destination = static_cast<unsigned int*>(m_indexBuffer->acquire(indexCount, true));

        if (!destination)
        {
            releaseIndices();
            return false;
        }

        for (unsigned int i = 0; i < quadCount; ++i)
        {
            const unsigned int base = quadOrder[i] * kVerticesPerSplatQuad;
            unsigned int* triangles = destination + i * kIndicesPerSplatQuad;

            triangles[0] = base + 0;
            triangles[1] = base + 1;
            triangles[2] = base + 2;

            triangles[3] = base + 0;
            triangles[4] = base + 2;
            triangles[5] = base + 3;
        }

        m_indexBuffer->commit(destination);

        m_indexCount = indexCount;

        return true;
    }


    bool SplatBufferManager::hasVertices() const
    {
        if (m_vertexCount == 0 || m_streams.empty())
        {
            return false;
        }

        return std::all_of(m_streams.begin(), m_streams.end(),
            [](const StreamBuffer& streamBuffer) { return streamBuffer.buffer != nullptr; });
    }


    bool SplatBufferManager::hasIndices() const
    {
        return m_indexBuffer && m_indexCount > 0;
    }


    bool SplatBufferManager::isRenderable() const
    {
        return hasVertices() && hasIndices();
    }


    bool SplatBufferManager::fillVertexBufferArray(
        MHWRender::MVertexBufferArray& buffers) const
    {
        if (!hasVertices())
        {
            return false;
        }

        for (std::size_t i = 0; i < m_streams.size(); ++i)
        {
            MString name("splatStream");
            name += static_cast<unsigned int>(i);

            buffers.addBuffer(name, m_streams[i].buffer.get());
        }

        return true;
    }


    void SplatBufferManager::releaseVertices()
    {
        for (StreamBuffer& streamBuffer : m_streams)
        {
            streamBuffer.buffer.reset();
        }

        m_vertexCount = 0;
    }


    void SplatBufferManager::releaseIndices()
    {
        m_indexBuffer.reset();
        m_indexCount = 0;
    }


    void SplatBufferManager::releaseAll()
    {
        releaseVertices();
        releaseIndices();
    }
}
