#include "StandardSplatDecoder.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "PlyElementReader.h"
#include "PlyHeaderParser.h"

namespace GS::Ply
{
    namespace
    {
        constexpr float kSphericalHarmonicsC0 = 0.28209479177387814f;

        float clamp01(float value)
        {
            return std::max(0.0f, std::min(1.0f, value));
        }

        float sigmoid(float value)
        {
            return 1.0f / (1.0f + std::exp(-value));
        }

        double getProperty(const Record& record, int propertyIndex, double fallback = 0.0)
        {
            if (propertyIndex < 0) 
            { 
                return fallback; 
            }

            const std::size_t index = static_cast<std::size_t>(propertyIndex);
            return index < record.size() ? record[index] : fallback;
        }

        // Property indices of the vertex element, resolved once per file
        // instead of once per splat. -1 marks a property the file lacks.
        struct VertexLayout
        {
            int positionXIndex, positionYIndex, positionZIndex;
            int opacityIndex;
            int scaleXIndex, scaleYIndex, scaleZIndex;
            int rotationWIndex, rotationXIndex, rotationYIndex, rotationZIndex;
            int sphericalRedIndex, sphericalGreenIndex, sphericalBlueIndex;
            int redIndex, greenIndex, blueIndex, alphaIndex;

            // f_rest_<channel * restPerChannel + basis>, [KKLD23] stores the
            // rest coefficients channel major. Only degree 1 is kept: for
            // degree 2 or 3 files these are the first 3 of each channel.
            int sh1Index[kSh1BasisCount][3];
            bool hasSh1;

            explicit VertexLayout(const std::vector<Property>& properties)
            {
                positionXIndex = findPropertyIndex(properties, "x");
                positionYIndex = findPropertyIndex(properties, "y");
                positionZIndex = findPropertyIndex(properties, "z");
                opacityIndex = findPropertyIndex(properties, "opacity");
                scaleXIndex = findPropertyIndex(properties, "scale_0");
                scaleYIndex = findPropertyIndex(properties, "scale_1");
                scaleZIndex = findPropertyIndex(properties, "scale_2");
                rotationWIndex = findPropertyIndex(properties, "rot_0");
                rotationXIndex = findPropertyIndex(properties, "rot_1");
                rotationYIndex = findPropertyIndex(properties, "rot_2");
                rotationZIndex = findPropertyIndex(properties, "rot_3");
                sphericalRedIndex = findPropertyIndex(properties, "f_dc_0");
                sphericalGreenIndex = findPropertyIndex(properties, "f_dc_1");
                sphericalBlueIndex = findPropertyIndex(properties, "f_dc_2");
                redIndex = findPropertyIndex(properties, "red");
                greenIndex = findPropertyIndex(properties, "green");
                blueIndex = findPropertyIndex(properties, "blue");
                alphaIndex = findPropertyIndex(properties, "alpha");

                int restCount = 0;
                while (findPropertyIndex(properties, "f_rest_" + std::to_string(restCount)) >= 0)
                {
                    ++restCount;
                }

                const int restPerChannel = restCount / 3;
                hasSh1 = restPerChannel >= static_cast<int>(kSh1BasisCount);

                for (unsigned int basis = 0; basis < kSh1BasisCount; ++basis)
                {
                    for (int channel = 0; channel < 3; ++channel)
                    {
                        sh1Index[basis][channel] = hasSh1
                            ? findPropertyIndex(properties, "f_rest_" + std::to_string(channel * restPerChannel + basis))
                            : -1;
                    }
                }
            }
        };

        GaussianSplat makeSplat(const Record& record, const VertexLayout& layout)
        {
            const int positionXIndex = layout.positionXIndex;
            const int positionYIndex = layout.positionYIndex;
            const int positionZIndex = layout.positionZIndex;
            const int opacityIndex = layout.opacityIndex;
            const int scaleXIndex = layout.scaleXIndex;
            const int scaleYIndex = layout.scaleYIndex;
            const int scaleZIndex = layout.scaleZIndex;
            const int rotationWIndex = layout.rotationWIndex;
            const int rotationXIndex = layout.rotationXIndex;
            const int rotationYIndex = layout.rotationYIndex;
            const int rotationZIndex = layout.rotationZIndex;
            const int sphericalRedIndex = layout.sphericalRedIndex;
            const int sphericalGreenIndex = layout.sphericalGreenIndex;
            const int sphericalBlueIndex = layout.sphericalBlueIndex;
            const int redIndex = layout.redIndex;
            const int greenIndex = layout.greenIndex;
            const int blueIndex = layout.blueIndex;
            const int alphaIndex = layout.alphaIndex;

            GaussianSplat splat;
            splat.center = MPoint(
                getProperty(record, positionXIndex),
                getProperty(record, positionYIndex),
                getProperty(record, positionZIndex)
            );

            float red = 1.0f;
            float green = 1.0f;
            float blue = 1.0f;

            if (sphericalRedIndex >= 0 && sphericalGreenIndex >= 0 && sphericalBlueIndex >= 0)
            {
                red = 0.5f + kSphericalHarmonicsC0 * static_cast<float>(getProperty(record, sphericalRedIndex));
                green = 0.5f + kSphericalHarmonicsC0 * static_cast<float>(getProperty(record, sphericalGreenIndex));
                blue = 0.5f + kSphericalHarmonicsC0 * static_cast<float>(getProperty(record, sphericalBlueIndex));

                if (layout.hasSh1)
                {
                    for (unsigned int basis = 0; basis < kSh1BasisCount; ++basis)
                    {
                        for (int channel = 0; channel < 3; ++channel)
                        {
                            splat.sh1[basis][channel] =
                                static_cast<float>(getProperty(record, layout.sh1Index[basis][channel]));
                        }
                    }
                }
            }
            else if (redIndex >= 0 && greenIndex >= 0 && blueIndex >= 0)
            {
                red = clamp01(static_cast<float>(getProperty(record, redIndex)) / 255.0f);
                green = clamp01(static_cast<float>(getProperty(record, greenIndex)) / 255.0f);
                blue = clamp01(static_cast<float>(getProperty(record, blueIndex)) / 255.0f);
            }

            splat.baseColor[0] = red;
            splat.baseColor[1] = green;
            splat.baseColor[2] = blue;

            red = clamp01(red);
            green = clamp01(green);
            blue = clamp01(blue);

            float opacity = 1.0f;
            if (opacityIndex >= 0) 
            {
                opacity = sigmoid(static_cast<float>(getProperty(record, opacityIndex)));
            }
            else if (alphaIndex >= 0) 
            {
                opacity = clamp01(static_cast<float>(getProperty(record, alphaIndex)) / 255.0f); 
            }

            float scaleX = 0.03f;
            float scaleY = 0.03f;
            float scaleZ = 0.03f;
            if (scaleXIndex >= 0 && scaleYIndex >= 0)
            {
                scaleX = std::exp(static_cast<float>(getProperty(record, scaleXIndex)));
                scaleY = std::exp(static_cast<float>(getProperty(record, scaleYIndex)));
                scaleZ = scaleZIndex >= 0 ? std::exp(static_cast<float>(getProperty(record, scaleZIndex))) : scaleX;
            }
            else if (scaleZIndex >= 0)
            {
                scaleX = scaleY = scaleZ = std::exp(static_cast<float>(getProperty(record, scaleZIndex)));
            }

            splat.scale[0] = std::max(0.0001f, std::min(scaleX, 10.0f));
            splat.scale[1] = std::max(0.0001f, std::min(scaleY, 10.0f));
            splat.scale[2] = std::max(0.0001f, std::min(scaleZ, 10.0f));
            splat.scaleX = splat.scale[0];
            splat.scaleY = splat.scale[1];
			splat.scaleZ = splat.scale[2];
            splat.opacity = opacity;
            splat.color = MColor(red, green, blue, opacity);

            if (rotationWIndex >= 0 && rotationXIndex >= 0 && rotationYIndex >= 0 && rotationZIndex >= 0)
            {
                float rotationW = static_cast<float>(getProperty(record, rotationWIndex));
                float rotationX = static_cast<float>(getProperty(record, rotationXIndex));
                float rotationY = static_cast<float>(getProperty(record, rotationYIndex));
                float rotationZ = static_cast<float>(getProperty(record, rotationZIndex));
                const float rotationLength = std::sqrt(
                    rotationW * rotationW + rotationX * rotationX + rotationY * rotationY + rotationZ * rotationZ);

                if (rotationLength > 1e-8f)
                {
                    rotationW /= rotationLength;
                    rotationX /= rotationLength;
                    rotationY /= rotationLength;
                    rotationZ /= rotationLength;
                }
                else
                {
                    rotationW = 1.0f;
                    rotationX = rotationY = rotationZ = 0.0f;
                }

                splat.rotation[0] = rotationW;
                splat.rotation[1] = rotationX;
                splat.rotation[2] = rotationY;
                splat.rotation[3] = rotationZ;
            }

            return splat;
        }
    }

    bool StandardSplatDecoder::canDecode(const Header& header) const
    {
        const Element* vertexElement = findElement(header, "vertex");
        return vertexElement != nullptr
            && findPropertyIndex(vertexElement->properties, "x") >= 0
            && findPropertyIndex(vertexElement->properties, "y") >= 0
            && findPropertyIndex(vertexElement->properties, "z") >= 0;
    }

    bool StandardSplatDecoder::decode(
        std::istream& input,
        const Header& header,
        std::vector<GaussianSplat>& outSplats,
        std::string* outError) const
    {
        const Element* vertexElement = findElement(header, "vertex");
        if (vertexElement == nullptr || vertexElement->count == 0)
        {
            if (outError) 
            {
                *outError = "PLY file has no vertices."; 
            }

            return false;
        }

        Records records;
        const bool readSuccess = header.format == Format::Ascii
            ? readAsciiElement(input, *vertexElement, records, outError)
            : readBinaryElement(input, *vertexElement, records, outError);

        if (!readSuccess)
        {
            return false;
        }

        const VertexLayout layout(vertexElement->properties);

        outSplats.clear();
        outSplats.reserve(records.size());
        for (const Record& record : records)
        {
            outSplats.push_back(makeSplat(record, layout));
        }

        return true;
    }
}
