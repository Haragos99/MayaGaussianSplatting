cmake_minimum_required(VERSION 3.19)

project(MayaGaussianSplatting)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Generate paths that are specific to this build tree.
set(GS_PROJECT_DIR "${CMAKE_SOURCE_DIR}")
set(GS_SOURCE_SHADER_DIR "${CMAKE_SOURCE_DIR}/src/shaders")
set(GS_BUILD_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(GS_MODELS_DIR "${CMAKE_SOURCE_DIR}/models")
# Maya plug-ins are .mll on Windows, .so on Linux and .bundle on macOS.
if(WIN32)
    set(GS_PLUGIN_SUFFIX ".mll")
elseif(APPLE)
    set(GS_PLUGIN_SUFFIX ".bundle")
else()
    set(GS_PLUGIN_SUFFIX ".so")
endif()
set(GS_PLUGIN_PATH "${CMAKE_CURRENT_BINARY_DIR}/MayaGaussianSplatting${GS_PLUGIN_SUFFIX}")

configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/ProjectPaths.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/ProjectPaths.h"
    @ONLY
)

# Attribute Editor template: compiled into the plug-in, which sources it on
# load. Editing the .mel file re-runs this step.
set(GS_AE_TEMPLATE_MEL "${CMAKE_SOURCE_DIR}/src/scripts/AEGaussianSplattingLocatorTemplate.mel")
file(READ "${GS_AE_TEMPLATE_MEL}" GS_AE_TEMPLATE_SOURCE)
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/AETemplate.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/AETemplate.h"
    @ONLY
)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GS_AE_TEMPLATE_MEL}")

configure_file(
    "${CMAKE_SOURCE_DIR}/src/scripts/load.py"
    "${CMAKE_CURRENT_BINARY_DIR}/scripts/load.py"
    @ONLY
)

# Maya UI scripts, next to the plug-in. The plug-in adds this folder to
# sys.path and builds the "Gaussian Splatting" menu from gs_menu.py (see
# src/Main.cpp). configure_file re-runs whenever a script changes, so builds
# pick up edits.
foreach(script gs_menu.py gs_panel.py splat_to_mesh.py)
    configure_file(
        "${CMAKE_SOURCE_DIR}/src/scripts/${script}"
        "${CMAKE_CURRENT_BINARY_DIR}/scripts/${script}"
        COPYONLY
    )
endforeach()

# Maya is built with /MD
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

# -----------------------------------------------------------------------------
# Find Maya SDK
# -----------------------------------------------------------------------------

if(NOT DEFINED MAYA_SDK_ROOT AND DEFINED ENV{REZ_MAYA_ROOT})
    # Inside a rez environment (e.g. `rez-env maya-2025 -- cmake ...`) the
    # Maya install, devkit included, lives under $REZ_MAYA_ROOT/maya.
    set(MAYA_SDK_ROOT "$ENV{REZ_MAYA_ROOT}/maya" CACHE PATH "Path to Maya SDK")
endif()

if(NOT DEFINED MAYA_SDK_ROOT)
    if(WIN32)
        file(GLOB MAYA_VERSIONS "C:/Program Files/Autodesk/Maya*")
        list(SORT MAYA_VERSIONS ORDER DESCENDING)

        if(MAYA_VERSIONS)
            list(GET MAYA_VERSIONS 0 MAYA_SDK_ROOT)
            set(MAYA_SDK_ROOT "${MAYA_SDK_ROOT}" CACHE PATH "Path to Maya SDK")
        else()
            message(FATAL_ERROR
                "No Maya installation found.\n"
                "Please specify -DMAYA_SDK_ROOT=\"C:/Program Files/Autodesk/Maya2026\"")
        endif()

    elseif(UNIX)

        file(GLOB MAYA_VERSIONS "/usr/autodesk/maya*")
        list(SORT MAYA_VERSIONS ORDER DESCENDING)

        if(MAYA_VERSIONS)
            list(GET MAYA_VERSIONS 0 MAYA_SDK_ROOT)
            set(MAYA_SDK_ROOT "${MAYA_SDK_ROOT}" CACHE PATH "Path to Maya SDK")
        else()
            message(FATAL_ERROR
                "No Maya installation found.\n"
                "Please specify -DMAYA_SDK_ROOT=/usr/autodesk/maya2026")
        endif()

    endif()
endif()

message(STATUS "Using Maya SDK: ${MAYA_SDK_ROOT}")

# Plugin target

add_library(MayaGaussianSplatting SHARED
    src/Main.cpp
 "src/GaussianSplattingNode.h"
 "src/GaussianSplattingNode.cpp"
 "src/GaussianSplattingDrawerOverrider.h"
 "src/GaussianSplattingDrawerOverrider.cpp"
 "src/Data.h" "src/GaussianSplatPlyLoader.h" "src/GaussianSplatPlyLoader.cpp"
 "src/render/SplatBufferManager.h" "src/render/SplatBufferManager.cpp"
 "src/render/SplatPointBuffers.h" "src/render/SplatPointBuffers.cpp"
 "src/render/SplatDepthSorter.h" "src/render/SplatDepthSorter.cpp"
 "src/render/ViewportCamera.h" "src/render/ViewportCamera.cpp"
 "src/scene/SplatDataSource.h" "src/scene/SplatDataSource.cpp"
 "src/ply/PlyTypes.h"
 "src/ply/PlyHeaderParser.h" "src/ply/PlyHeaderParser.cpp"
 "src/ply/PlyElementReader.h" "src/ply/PlyElementReader.cpp"
 "src/ply/SplatDecoder.h"
 "src/ply/StandardSplatDecoder.h" "src/ply/StandardSplatDecoder.cpp"
 "src/ply/SuperSplatDecoder.h" "src/ply/SuperSplatDecoder.cpp" "src/SplatCalculator.h" "src/SplatCalculator.cpp"
 "src/meshconverter/MeshData.h"
 "src/meshconverter/VoxelGrid.h" "src/meshconverter/VoxelGrid.cpp"
 "src/meshconverter/MarchingCubesTables.h" "src/meshconverter/MarchingCubesTables.cpp"
 "src/meshconverter/MarchingCubes.h" "src/meshconverter/MarchingCubes.cpp"
 "src/meshconverter/SplatDensityVolume.h" "src/meshconverter/SplatDensityVolume.cpp"
 "src/meshconverter/MayaMeshBuilder.h" "src/meshconverter/MayaMeshBuilder.cpp"
 "src/meshconverter/SplatMeshConverter.h" "src/meshconverter/SplatMeshConverter.cpp"
 "src/meshconverter/SplatToMeshCommand.h" "src/meshconverter/SplatToMeshCommand.cpp")


# Include directories
target_include_directories(MayaGaussianSplatting PRIVATE
    "${MAYA_SDK_ROOT}/include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)

add_custom_command(TARGET MayaGaussianSplatting POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${GS_BUILD_SHADER_DIR}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${GS_SOURCE_SHADER_DIR}/GaussianSplat.ogsfx"
        "${GS_BUILD_SHADER_DIR}/GaussianSplat.ogsfx"
)

# Compiler definitions required by Maya

target_compile_definitions(MayaGaussianSplatting PRIVATE
    REQUIRE_IOSTREAM
    _BOOL
)

if(WIN32)
    target_compile_definitions(MayaGaussianSplatting PRIVATE NT_PLUGIN)
elseif(APPLE)
    target_compile_definitions(MayaGaussianSplatting PRIVATE OSMac_)
else()
    target_compile_definitions(MayaGaussianSplatting PRIVATE LINUX _GNU_SOURCE)
endif()


# Link libraries
set(GS_MAYA_LIBS Foundation OpenMaya OpenMayaAnim OpenMayaUI OpenMayaFX OpenMayaRender Image)

if(WIN32)
    list(TRANSFORM GS_MAYA_LIBS PREPEND "${MAYA_SDK_ROOT}/lib/")
    list(TRANSFORM GS_MAYA_LIBS APPEND ".lib")
    target_link_libraries(MayaGaussianSplatting PRIVATE ${GS_MAYA_LIBS} opengl32.lib)
else()
    # Maya provides these libraries at runtime, so no rpath is baked in.
    list(TRANSFORM GS_MAYA_LIBS PREPEND "${MAYA_SDK_ROOT}/lib/lib")
    list(TRANSFORM GS_MAYA_LIBS APPEND "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    target_link_libraries(MayaGaussianSplatting PRIVATE ${GS_MAYA_LIBS})
    set_target_properties(MayaGaussianSplatting PROPERTIES SKIP_BUILD_RPATH ON)
endif()

# Export plugin entry points
if(MSVC)
    target_link_options(MayaGaussianSplatting PRIVATE
        /export:initializePlugin
        /export:uninitializePlugin
    )
endif()


# Maya plugin extension
set_target_properties(MayaGaussianSplatting PROPERTIES
    PREFIX ""
    SUFFIX "${GS_PLUGIN_SUFFIX}"
)