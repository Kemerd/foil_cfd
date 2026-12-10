# FoilCFD build system. Single configure command (see BUILDING.md):
#   cmake -B build -G "Visual Studio 17 2022" -A x64 -T cuda=12.9
#   cmake --build build --config Release
# Headless library only (no window, no GL; Windows or Linux), via presets:
#   cmake --preset lib-windows   /   cmake --preset lib-linux
# FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
cmake_minimum_required(VERSION 3.24)

# ---------------------------------------------------------------------------
# CUDA architectures must be decided before project() enables the language.
# Default "native" targets the dev machine's card (sm_120 on the RTX 5090);
# release/distribution builds override with the explicit fallback list.
# ---------------------------------------------------------------------------
set(FOILCFD_CUDA_ARCHS "native" CACHE STRING
    "CUDA architectures (use \"86;89;120\" for release builds)")
set(CMAKE_CUDA_ARCHITECTURES "${FOILCFD_CUDA_ARCHS}")

project(FoilCFD LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# What to build. The defaults reproduce the original build exactly (the app
# plus the CTest suite) and add the headless library beside it. A display-
# less build machine turns the app off: then GLFW/ImGui are never fetched
# and nothing links OpenGL.
# ---------------------------------------------------------------------------
option(FOILCFD_BUILD_APP     "Build the interactive app (GLFW + Dear ImGui + OpenGL)" ON)
option(FOILCFD_BUILD_LIBRARY "Build the headless foilcfd shared library and foilcfd_run" ON)
option(FOILCFD_BUILD_TESTS   "Build the CTest suite under tests/" ON)

# C++20 host code, CUDA C++ kernels (plan section 1).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Single-TU kernels: separable compilation stays OFF (plan section 2).
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

# MSVC: source and execution charset UTF-8 everywhere, including through nvcc.
if(MSVC)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
endif()

# If nvcc rejects a too-new MSVC (17.14+ vs the toolkit's tested ceiling),
# uncomment per BUILDING.md:
# string(APPEND CMAKE_CUDA_FLAGS " --allow-unsupported-compiler")

find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# Vendored dependencies (plan section 2): GLFW 3.4 + Dear ImGui docking
# branch via FetchContent. No other third-party code. App only.
# ---------------------------------------------------------------------------
if(FOILCFD_BUILD_APP)
include(FetchContent)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
    GIT_SHALLOW    TRUE)

FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        docking
    GIT_SHALLOW    TRUE)

FetchContent_MakeAvailable(glfw imgui)

# GL loader: the glad2 header bundled with GLFW (header-only; exactly one TU
# defines GLAD_GL_IMPLEMENTATION — src/platform/gl_loader.cpp). If a future
# GLFW drop removes it, the fallback is a hand-rolled WGL loader in
# src/platform/ exposing the GL 4.6 entry points the renderer uses.
set(FOILCFD_GLAD_HEADER "${glfw_SOURCE_DIR}/deps/glad/gl.h")
if(NOT EXISTS "${FOILCFD_GLAD_HEADER}")
    message(FATAL_ERROR
        "Bundled glad header not found at ${FOILCFD_GLAD_HEADER}. "
        "Implement the WGL fallback loader in src/platform/ (see CMakeLists).")
endif()

# Dear ImGui ships no CMakeLists — build core + the two backends we use as a
# static lib. The OpenGL3 backend uses its own embedded loader, so it does
# not conflict with glad.
add_library(imgui_lib STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui_lib PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui_lib PUBLIC glfw)

# ---------------------------------------------------------------------------
# The application.
# ---------------------------------------------------------------------------
add_executable(FoilCFD
    src/main.cpp
    src/app/aircraft_manifest.cpp
    src/app/camera.cpp
    src/app/sweep.cpp
    src/app/ui.cpp
    src/geom/airfoil.cpp
    src/geom/stl.cpp
    src/geom/vg.cpp
    src/geom/vg_audit.cpp
    src/geom/voxelizer.cpp
    src/geom/voxelizer_stl.cu
    src/platform/gl_loader.cpp
    src/platform/platform.cpp
    src/render/particles.cu
    src/render/tufts.cu
    src/render/viz.cpp
    src/sim/lbm_core.cu
    src/sim/lbm_refine.cu
    src/sim/lbm_solver.cpp
    src/sim/lbm_stretch.cpp
    src/sim/lbm_wallmodel.cu
    src/sim/snapshot.cpp
    src/sim/wall_model.cpp)

target_include_directories(FoilCFD PRIVATE
    src
    ${glfw_SOURCE_DIR}/deps)   # <glad/gl.h>

target_link_libraries(FoilCFD PRIVATE
    glfw
    imgui_lib
    CUDA::cudart
    $<$<PLATFORM_ID:Windows>:opengl32>)

# Console subsystem so --selftest output and watchdog logs are visible.
if(MSVC)
    set_target_properties(FoilCFD PROPERTIES WIN32_EXECUTABLE OFF)
endif()
endif() # FOILCFD_BUILD_APP

# ---------------------------------------------------------------------------
# The headless library: the solver, the STL loader and the GPU voxelizer
# behind the plain C ABI of include/foilcfd/foilcfd.h. No GL, no ImGui, no
# window code: it builds and runs on a machine without a display. The CUDA
# runtime links statically, so foilcfd.dll / libfoilcfd.so needs only the
# NVIDIA driver at run time. Only the foilcfd_* symbols are exported.
# ---------------------------------------------------------------------------
if(FOILCFD_BUILD_LIBRARY)
    enable_language(C) # the ABI test is plain C

    # The target is foilcfd_lib, its files foilcfd.dll / libfoilcfd.so
    # (OUTPUT_NAME). A target named foilcfd would share its Visual Studio
    # project file with the app's FoilCFD on a case-insensitive file
    # system (FoilCFD.vcxproj), and the app would silently stop building.

    add_library(foilcfd_lib SHARED
        src/lib/foilcfd_capi.cpp
        src/lib/body_kernels.cu
        src/lib/rotor_models.cu   # actuator disk and line (the post-collision hook)
        src/geom/airfoil.cpp      # voxelizer.cpp -> vg.cpp -> surface frames
        src/geom/stl.cpp
        src/geom/vg.cpp           # voxelizer.cpp's deriveVGPatchBoxFine
        src/geom/voxelizer.cpp    # buildBoundaryFlags
        src/geom/voxelizer_stl.cu
        src/sim/lbm_core.cu
        src/sim/lbm_refine.cu
        src/sim/lbm_solver.cpp
        src/sim/lbm_stretch.cpp
        src/sim/lbm_wallmodel.cu
        src/sim/wall_model.cpp)
    target_include_directories(foilcfd_lib
        PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        PRIVATE src)
    target_compile_definitions(foilcfd_lib PRIVATE FOILCFD_BUILDING_LIBRARY)
    target_link_libraries(foilcfd_lib PRIVATE CUDA::cudart_static)
    # NVIDIA's static runtime names the static CRT (LIBCMT) as a default
    # library; this DLL uses the dynamic CRT like the rest of the build, so
    # that second CRT is kept out of the link (MSVC warning LNK4098).
    if(MSVC)
        target_link_options(foilcfd_lib PRIVATE /NODEFAULTLIB:LIBCMT)
    endif()
    set_target_properties(foilcfd_lib PROPERTIES
        OUTPUT_NAME              foilcfd
        CUDA_RUNTIME_LIBRARY     Static
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET    hidden
        CUDA_VISIBILITY_PRESET   hidden
        VISIBILITY_INLINES_HIDDEN ON)

    # The build stamp: the commit (and whether tracked files differed from
    # it), the CUDA toolkit and the architectures, read back through
    # foilcfd_build_info() and `foilcfd_run --build-info`, so a shipped copy
    # says what it was built from. The header is written at build time by
    # cmake/foilcfd_build_info.cmake, only when its text changes.
    find_package(Git QUIET)
    set(FOILCFD_BUILD_COMMIT "" CACHE STRING
        "Commit to stamp into the library instead of asking git (a source drop with no .git)")
    set(FOILCFD_BUILD_INFO_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
    # A list on a custom command line would split into several arguments.
    string(REPLACE ";" "," FOILCFD_STAMP_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
    add_custom_target(foilcfd_build_info
        COMMAND ${CMAKE_COMMAND}
            "-DFOILCFD_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DFOILCFD_GIT=${GIT_EXECUTABLE}"
            "-DFOILCFD_COMMIT_SET=${FOILCFD_BUILD_COMMIT}"
            "-DFOILCFD_CUDA_VERSION=${CMAKE_CUDA_COMPILER_VERSION}"
            "-DFOILCFD_CUDA_ARCHS=${FOILCFD_STAMP_ARCHS}"
            "-DFOILCFD_OUT=${FOILCFD_BUILD_INFO_DIR}/foilcfd_build_info.h"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/foilcfd_build_info.cmake"
        BYPRODUCTS "${FOILCFD_BUILD_INFO_DIR}/foilcfd_build_info.h"
        COMMENT "FoilCFD build stamp"
        VERBATIM)
    add_dependencies(foilcfd_lib foilcfd_build_info)
    target_include_directories(foilcfd_lib PRIVATE "${FOILCFD_BUILD_INFO_DIR}")

    # The batch runner: JSON case in, JSON result out (src/tools/).
    add_executable(foilcfd_run src/tools/foilcfd_run.cpp)
    target_link_libraries(foilcfd_run PRIVATE foilcfd_lib)

    # The live front door: the same case, stepped without end, frames
    # streamed to a viewer over stdout or a loopback socket (docs/LIVE.md).
    find_package(Threads REQUIRED)
    add_executable(foilcfd_live src/tools/foilcfd_live.cpp)
    target_link_libraries(foilcfd_live PRIVATE foilcfd_lib Threads::Threads)
    if(WIN32)
        target_link_libraries(foilcfd_live PRIVATE ws2_32)
    endif()

    # The C ABI test (tests/test_capi.c): cube in a channel, moving ground,
    # rotor. Lives with the library so a library-only build still has it.
    add_executable(test_capi tests/test_capi.c)
    target_link_libraries(test_capi PRIVATE foilcfd_lib)
    if(NOT MSVC)
        target_link_libraries(test_capi PRIVATE m)
    endif()

    # The rotor-model test (tests/test_rotor_models.c, ABI 3): actuator disk
    # vs momentum theory, actuator line vs BEMT, an idle model changing no
    # bit, ducted vs open disk.
    add_executable(test_rotor_models tests/test_rotor_models.c)
    target_link_libraries(test_rotor_models PRIVATE foilcfd_lib)
    if(NOT MSVC)
        target_link_libraries(test_rotor_models PRIVATE m)
    endif()

    # Cross-build bit identity (tests/test_bitident.c): ABI 2 calls only, so
    # one executable records a field hash against one library build and
    # compares it against another. Run by hand (it needs a recorded file).
    add_executable(test_bitident tests/test_bitident.c)
    target_link_libraries(test_bitident PRIVATE foilcfd_lib)

    # The runner's end-to-end check (tests/test_run.cpp): it starts
    # foilcfd_run on cases it writes and reads the results and the
    # surface-load files back.
    add_executable(test_run tests/test_run.cpp)
    target_include_directories(test_run PRIVATE src/tools)
    add_dependencies(test_run foilcfd_run)

    # The live frame's wall shear (tests/test_live_shear.cpp, docs/LIVE.md):
    # a flat plate's frame shear against foilcfd_get_surface_forces.
    add_executable(test_live_shear tests/test_live_shear.cpp)
    target_include_directories(test_live_shear PRIVATE src/tools)
    target_link_libraries(test_live_shear PRIVATE foilcfd_lib)

    # The live frame's downsampled volume and the Q slice
    # (tests/test_live_volume.cpp, docs/LIVE.md "Volume"): the layout with and
    # without flag 16, the stride budget, and one Q read two ways.
    add_executable(test_live_volume tests/test_live_volume.cpp)
    target_include_directories(test_live_volume PRIVATE src/tools)
    target_link_libraries(test_live_volume PRIVATE foilcfd_lib)

    # The live tool's pace account (tests/test_live_pace.cpp, docs/LIVE.md
    # "Pace"): simulated time earned against real time. CPU only.
    add_executable(test_live_pace tests/test_live_pace.cpp)
    target_include_directories(test_live_pace PRIVATE src/tools)
    target_link_libraries(test_live_pace PRIVATE foilcfd_lib)

    # What a step call costs beside its steps with surfaces armed, and the
    # live tool's chunk rule (tests/test_live_throughput.cpp, docs/LIVE.md
    # "Throughput"). With a case file it profiles that case and checks nothing.
    add_executable(test_live_throughput tests/test_live_throughput.cpp)
    target_include_directories(test_live_throughput PRIVATE src/tools)
    target_link_libraries(test_live_throughput PRIVATE foilcfd_lib)

    # Prescribed rigid motion (tests/test_moving_bodies.cpp, foilcfd.h "Moving
    # bodies"): the quick checks (refusals, the cells following a translation
    # and a rotation, the motion state), and with a case name the unsteady
    # validations (Theodorsen plunge and pitch, dynamic stall against
    # McAlister et al. 1978, a steady sweep's lift slope).
    add_executable(test_moving_bodies tests/test_moving_bodies.cpp)
    target_link_libraries(test_moving_bodies PRIVATE foilcfd_lib)
    target_compile_features(test_moving_bodies PRIVATE cxx_std_17)

    # One output folder for all of them, per configuration, so the runner and
    # the test find the library beside them on Windows (no PATH games) and
    # through $ORIGIN on Linux. The app's own output location is untouched.
    foreach(t foilcfd_lib foilcfd_run foilcfd_live test_capi test_rotor_models test_bitident test_run test_live_shear test_live_volume test_live_pace test_live_throughput test_moving_bodies)
        set_target_properties(${t} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>"
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>"
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/$<CONFIG>"
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN")
    endforeach()

    # Two install components. `runtime` is exactly what a host program ships:
    # the runner and the library in bin/, the runner's RPATH rewritten to
    # $ORIGIN alone (the build tree's own path never leaves this machine).
    # `dev` adds the header and the Windows import library for a program
    # that links the C ABI itself. A plain `cmake --install` installs both;
    # `cmake --install <build> --component runtime` installs the first only.
    install(TARGETS foilcfd_lib foilcfd_run foilcfd_live
        RUNTIME DESTINATION bin COMPONENT runtime
        LIBRARY DESTINATION bin COMPONENT runtime
        ARCHIVE DESTINATION lib COMPONENT dev)
    install(FILES include/foilcfd/foilcfd.h DESTINATION include/foilcfd COMPONENT dev)
endif()

# ---------------------------------------------------------------------------
# Tests (CTest). Eight real tests: four host-only (units math, .dat parsing,
# voxelizer parity, aircraft manifest) and four labelled "gpu" (cuda_smoke
# toolchain canary plus the M0 Taylor-Green / M1 Ghia cavity / M2 cylinder-
# Strouhal physics milestones, plan section 10). `ctest -LE gpu` skips the
# device-bound set on machines without a CUDA card.
# ---------------------------------------------------------------------------
enable_testing()
if(FOILCFD_BUILD_TESTS)
    add_subdirectory(tests)
endif()
if(FOILCFD_BUILD_LIBRARY)
    add_test(NAME test_capi COMMAND test_capi)
    set_tests_properties(test_capi PROPERTIES LABELS "gpu" TIMEOUT 900)
    add_test(NAME test_rotor_models COMMAND test_rotor_models)
    set_tests_properties(test_rotor_models PROPERTIES LABELS "gpu" TIMEOUT 1800)
    add_test(NAME test_run COMMAND test_run $<TARGET_FILE:foilcfd_run> ${CMAKE_BINARY_DIR}/test_run_work)
    set_tests_properties(test_run PROPERTIES LABELS "gpu" TIMEOUT 900)
    add_test(NAME test_live_shear COMMAND test_live_shear ${CMAKE_BINARY_DIR}/test_live_shear_work)
    set_tests_properties(test_live_shear PROPERTIES LABELS "gpu" TIMEOUT 600)
    add_test(NAME test_live_volume COMMAND test_live_volume ${CMAKE_BINARY_DIR}/test_live_volume_work)
    set_tests_properties(test_live_volume PROPERTIES LABELS "gpu" TIMEOUT 600)
    add_test(NAME test_live_pace COMMAND test_live_pace)
    set_tests_properties(test_live_pace PROPERTIES TIMEOUT 60)
    add_test(NAME test_live_throughput COMMAND test_live_throughput ${CMAKE_BINARY_DIR}/test_live_throughput_work)
    set_tests_properties(test_live_throughput PROPERTIES LABELS "gpu" TIMEOUT 600)
    add_test(NAME test_moving_bodies COMMAND test_moving_bodies)
    set_tests_properties(test_moving_bodies PROPERTIES LABELS "gpu" TIMEOUT 600)
    # The unsteady validations: minutes each on a mid-range card, so they
    # carry their own label (ctest -L validation runs them; -LE validation
    # leaves them out of a routine run).
    foreach(v theodorsen-plunge theodorsen-pitch dynamic-stall polar)
        add_test(NAME val_moving_${v} COMMAND test_moving_bodies ${v} --out ${CMAKE_BINARY_DIR}/val_moving_work)
        set_tests_properties(val_moving_${v} PROPERTIES LABELS "gpu;validation" TIMEOUT 3600)
    endforeach()
endif()
