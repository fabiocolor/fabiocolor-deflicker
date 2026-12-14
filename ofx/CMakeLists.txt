cmake_minimum_required(VERSION 3.21)
# One product version for every OS. Release builds come only from a clean
# checkout of the tag v<version> (tools/release.py).
project(FabiocolorDeflickerOFX VERSION 1.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
  # OFX hosts can preload an older MSVC runtime. Initialize mutexes through
  # that runtime in both the adapter and the test hosts that include it.
  # https://github.com/microsoft/STL/issues/4730
  add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()
if(APPLE)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64" AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "macOS builds target arm64 only")
  endif()
  set(OFX_ARCH MacOS)
elseif(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
  set(OFX_ARCH Win64)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(OFX_ARCH Linux-x86-64)
  set(LINUX ON)
else()
  message(FATAL_ERROR "Only macOS arm64, Windows x64 and Linux x86-64 are supported build targets")
endif()
set(OFX_CONTENTS "${CMAKE_BINARY_DIR}/FabiocolorDeflicker.ofx.bundle/Contents")
add_library(FabiocolorDeflicker MODULE src/deflicker.cpp)
target_include_directories(FabiocolorDeflicker PRIVATE vendor/openfx/include)
set_target_properties(FabiocolorDeflicker PROPERTIES PREFIX "" SUFFIX ".ofx" LIBRARY_OUTPUT_DIRECTORY "${OFX_CONTENTS}/${OFX_ARCH}" RUNTIME_OUTPUT_DIRECTORY "${OFX_CONTENTS}/${OFX_ARCH}" CXX_VISIBILITY_PRESET hidden)
foreach(CONFIG DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set_target_properties(FabiocolorDeflicker PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${CONFIG} "${OFX_CONTENTS}/${OFX_ARCH}" RUNTIME_OUTPUT_DIRECTORY_${CONFIG} "${OFX_CONTENTS}/${OFX_ARCH}")
endforeach()
# Version and build identity for the plugin log (-DFCD_BUILD_ID=... where the
# source is not a git checkout, e.g. a copy on a build host).
if(NOT FCD_BUILD_ID)
  execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE FCD_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(FCD_BUILD_ID)
    execute_process(COMMAND git status --porcelain --untracked-files=no -- . WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      OUTPUT_VARIABLE FCD_DIRTY OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(FCD_DIRTY)
      string(APPEND FCD_BUILD_ID "-modified")
    endif()
  else()
    set(FCD_BUILD_ID "unknown")
  endif()
endif()
target_compile_definitions(FabiocolorDeflicker PRIVATE FCD_PLUGIN_VERSION="${PROJECT_VERSION}" FCD_BUILD_ID="${FCD_BUILD_ID}")
if(MSVC)
  target_compile_options(FabiocolorDeflicker PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
else()
  target_compile_options(FabiocolorDeflicker PRIVATE -Wall -Wextra -Wpedantic)
endif()
file(MAKE_DIRECTORY "${OFX_CONTENTS}/Resources")
configure_file(Info.plist "${OFX_CONTENTS}/Info.plist" @ONLY)
configure_file(vendor/openfx/LICENSE.md "${OFX_CONTENTS}/Resources/OpenFX-LICENSE.md" COPYONLY)
configure_file(vendor/openfx/UPSTREAM.json "${OFX_CONTENTS}/Resources/OpenFX-UPSTREAM.json" COPYONLY)
option(FCD_BUILD_MOCK_HOST "Build the OFX test host used to check the CLI against the plugin" ON)
if(FCD_BUILD_MOCK_HOST)
  # Loads a compiled plugin and renders real frames (tools/headless_parity.py);
  # tests/mock_host.cpp supplies the OFX host suites.
  add_executable(fabiocolor_ofx_headless_parity tests/headless_parity_host.cpp)
  target_include_directories(fabiocolor_ofx_headless_parity PRIVATE vendor/openfx/include)
endif()

if(APPLE)
  # In-process Metal engine (linked into the plugin and built as the CLI library).
  set(FCD_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/engine")
  set(FCD_METAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/metal")
  set(FCD_ENGINE_SOURCES_H "${CMAKE_BINARY_DIR}/generated/engine_sources.h")
  set(FCD_METAL_INPUTS "${FCD_METAL_DIR}/fused_sampling.metal" "${FCD_METAL_DIR}/clgtv_math.metal"
      "${FCD_METAL_DIR}/clgtv_linearization.metal" "${FCD_METAL_DIR}/rec709_color.metal" "${FCD_ENGINE_DIR}/engine_kernels.metal")
  add_custom_command(OUTPUT "${FCD_ENGINE_SOURCES_H}"
    COMMAND ${CMAKE_COMMAND} -DENGINE_DIR=${FCD_ENGINE_DIR} -DMETAL_DIR=${FCD_METAL_DIR} -DOUTPUT=${FCD_ENGINE_SOURCES_H}
            -P "${FCD_ENGINE_DIR}/embed_sources.cmake"
    DEPENDS ${FCD_METAL_INPUTS} "${FCD_ENGINE_DIR}/embed_sources.cmake")
  add_custom_target(fcd_engine_sources DEPENDS "${FCD_ENGINE_SOURCES_H}")
  add_library(fcd_metal_engine SHARED src/engine/metal_engine.mm)
  add_dependencies(fcd_metal_engine fcd_engine_sources)
  target_include_directories(fcd_metal_engine PRIVATE "${CMAKE_BINARY_DIR}/generated")
  target_compile_options(fcd_metal_engine PRIVATE -fobjc-arc -Wall -Wextra)
  target_link_libraries(fcd_metal_engine PRIVATE "-framework Metal" "-framework Foundation")
  foreach(target FabiocolorDeflicker)
    if(TARGET ${target})
      target_sources(${target} PRIVATE src/engine/metal_engine.mm)
      add_dependencies(${target} fcd_engine_sources)
      target_include_directories(${target} PRIVATE "${CMAKE_BINARY_DIR}/generated" src)
      target_compile_definitions(${target} PRIVATE FCD_WITH_METAL_ENGINE=1)
      target_link_libraries(${target} PRIVATE "-framework Metal" "-framework Foundation")
    endif()
  endforeach()
  set_source_files_properties(src/engine/metal_engine.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()

if(LINUX)
  # Linux: the CUDA engine is its own library beside the plugin (it links
  # libcuda); the plugin opens it only after finding a usable NVIDIA driver, so
  # it loads on AMD/Intel systems and renders there with OpenCL.
  option(FCD_CUDA_ENGINE "Build the CUDA engine library" ON)
  if(FCD_CUDA_ENGINE)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(FCD_CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/cuda_engine.cu")
    file(SHA256 "${FCD_CUDA_SOURCE}" FCD_CUDA_SOURCE_SHA256)
    add_library(fcd_cuda_engine SHARED src/engine/cuda_engine.cu)
    target_compile_options(fcd_cuda_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=true --ftz=false --prec-div=true --prec-sqrt=true>)
    target_compile_definitions(fcd_cuda_engine PRIVATE FCD_ENGINE_SOURCE_SHA256="${FCD_CUDA_SOURCE_SHA256}")
    target_link_libraries(fcd_cuda_engine PRIVATE CUDA::cuda_driver)
    set_target_properties(fcd_cuda_engine PROPERTIES CUDA_RUNTIME_LIBRARY Static LIBRARY_OUTPUT_DIRECTORY "${OFX_CONTENTS}/${OFX_ARCH}")
    string(REGEX MATCH "^[0-9]+" FCD_CUDA_MAJOR "${CMAKE_CUDA_COMPILER_VERSION}")
    target_compile_definitions(FabiocolorDeflicker PRIVATE FCD_WITH_CUDA_ENGINE=1 FCD_CUDA_DRIVER_MIN=${FCD_CUDA_MAJOR}000)
    target_include_directories(FabiocolorDeflicker PRIVATE src)
    target_link_libraries(FabiocolorDeflicker PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(FabiocolorDeflicker fcd_cuda_engine)
  endif()
endif()

if(WIN32)
  # In-process CUDA engine (linked into the plugin and built as the CLI library).
  option(FCD_CUDA_ENGINE "Build the in-process CUDA engine" ON)
  if(FCD_CUDA_ENGINE)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
      set(FCD_DEFAULT_CUDA_ARCHITECTURES ON)
    endif()
    enable_language(CUDA)
    # Pascal (Quadro P5000, compute 6.1) needs CUDA 12.x; CUDA 13 has no Pascal
    # target. On RTX 3090 the CUDA 12.9 build renders pixel-identically to CUDA 13.
    if(FCD_DEFAULT_CUDA_ARCHITECTURES AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
      list(PREPEND CMAKE_CUDA_ARCHITECTURES 61-real)
    endif()
    find_package(CUDAToolkit REQUIRED)
    set(FCD_CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/cuda_engine.cu")
    file(SHA256 "${FCD_CUDA_SOURCE}" FCD_CUDA_SOURCE_SHA256)
    set(FCD_CUDA_FLAGS --fmad=true --ftz=false --prec-div=true --prec-sqrt=true)
    add_library(fcd_cuda_engine SHARED src/engine/cuda_engine.cu)
    set_target_properties(fcd_cuda_engine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_sources(FabiocolorDeflicker PRIVATE src/engine/cuda_engine.cu)
    target_compile_definitions(FabiocolorDeflicker PRIVATE FCD_WITH_CUDA_ENGINE=1)
    target_include_directories(FabiocolorDeflicker PRIVATE src)
    foreach(target fcd_cuda_engine FabiocolorDeflicker)
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${FCD_CUDA_FLAGS}>)
      target_compile_definitions(${target} PRIVATE FCD_ENGINE_SOURCE_SHA256="${FCD_CUDA_SOURCE_SHA256}")
      target_link_libraries(${target} PRIVATE CUDA::cuda_driver)
      target_link_options(${target} PRIVATE /NODEFAULTLIB:LIBCMT)  # static cudart names LIBCMT; the plugin uses the DLL CRT
      # The plugin target predates enable_language(CUDA): set architectures explicitly.
      set_target_properties(${target} PROPERTIES CUDA_RUNTIME_LIBRARY Static CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
                            MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    endforeach()
    # The plugin must load on machines without an NVIDIA driver (AMD, Intel):
    # nvcuda.dll is delay-loaded and bound only after the plugin has checked it.
    target_link_options(FabiocolorDeflicker PRIVATE /DELAYLOAD:nvcuda.dll)
    target_link_libraries(FabiocolorDeflicker PRIVATE delayimp)
    string(REGEX MATCH "^[0-9]+" FCD_CUDA_MAJOR "${CMAKE_CUDA_COMPILER_VERSION}")
    target_compile_definitions(FabiocolorDeflicker PRIVATE FCD_CUDA_DRIVER_MIN=${FCD_CUDA_MAJOR}000)
  endif()
endif()

if(WIN32 OR LINUX)
  # In-process OpenCL engine (AMD, Intel and NVIDIA GPUs without a usable CUDA
  # driver), linked into the plugin next to the CUDA engine and also built as a
  # standalone library for the CLI.
  # OpenCL is loaded at runtime: no SDK is needed.
  option(FCD_OPENCL_ENGINE "Build the OpenCL engine library" ON)
  if(FCD_OPENCL_ENGINE)
    set(FCD_OPENCL_SOURCES_H "${CMAKE_BINARY_DIR}/generated/opencl_sources.h")
    add_custom_command(OUTPUT "${FCD_OPENCL_SOURCES_H}"
      COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/engine/opencl_kernels.cl -DOUTPUT=${FCD_OPENCL_SOURCES_H}
              -P "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/embed_opencl.cmake"
      DEPENDS src/engine/opencl_kernels.cl src/engine/embed_opencl.cmake)
    add_custom_target(fcd_opencl_sources DEPENDS "${FCD_OPENCL_SOURCES_H}")
    add_library(fcd_opencl_engine SHARED src/engine/opencl_engine.cpp)
    add_dependencies(fcd_opencl_engine fcd_opencl_sources)
    target_include_directories(fcd_opencl_engine PRIVATE "${CMAKE_BINARY_DIR}/generated" vendor/opencl-headers)
    set_target_properties(fcd_opencl_engine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    if(MSVC)
      target_compile_options(fcd_opencl_engine PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
    else()
      target_link_libraries(fcd_opencl_engine PRIVATE ${CMAKE_DL_LIBS})
    endif()
    if(FCD_CUDA_ENGINE)
      target_sources(FabiocolorDeflicker PRIVATE src/engine/opencl_engine_plugin.cpp)
      add_dependencies(FabiocolorDeflicker fcd_opencl_sources)
      target_include_directories(FabiocolorDeflicker PRIVATE "${CMAKE_BINARY_DIR}/generated" vendor/opencl-headers)
      target_compile_definitions(FabiocolorDeflicker PRIVATE FCD_WITH_OPENCL_ENGINE=1)
    endif()
  endif()
endif()
