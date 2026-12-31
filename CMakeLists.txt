# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  # For xcframework support
  cmake_minimum_required(VERSION 3.28)
else()
  cmake_minimum_required(VERSION 3.26)
endif()

include(FetchContent)
include(CMakeDependentOption)

project(Generators LANGUAGES C CXX)

# All Options should be defined in cmake/options.cmake This must be included before any other cmake file is included
include(cmake/options.cmake)

if("${CMAKE_C_COMPILER_ID}" STREQUAL "GNU" AND CMAKE_C_COMPILER_VERSION VERSION_LESS 11)
  message(FATAL_ERROR  "GCC version must be greater than or equal to 11")
endif()

# Avoid warning of Calling FetchContent_Populate(Lib) is deprecated temporarily
# TODO: find a better way to handle the header-only 3rd party deps
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.30.0")
  cmake_policy(SET CMP0169 OLD)
endif()

if(MSVC)
  # BinSkim-required security flags: /GS, /guard:cf, /DYNAMICBASE, /CETCOMPAT, /Qspectre.
  # Factored into a shared module so standalone SDK sub-projects (src/python, src/java)
  # can include the same flags without rebuilding the full core.
  include(cmake/msvc_security.cmake)

  # Use updated value for __cplusplus macro (e.g. 201703L for C++17) instead of default 199711L
  # Required by some libraries/tools that check __cplusplus for feature support
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
endif()

include(cmake/ortlib.cmake)


include(cmake/external/onnxruntime_external_deps.cmake)
# All Global variables, including GLOB, for the top level CMakeLists.txt should be defined here
include(cmake/global_variables.cmake)
# Checking if CUDA is supported
include(cmake/check_cuda.cmake)
# Checking if DML is supported
include(cmake/check_dml.cmake)

include(cmake/cxx_standard.cmake)

add_compile_definitions(BUILDING_ORT_GENAI_C)

add_compile_definitions(USE_GUIDANCE=$<BOOL:${USE_GUIDANCE}>)

# Suggested by https://gitlab.kitware.com/cmake/cmake/-/issues/20132
# MacCatalyst is not well supported in CMake
# The error that can emerge without this flag can look like:
# "clang : error : overriding '-mmacosx-version-min=11.0' option with '-target x86_64-apple-ios14.0-macabi' [-Werror,-Woverriding-t-option]"
if (PLATFORM_NAME STREQUAL "macabi")
  add_compile_options(-Wno-overriding-t-option)
  add_link_options(-Wno-overriding-t-option)
endif()

if(ENABLE_TESTS)
  # call enable_testing so we can add tests from subdirectories (e.g. test and src/java)
  # it applies recursively to all subdirectories
  enable_testing()
  if (TEST_PHI2)
    add_compile_definitions(TEST_PHI2=1)
  else()
    add_compile_definitions(TEST_PHI2=0)
  endif()

  if (TEST_QWEN_2_5)
    add_compile_definitions(TEST_QWEN_2_5=1)
  else()
    add_compile_definitions(TEST_QWEN_2_5=0)
  endif()

  if (USE_WEBGPU)
    add_compile_definitions(USE_WEBGPU=1)
  else()
    add_compile_definitions(USE_WEBGPU=0)
  endif()

endif()

if(ENABLE_TRACING)
  message(STATUS "Tracing is enabled.")
  add_compile_definitions(ORTGENAI_ENABLE_TRACING)
endif()

if(ENABLE_TELEMETRY)
  message(STATUS "Telemetry is enabled.")
  add_compile_definitions(ORTGENAI_ENABLE_TELEMETRY)
  include(cmake/telemetry.cmake)
endif()

find_package(Threads REQUIRED)

# GenAI normally uses an OBJECT library so white-box tests (e.g. reinit_tests) can link its internal
# symbols while consumers link only the shipped SHARED library. Xcode iOS and framework builds are
# the exception: Xcode's link phase references the OBJECT target's per-architecture .o paths before
# they exist. These builds disable tests, so compile the sources directly into the shared target.
set(ORTGENAI_XCODE_DIRECT_SOURCES OFF)
if(CMAKE_GENERATOR STREQUAL "Xcode" AND (BUILD_APPLE_FRAMEWORK OR CMAKE_SYSTEM_NAME STREQUAL "iOS"))
  set(ORTGENAI_XCODE_DIRECT_SOURCES ON)
  if(ENABLE_TESTS)
    message(FATAL_ERROR "Xcode iOS and Apple framework builds require ENABLE_TESTS=OFF.")
  endif()
  set(ORTGENAI_COMPILE_TARGET onnxruntime-genai)
  set(ORTGENAI_USAGE_SCOPE PRIVATE)
  add_library(onnxruntime-genai SHARED ${generator_srcs})
else()
  set(ORTGENAI_COMPILE_TARGET onnxruntime-genai-obj)
  set(ORTGENAI_USAGE_SCOPE PUBLIC)
  add_library(onnxruntime-genai-obj OBJECT ${generator_srcs})

  if(WIN32)
    add_library(onnxruntime-genai SHARED "${GENERATORS_ROOT}/dll/onnxruntime-genai.rc")
  else()
    add_library(onnxruntime-genai SHARED)
  endif()

  # Bring in the object library's compiled objects and usage requirements without re-exporting
  # GenAI's private dependencies to DLL consumers.
  target_link_libraries(onnxruntime-genai PRIVATE onnxruntime-genai-obj)
endif()

# Keep bundled dependencies (including curl) and C++ internals private so a
# host cannot interpose their calls with incompatible implementations.
include(cmake/shared-library-exports.cmake)
ortgenai_configure_shared_library_exports(onnxruntime-genai)

target_include_directories(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} ${ORT_HEADER_DIR})
target_include_directories(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} ${onnxruntime_extensions_SOURCE_DIR}/shared/api)
target_include_directories(${ORTGENAI_COMPILE_TARGET} PRIVATE ${GENERATORS_ROOT})
target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} onnxruntime_extensions)
target_link_libraries(${ORTGENAI_COMPILE_TARGET} PRIVATE "$<LINK_ONLY:utf8proc>")
get_target_property(UTF8PROC_INCLUDE_DIR utf8proc SOURCE_DIR)
set_source_files_properties("${GENERATORS_ROOT}/diffusion/sd15_tokenizer.cpp" PROPERTIES
  INCLUDE_DIRECTORIES "${UTF8PROC_INCLUDE_DIR}"
  COMPILE_DEFINITIONS UTF8PROC_STATIC
)
target_link_directories(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} ${ORT_LIB_DIR})
target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} Threads::Threads)

if(WIN32)
  target_compile_definitions(onnxruntime-genai PRIVATE VERSION_INFO=\"${VERSION_INFO}\")
  target_compile_definitions(onnxruntime-genai PRIVATE VERSION_MAJOR=${VERSION_MAJOR})
  target_compile_definitions(onnxruntime-genai PRIVATE VERSION_MINOR=${VERSION_MINOR})
  target_compile_definitions(onnxruntime-genai PRIVATE VERSION_PATCH=${VERSION_PATCH})
  target_compile_definitions(onnxruntime-genai PRIVATE VERSION_SUFFIX=${VERSION_SUFFIX})
  target_compile_definitions(onnxruntime-genai PRIVATE FILE_NAME=\"onnxruntime-genai.dll\")
endif()

target_compile_definitions(${ORTGENAI_COMPILE_TARGET} PRIVATE ORTGENAI_VERSION=\"${VERSION_INFO}\")

if(ENABLE_TELEMETRY)
  # cmake/telemetry.cmake defines an INTERFACE target around either a caller-supplied
  # MSTelemetry::mat target or a FetchContent-built `mat`.
  target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} onnxruntime-genai-telemetry)
  if(WIN32)
    target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} Advapi32)
  endif()

  # Optional ingestion-token override written into a generated header in the build tree (kept off the
  # compiler command line, so the token never appears in compile_commands.json or build logs). It may be
  # supplied either as -DORTGENAI_TELEMETRY_TENANT_TOKEN=... or via an
  # ORTGENAI_TELEMETRY_TENANT_TOKEN environment variable; when unset, telemetry.cpp uses the encoded
  # in-repo default.
  if(NOT ORTGENAI_TELEMETRY_TENANT_TOKEN AND DEFINED ENV{ORTGENAI_TELEMETRY_TENANT_TOKEN})
    set(ORTGENAI_TELEMETRY_TENANT_TOKEN "$ENV{ORTGENAI_TELEMETRY_TENANT_TOKEN}")
  endif()
  # Ignore an unexpanded build-system macro (e.g. the literal "$(ORTGENAI_TELEMETRY_TENANT_TOKEN)") so the
  # build falls back to the in-repo default instead of embedding the macro text as a bogus token.
  if(ORTGENAI_TELEMETRY_TENANT_TOKEN MATCHES "^\\$\\(")
    set(ORTGENAI_TELEMETRY_TENANT_TOKEN "")
  endif()
  if(ORTGENAI_TELEMETRY_TENANT_TOKEN)
    set(ORTGENAI_TELEMETRY_TENANT_TOKEN_DEFINE "#define ORTGENAI_TELEMETRY_TENANT_TOKEN \"${ORTGENAI_TELEMETRY_TENANT_TOKEN}\"")
  else()
    set(ORTGENAI_TELEMETRY_TENANT_TOKEN_DEFINE "")
  endif()
  set(_ortgenai_telemetry_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/ortgenai_telemetry")
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ortgenai_telemetry_tenant_token.h.in"
    "${_ortgenai_telemetry_gen_dir}/ortgenai_telemetry_tenant_token.h"
    @ONLY)
  target_include_directories(${ORTGENAI_COMPILE_TARGET} PRIVATE "${_ortgenai_telemetry_gen_dir}")

  # The 1DS SDK is compiled with per-function and per-data sections, so let the linker
  # dead-strip the (large) portion of the SDK that onnxruntime-genai never references. Combined
  # with a static MAT library this keeps the binary-size added by telemetry minimal.
  if(MSVC)
    target_link_options(onnxruntime-genai PRIVATE /OPT:REF /OPT:ICF)
  elseif(APPLE)
    target_link_options(onnxruntime-genai PRIVATE LINKER:-dead_strip)
  else()
    target_link_options(onnxruntime-genai PRIVATE LINKER:--gc-sections)
  endif()

endif()

# Group the genai library targets under one Visual Studio solution folder so the object library and
# the shared library it produces appear together rather than as loose entries at the solution root.
# Cosmetic only (IDE generators); no effect on the build.
if(ORTGENAI_XCODE_DIRECT_SOURCES)
  set_target_properties(onnxruntime-genai PROPERTIES FOLDER "GenAI")
else()
  set_target_properties(onnxruntime-genai-obj onnxruntime-genai PROPERTIES FOLDER "GenAI")
endif()

# The genai library itself is always embedded in the shared library
list(APPEND ortgenai_embed_libs "$<TARGET_FILE:onnxruntime-genai>")

if(WIN32 AND NOT USE_WINML AND ENABLE_TESTS)
  file(GLOB ort_runtime_dlls "${ORT_LIB_DIR}/*.dll")
  if(ort_runtime_dlls)
    add_custom_target(onnxruntime-genai-ort-runtime
    COMMAND ${CMAKE_COMMAND} -E make_directory
            "$<TARGET_FILE_DIR:onnxruntime-genai>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ort_runtime_dlls}
            "$<TARGET_FILE_DIR:onnxruntime-genai>"
    DEPENDS ${ort_runtime_dlls}
    COMMAND_EXPAND_LISTS
  )
    add_dependencies(onnxruntime-genai onnxruntime-genai-ort-runtime)
  endif()
endif()

# we keep the shared libraries disconnected on Android as they will come from separate AARs and we don't want to force
# the ORT version to match in both.
if(CMAKE_SYSTEM_NAME STREQUAL "Android" OR CMAKE_SYSTEM_NAME STREQUAL "Linux" OR (CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND (NOT BUILD_APPLE_FRAMEWORK) AND (NOT MAC_CATALYST)))
  add_compile_definitions(_ORT_GENAI_USE_DLOPEN)
else()
  target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} ${ONNXRUNTIME_LIB})
  if(USE_WINML)
    target_link_options(onnxruntime-genai PRIVATE "/DELAYLOAD:${ONNXRUNTIME_LIB}")
  endif()
endif()

if(APPLE)
target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} "-framework Foundation" "-framework CoreML")
endif()


# Build all source files using CUDA as a separate shared library we dynamically load at runtime
if((USE_CUDA OR USE_TRT_RTX) AND CMAKE_CUDA_COMPILER)
  # Suppress nvcc warnings:
  # 1650 = "result of call is not used"
  # 221  = "floating-point value does not fit in required floating-point type"
  # Also suppress deprecated GPU targets warnings for CUDA 12.8+
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=1650>
    $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=221>
    $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/wd4996>
  )

  # nvcc compiles CUDA code with cl.exe, so we need to pass the /Zc:preprocessor option to avoid compilation errors
  if(WIN32 AND MSVC AND MSVC_VERSION GREATER_EQUAL 1925)
    add_compile_options(
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:preprocessor>
    )
  endif()
  
  if(WIN32)
    add_library(onnxruntime-genai-cuda SHARED ${generator_cudalib_srcs} "${GENERATORS_ROOT}/dll/onnxruntime-genai.rc")
    target_compile_definitions(onnxruntime-genai-cuda PRIVATE VERSION_INFO=\"${VERSION_INFO}\")
    target_compile_definitions(onnxruntime-genai-cuda PRIVATE VERSION_MAJOR=${VERSION_MAJOR})
    target_compile_definitions(onnxruntime-genai-cuda PRIVATE VERSION_MINOR=${VERSION_MINOR})
    target_compile_definitions(onnxruntime-genai-cuda PRIVATE VERSION_PATCH=${VERSION_PATCH})
    target_compile_definitions(onnxruntime-genai-cuda PRIVATE VERSION_SUFFIX=${VERSION_SUFFIX})
    target_compile_definitions(onnxruntime-genai-cuda PRIVATE FILE_NAME=\"onnxruntime-genai-cuda.dll\")
  else()
    add_library(onnxruntime-genai-cuda SHARED ${generator_cudalib_srcs})
  endif()
  target_include_directories(onnxruntime-genai-cuda PRIVATE ${ORT_HEADER_DIR})
  target_include_directories(onnxruntime-genai-cuda PRIVATE ${onnxruntime_extensions_SOURCE_DIR}/include)
  target_include_directories(onnxruntime-genai-cuda PRIVATE ${onnxruntime_extensions_SOURCE_DIR}/shared/api)
  target_include_directories(onnxruntime-genai-cuda PRIVATE ${GENERATORS_ROOT})
  target_link_libraries(onnxruntime-genai-cuda PRIVATE cublasLt cublas curand cufft cudart ${CMAKE_DL_LIBS})
  set_target_properties(onnxruntime-genai-cuda PROPERTIES LINKER_LANGUAGE CUDA)
  set_target_properties(onnxruntime-genai-cuda PROPERTIES FOLDER "GenAI")
  # The built-in Qwen3.8 plane (src/qwen4_plane/qwen4_plane.cu) uses std::atomic_ref, which needs C++20; do not rely on
  # the toolchain's default CUDA dialect.
  set_target_properties(onnxruntime-genai-cuda PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  add_dependencies(onnxruntime-genai onnxruntime-genai-cuda)
  source_group(TREE ${GENERATORS_ROOT} FILES ${generator_cudalib_srcs})
  list(APPEND ortgenai_embed_libs "$<TARGET_FILE:onnxruntime-genai-cuda>")
  if(APPLE)
    set_property(TARGET onnxruntime-genai-cuda APPEND_STRING PROPERTY LINK_FLAGS "-Xlinker -exported_symbols_list ${GENERATORS_ROOT}/ep/cuda/exported_symbols.lst")
  elseif(UNIX)
    set_property(TARGET onnxruntime-genai-cuda APPEND_STRING PROPERTY LINK_FLAGS "-Xlinker --version-script=${GENERATORS_ROOT}/ep/cuda/version_script.lds -Xlinker --gc-sections")
  elseif(WIN32)
    set_property(TARGET onnxruntime-genai-cuda APPEND_STRING PROPERTY LINK_FLAGS "-DEF:\"${GENERATORS_ROOT}/ep/cuda/symbols.def\"")
  else()
    message(FATAL_ERROR "${target} unknown platform, need to specify shared library exports for it")
  endif()

  # CUDA data plane of the "qwen4_graph" model type. The sources are compiled into onnxruntime-genai-cuda (see
  # cmake/check_cuda.cmake), which the model uses unless model.qwen4_graph.plane_library names an existing library inside the
  # model folder. ENABLE_QWEN4_PLANE additionally builds that standalone library (on Windows only for the tests, which load
  # it; packages use the built-in plane); it is dlopen-ed, never linked into GenAI, so the core library keeps no cudart
  # dependency.
  if((ENABLE_QWEN4_PLANE OR ENABLE_QWEN38_PLANE) AND (NOT WIN32 OR ENABLE_TESTS))
    if((UNIX AND NOT APPLE) OR WIN32)
      add_library(qwen4_plane SHARED "${GENERATORS_ROOT}/qwen4_plane/qwen4_plane.cu")
      target_link_libraries(qwen4_plane PRIVATE cudart)
      if(ENABLE_TESTS)
        # Fault-injection and counter exports for test/cpp/engine/qwen4_plane_tests.cpp; packages build with ENABLE_TESTS=OFF.
        target_compile_definitions(qwen4_plane PRIVATE QWEN4_PLANE_TEST_HOOKS)
      endif()
      set_target_properties(qwen4_plane PROPERTIES FOLDER "GenAI" WINDOWS_EXPORT_ALL_SYMBOLS ON
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
      if(ENABLE_QWEN38_PLANE)
        # Compatibility shim of the deprecated flag: `qwen38_plane` remains a build target, and it emits the library under
        # its old name (libqwen38_plane.so / qwen38_plane.dll) beside qwen4_plane. Both files are the same qwen4 plane, so
        # packages with the renamed core can keep the old filename; old qwen38 cores cannot load its qwen4 exports.
        # Migrate to ENABLE_QWEN4_PLANE, the qwen4_plane
        # target and libqwen4_plane.so / qwen4_plane.dll (see tools/python/qwen4/README.md).
        message(DEPRECATION "ENABLE_QWEN38_PLANE is deprecated; use ENABLE_QWEN4_PLANE and the qwen4_plane target.")
        set(QWEN38_PLANE_LEGACY_FILE
            "${CMAKE_SHARED_LIBRARY_PREFIX}qwen38_plane${CMAKE_SHARED_LIBRARY_SUFFIX}")
        add_custom_target(qwen38_plane ALL
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:qwen4_plane>"
                  "$<TARGET_FILE_DIR:qwen4_plane>/${QWEN38_PLANE_LEGACY_FILE}"
          COMMENT "Emitting ${QWEN38_PLANE_LEGACY_FILE} (deprecated name of the qwen4_plane library)"
          VERBATIM)
        add_dependencies(qwen38_plane qwen4_plane)
        set_target_properties(qwen38_plane PROPERTIES FOLDER "GenAI")
      endif()
    else()
      message(WARNING "ENABLE_QWEN4_PLANE is only supported on Linux and Windows; skipping the qwen4_plane target.")
    endif()
  endif()
endif()


if(USE_GUIDANCE)
  target_include_directories(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} $<BUILD_INTERFACE:${llguidance_SOURCE_DIR}/parser/>)
  target_link_libraries(${ORTGENAI_COMPILE_TARGET} PRIVATE llguidance)
  if (WIN32)
    # bcrypt is needed for the rust std lib
    target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} bcrypt)
  endif()
  if(MSVC)
    # The Rust llguidance static library is always compiled against the release MSVC CRT
    # (Rust has no debug CRT concept). The .lib embeds /DEFAULTLIB directives for the release
    # CRT and /NODEFAULTLIB directives that suppress the debug CRT (msvcrtd, ucrtd, vcruntimed).
    # In Debug builds, C++ code (e.g. onnxruntime-extensions) is compiled with /MDd and references
    # debug-only CRT functions like _CrtDbgReport (in ucrtd.lib). Because the Rust .lib suppresses
    # ucrtd.lib via its embedded /NODEFAULTLIB, _CrtDbgReport becomes unresolved.
    #
    # Fix: explicitly add the debug CRT import libraries in Debug builds. Explicitly specified
    # libraries are not affected by /NODEFAULTLIB directives (those only suppress /DEFAULTLIB
    # auto-linking). Also suppress the conflicting release CRT to avoid LNK4098 warnings.
    # PUBLIC/INTERFACE so any binary linking the object library (the shared lib and white-box tests)
    # gets the same fixups.
    target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE}
      $<$<CONFIG:Debug>:msvcrtd.lib>
      $<$<CONFIG:Debug>:ucrtd.lib>
      $<$<CONFIG:Debug>:vcruntimed.lib>
    )
    target_link_options(${ORTGENAI_COMPILE_TARGET} INTERFACE
      $<$<CONFIG:Debug>:/NODEFAULTLIB:msvcrt.lib>
      $<$<CONFIG:Debug>:/NODEFAULTLIB:ucrt.lib>
      $<$<CONFIG:Debug>:/NODEFAULTLIB:vcruntime.lib>
      $<$<CONFIG:Debug>:/NODEFAULTLIB:libcmt.lib>
      $<$<CONFIG:Debug>:/NODEFAULTLIB:libucrt.lib>
      $<$<CONFIG:Debug>:/NODEFAULTLIB:libvcruntime.lib>
    )
  endif()
endif()

if(CMAKE_GENERATOR_TOOLSET MATCHES "Visual Studio")
  target_compile_options(${ORTGENAI_COMPILE_TARGET} PRIVATE "/sdl")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set_target_properties(${ORTGENAI_COMPILE_TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} dl)  # For dlopen & co
endif()

if(USE_DML)
  list(APPEND ortgenai_embed_libs "${D3D12_LIB_DIR}/D3D12Core.dll")
  target_include_directories(${ORTGENAI_COMPILE_TARGET} PRIVATE $<TARGET_PROPERTY:${WIL_TARGET},INTERFACE_INCLUDE_DIRECTORIES>)
  target_include_directories(${ORTGENAI_COMPILE_TARGET} PRIVATE $<TARGET_PROPERTY:${DIRECTX_HEADERS_TARGET},INTERFACE_INCLUDE_DIRECTORIES>/directx)
  target_include_directories(${ORTGENAI_COMPILE_TARGET} PRIVATE $<TARGET_PROPERTY:${DIRECTX_HEADERS_TARGET},INTERFACE_INCLUDE_DIRECTORIES>)
  target_include_directories(${ORTGENAI_COMPILE_TARGET} PRIVATE ${DML_HEADER_DIR})
  target_include_directories(${ORTGENAI_COMPILE_TARGET} PRIVATE ${D3D12_HEADER_DIR})
  target_link_directories(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} ${DML_LIB_DIR})
  target_link_directories(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} ${D3D12_LIB_DIR})
  target_link_libraries(${ORTGENAI_COMPILE_TARGET} ${ORTGENAI_USAGE_SCOPE} d3d12.lib dxcore.lib dxguid.lib dxgi.lib)

  get_filename_component(PACKAGES_DIR ${CMAKE_CURRENT_BINARY_DIR}/_deps ABSOLUTE)
  set(DXC_PACKAGE_DIR ${PACKAGES_DIR}/Microsoft.Direct3D.DXC.1.7.2308.12)
  set(PACKAGES_CONFIG ${PROJECT_SOURCE_DIR}/packages.config)
  find_program(NUGET_PATH NAMES nuget nuget.exe REQUIRED)
  set(NUGET_RESTORE_COMMAND
    "${NUGET_PATH}" restore
    "${PACKAGES_CONFIG}"
    -PackagesDirectory "${PACKAGES_DIR}"
  )
  if(NUGET_PACKAGE_SOURCE)
    list(APPEND NUGET_RESTORE_COMMAND -Source "${NUGET_PACKAGE_SOURCE}")
  endif()
  if(NUGET_CONFIG_FILE)
    list(APPEND NUGET_RESTORE_COMMAND -ConfigFile "${NUGET_CONFIG_FILE}")
  endif()
  list(APPEND NUGET_RESTORE_COMMAND -NonInteractive)

  add_custom_command(
    OUTPUT
    ${DXC_PACKAGE_DIR}/build/native/bin/x64/dxc.exe
    DEPENDS
    ${PACKAGES_CONFIG}
    COMMAND ${NUGET_RESTORE_COMMAND}
    VERBATIM
  )

  add_custom_target(
    RESTORE_PACKAGES ALL
    DEPENDS
    ${DXC_PACKAGE_DIR}/build/native/bin/x64/dxc.exe
  )

  add_dependencies(${ORTGENAI_COMPILE_TARGET} RESTORE_PACKAGES)
endif()

if(ANDROID)
  # strip the binary if it's not a build with debug info
  set_target_properties(onnxruntime-genai PROPERTIES LINK_FLAGS_RELEASE -s)
  set_target_properties(onnxruntime-genai PROPERTIES LINK_FLAGS_MINSIZEREL -s)

  # Build shared libraries with support for 16 KB page size on Android
  # https://source.android.com/docs/core/architecture/16kb-page-size/16kb#build-lib-16kb-alignment
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-z,max-page-size=16384")
  set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} -Wl,-z,max-page-size=16384")
endif()

if(ENABLE_TESTS)
  message("------------------Enabling tests------------------")
  add_subdirectory("${REPO_ROOT}/test")
endif()

if(ENABLE_PYTHON)
  message("------------------Enabling Python Wheel------------------")
  add_subdirectory("${SRC_ROOT}/python")
endif()

if (ENABLE_JAVA)
  message("------------------Enabling Java Jar------------------")
  add_subdirectory("${SRC_ROOT}/java")
endif()

if(ENABLE_MODEL_BENCHMARK)
  message("------------------Enabling model benchmark------------------")
  add_subdirectory("${REPO_ROOT}/benchmark/c")
endif()

if(ENABLE_ENGINE_BENCHMARK)
  message("------------------Enabling engine benchmark------------------")
  add_subdirectory("${REPO_ROOT}/benchmark/engine")
endif()

# Have visual studio put all files into one single folder vs the default split of header files into a separate folder
source_group(TREE ${GENERATORS_ROOT} FILES ${generator_srcs})

include(cmake/package.cmake)
