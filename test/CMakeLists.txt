include(${CMAKE_SOURCE_DIR}/cmake/cxx_standard.cmake)

# Add an option to enable/disable CUDA kernel tests. This option is ON by default
# if building on non-Windows platform with CUDA available, and OFF otherwise.
cmake_dependent_option(ENABLE_CUDA_KERNEL_TESTS "Build cuda kernel tests" ON "USE_CUDA;CMAKE_CUDA_COMPILER" OFF)

# unit tests program
add_executable(unit_tests)

file(GLOB test_srcs CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/*.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/*.cpp"
)

# Keep tests with dedicated white-box executables out of the public-API unit_tests target.
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/audio_speech_validation_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cpu_cast_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/dflash2_config_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/environment-tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/kv_cache_tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm2_audio_frames_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/position_inputs_tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm2_vl_image_geometry_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm3_audio_processor_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm3_vl_image_processor_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/marian_shortlist_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/multi_modal_device_placement_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/nemotron_omni_image_grid_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/nemotron_omni_pipeline_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/parallel_performance_tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/parallel_preprocessing_tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/parallel_utils_tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/model_package_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/mtp_config_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/qwen2vl_position_inputs_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/shared_initializers_test.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/reinit_tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/search_checkpoint_tests.cpp")
list(REMOVE_ITEM test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/cpp/state_graph_capture_tests.cpp")

if(USE_CUDA AND CMAKE_CUDA_COMPILER AND ENABLE_CUDA_KERNEL_TESTS)
  message(STATUS "Including CUDA kernel tests in the build.")
  file(GLOB cuda_kernel_test_srcs CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cuda_kernel/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cuda_kernel/*.cpp"
  )
  target_sources(unit_tests PRIVATE ${test_srcs} ${generator_cudalib_srcs} ${cuda_kernel_test_srcs})
  # Enable STABLE_TOPK in Windows so that we have test coverage for stable sort.
  if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    message(STATUS "Enable STABLE_TOPK in CUDA kernel tests.")
    target_compile_definitions(unit_tests PRIVATE STABLE_TOPK)
  endif()
  target_compile_definitions(unit_tests PRIVATE ORTGENAI_CUDA_ADDON_COMPILATION)
else()
  target_sources(unit_tests PRIVATE ${test_srcs})
endif()

target_include_directories(unit_tests PRIVATE
  ${ORT_HEADER_DIR}
  ${onnxruntime_extensions_SOURCE_DIR}/shared/api
  ${CMAKE_SOURCE_DIR}/src
)

target_link_directories(unit_tests PRIVATE ${ORT_LIB_DIR})
target_link_libraries(unit_tests PRIVATE
  onnxruntime-genai
  onnxruntime_extensions
  GTest::gtest
)
set_target_properties(unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
)

if(NOT (CMAKE_SYSTEM_NAME STREQUAL "Android" OR CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME STREQUAL "Darwin"))
  target_link_libraries(unit_tests PRIVATE ${ONNXRUNTIME_LIB})
endif()

if(USE_CUDA AND CMAKE_CUDA_COMPILER AND ENABLE_CUDA_KERNEL_TESTS)
  target_link_libraries(unit_tests PRIVATE cublasLt cublas curand cufft cudart)
  set_target_properties(unit_tests PROPERTIES LINKER_LANGUAGE CUDA)
  add_dependencies(unit_tests onnxruntime-genai-cuda)

  # Header-only helper regression tests: no GenAI/ORT dependency or production CUDA rebuild.
  foreach(warp_sort_target IN ITEMS cuda_warp_sort_tests cuda_warp_sort_stable_tests)
    add_executable(${warp_sort_target} "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cuda_kernel/warp_sort_tests.cu")
    target_include_directories(${warp_sort_target} PRIVATE
      "${CMAKE_SOURCE_DIR}/src"
      "${CMAKE_SOURCE_DIR}/src/ep/cuda"
    )
    target_link_libraries(${warp_sort_target} PRIVATE GTest::gtest_main cudart)
    set_target_properties(${warp_sort_target} PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON FOLDER "Tests")
    target_compile_options(${warp_sort_target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>")
    add_test(NAME ${warp_sort_target} COMMAND ${warp_sort_target})
  endforeach()
  target_compile_definitions(cuda_warp_sort_stable_tests PRIVATE STABLE_TOPK)

  # These tests exercise the internal BatchedSampler interface, so keep them out of unit_tests,
  # which deliberately links only the public shared-library API.
  add_executable(cuda_batched_sampler_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cuda_batched_sampler_tests/cuda_batched_sampler_tests.cpp")
  target_include_directories(cuda_batched_sampler_tests PRIVATE
    ${ORT_HEADER_DIR}
    ${onnxruntime_extensions_SOURCE_DIR}/shared/api
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
  )
  target_link_libraries(cuda_batched_sampler_tests PRIVATE
    onnxruntime-genai-obj
    GTest::gtest
    cudart
  )
  add_dependencies(cuda_batched_sampler_tests onnxruntime-genai)
  set_target_properties(cuda_batched_sampler_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
    FOLDER "Tests"
    LINKER_LANGUAGE CUDA
  )
  if(NOT MSVC)
    target_compile_options(cuda_batched_sampler_tests PRIVATE "-fvisibility=hidden")
  endif()
  add_test(NAME CudaBatchedSamplerTests COMMAND cuda_batched_sampler_tests)

  # Runs the Engine's DFlash 2 / LiLiCorr drafter against a real exported drafter (skipped without LILICORR_TEST_DIR).
  add_executable(lilicorr_drafter_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lilicorr_drafter_tests/lilicorr_drafter_tests.cpp")
  target_include_directories(lilicorr_drafter_tests PRIVATE
    ${ORT_HEADER_DIR}
    ${onnxruntime_extensions_SOURCE_DIR}/shared/api
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
  )
  target_link_libraries(lilicorr_drafter_tests PRIVATE
    onnxruntime-genai-obj
    GTest::gtest
  )
  add_dependencies(lilicorr_drafter_tests onnxruntime-genai)
  set_target_properties(lilicorr_drafter_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
    FOLDER "Tests"
  )
  if(NOT MSVC)
    target_compile_options(lilicorr_drafter_tests PRIVATE "-fvisibility=hidden")
  endif()
  add_test(NAME LiLiCorrDrafterTests COMMAND lilicorr_drafter_tests)
endif()

set(TEST_MODEL_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/models/")

add_compile_definitions(MODEL_PATH="${TEST_MODEL_SRC_DIR}")
set_target_properties(unit_tests PROPERTIES FOLDER "Tests")
get_target_property(all_test_srcs unit_tests SOURCES)
source_group(TREE ${PROJECT_SOURCE_DIR} FILES ${all_test_srcs})
set_property(DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT unit_tests)

# Hide symbols by default, so that shared libraries don't link to our redirected symbols (leads to infinite loops)
if (NOT MSVC)
  target_compile_options(unit_tests PRIVATE "-fvisibility=hidden")
endif()

# VitisAIDeviceTests depend on what their process did first (registering the EP library, making the RMM allocator), so
# each runs in its own process. UnitTests skips them all, so the list below must name every one of them.
add_test(NAME UnitTests COMMAND unit_tests --gtest_filter=-VitisAIDeviceTests.*)
foreach(vitisai_device_test LaterLoadOnAnotherNpuIsRejected LoadRetriesFindingTheEpLibrary
                            MarianRejectsCpuEncoderWithRyzenAIModeDecoder UnregisterAfterModelDestroyed
                            UnregisterAfterFailedLoad UnregisterWhileModelLoadedIsRefused
                            UnregisterDuringSetupIsRefused UnregisterBeforeSetupFailsTheLoad
                            UnregisterWhilePipelineModelLoadedIsRefused PipelineWithRyzenAIModePrimaryOptionsGenerates
                            UnregisterNotBlockedByClearedProvider)
  add_test(NAME VitisAIDeviceTests.${vitisai_device_test}
           COMMAND unit_tests --gtest_filter=VitisAIDeviceTests.${vitisai_device_test})
endforeach()

if(APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID)
  add_test(NAME SharedLibraryExports
    COMMAND ${CMAKE_COMMAND}
      "-DLIBRARY=$<TARGET_FILE:onnxruntime-genai>"
      "-DNM=${CMAKE_NM}"
      "-DAPI_HEADER=${CMAKE_SOURCE_DIR}/src/ort_genai_c.h"
      "-DAPPLE_EXPORTS=${APPLE}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check-shared-library-exports.cmake")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_library(export_isolation_dependency STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/export-isolation/dependency.cpp")
  set_target_properties(export_isolation_dependency PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(export_isolation_fixture SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/export-isolation/fixture.cpp")
  target_link_libraries(export_isolation_fixture PRIVATE export_isolation_dependency)
  ortgenai_configure_shared_library_exports(export_isolation_fixture)
  add_test(NAME SharedLibraryArchiveExports
    COMMAND ${CMAKE_COMMAND}
      "-DLIBRARY=$<TARGET_FILE:export_isolation_fixture>"
      "-DNM=${CMAKE_NM}"
      "-DAPI_HEADER=${CMAKE_CURRENT_SOURCE_DIR}/cmake/export-isolation/fixture.h"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check-shared-library-exports.cmake")
  add_executable(export_isolation_runtime
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/export-isolation/runtime.cpp")
  target_link_libraries(export_isolation_runtime PRIVATE export_isolation_fixture)
  add_test(NAME SharedLibraryArchiveRuntime COMMAND export_isolation_runtime)
endif()

add_executable(telemetry_helpers_tests
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/telemetry/telemetry_helpers_tests.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/telemetry/telemetry_environment_tests.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/telemetry/telemetry_redaction_tests.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/environment-tests.cpp"
  "${CMAKE_SOURCE_DIR}/src/models/env_utils.cpp")
target_include_directories(telemetry_helpers_tests PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
target_link_libraries(telemetry_helpers_tests PRIVATE GTest::gtest)
set_target_properties(telemetry_helpers_tests PROPERTIES
  FOLDER "Tests"
)
add_test(NAME TelemetryHelpersTests COMMAND telemetry_helpers_tests)

# Standalone shutdown / re-initialization tests. Isolated in their own executable because they call
# OgaShutdown(), which resets process-global GenAI state (env, device interfaces, add-on libraries,
# registered plugin EPs). Keeping them out of unit_tests avoids any coupling to test order. This
# binary links the genai OBJECT library (not the shared DLL) so it can call internal genai symbols
# (e.g. GetDeviceInterface) directly for white-box coverage; unit_tests deliberately stays on the
# public API via the shared library.
add_executable(reinit_tests "${CMAKE_CURRENT_SOURCE_DIR}/cpp/reinit_tests.cpp")
target_include_directories(reinit_tests PRIVATE
  ${ORT_HEADER_DIR}
  ${onnxruntime_extensions_SOURCE_DIR}/shared/api
  ${CMAKE_SOURCE_DIR}/src
)
# onnxruntime-genai-obj provides genai's objects and its PUBLIC usage requirements (ORT + extensions
# include dirs; extensions / ORT / Threads link libs), so those are inherited here.
target_link_libraries(reinit_tests PRIVATE
  onnxruntime-genai-obj
  GTest::gtest
)
# The shared library stages the ORT runtime (onnxruntime.dll) and the CUDA add-on next to itself;
# depend on it so those are present in reinit_tests' output directory at run time.
add_dependencies(reinit_tests onnxruntime-genai)
set_target_properties(reinit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
    FOLDER "Tests"
)
if (NOT MSVC)
  target_compile_options(reinit_tests PRIVATE "-fvisibility=hidden")
endif()

add_test(NAME ReInitTests COMMAND reinit_tests)
add_executable(parallel_preprocessing_tests
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/parallel_performance_tests.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/parallel_preprocessing_tests.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/parallel_utils_tests.cpp")
target_include_directories(parallel_preprocessing_tests PRIVATE
  ${ORT_HEADER_DIR}
  ${onnxruntime_extensions_SOURCE_DIR}/shared/api
  ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(parallel_preprocessing_tests PRIVATE
  onnxruntime-genai-obj
  GTest::gtest
)
add_dependencies(parallel_preprocessing_tests onnxruntime-genai)
set_target_properties(parallel_preprocessing_tests PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
  FOLDER "Tests"
)
if(NOT MSVC)
  target_compile_options(parallel_preprocessing_tests PRIVATE "-fvisibility=hidden")
endif()
add_test(NAME ParallelPreprocessingTests
  COMMAND parallel_preprocessing_tests --gtest_filter=-ParallelPerformanceTests.*)
option(ENABLE_PREPROCESSING_PERFORMANCE_TESTS
  "Register preprocessing timing checks; requires an idle, known CPU setup" OFF)
if(ENABLE_PREPROCESSING_PERFORMANCE_TESTS)
  add_test(NAME ParallelPreprocessingPerformanceTests
    COMMAND parallel_preprocessing_tests --gtest_filter=ParallelPerformanceTests.*)
  set_tests_properties(ParallelPreprocessingPerformanceTests PROPERTIES LABELS "performance")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/telemetry-shutdown-tests.cmake")

add_executable(kv_cache_unit_tests "${CMAKE_CURRENT_SOURCE_DIR}/cpp/kv_cache_tests.cpp")
target_include_directories(kv_cache_unit_tests PRIVATE
  ${ORT_HEADER_DIR}
  ${onnxruntime_extensions_SOURCE_DIR}/shared/api
  ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(kv_cache_unit_tests PRIVATE
  onnxruntime-genai-obj
  GTest::gtest
)
add_dependencies(kv_cache_unit_tests onnxruntime-genai)
set_target_properties(kv_cache_unit_tests PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
  FOLDER "Tests"
)
if (NOT MSVC)
  target_compile_options(kv_cache_unit_tests PRIVATE "-fvisibility=hidden")
endif()
add_test(NAME KvCacheUnitTests COMMAND kv_cache_unit_tests)
# Cast tests call CreateCpuInterface, which is not part of the public shared-library API.
add_executable(cpu_cast_tests "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cpu_cast_test.cpp")
target_include_directories(cpu_cast_tests PRIVATE
  ${ORT_HEADER_DIR}
  ${onnxruntime_extensions_SOURCE_DIR}/shared/api
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
target_link_libraries(cpu_cast_tests PRIVATE
  onnxruntime-genai-obj
  GTest::gtest
)
add_dependencies(cpu_cast_tests onnxruntime-genai)
set_target_properties(cpu_cast_tests PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
  FOLDER "Tests"
)
if (NOT MSVC)
  target_compile_options(cpu_cast_tests PRIVATE "-fvisibility=hidden")
endif()
add_test(NAME CpuCastTests COMMAND cpu_cast_tests)

if (ENABLE_TELEMETRY AND NOT ANDROID AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  if (WIN32)
    set(telemetry_device_info_test_source "device-info-windows-tests.cpp")
  else()
    set(telemetry_device_info_test_source "device_info_tests.cpp")
  endif()
  add_executable(telemetry_device_info_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/telemetry/${telemetry_device_info_test_source}")
  target_include_directories(telemetry_device_info_tests PRIVATE
    ${ORT_HEADER_DIR}
    ${onnxruntime_extensions_SOURCE_DIR}/shared/api
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
  )
  target_link_libraries(telemetry_device_info_tests PRIVATE
    onnxruntime-genai-obj
    GTest::gtest
  )
  if (WIN32)
    target_link_libraries(telemetry_device_info_tests PRIVATE advapi32)
  endif()
  add_dependencies(telemetry_device_info_tests onnxruntime-genai)
  set_target_properties(telemetry_device_info_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
    FOLDER "Tests"
  )
  if(NOT MSVC)
    target_compile_options(telemetry_device_info_tests PRIVATE "-fvisibility=hidden")
  endif()
  add_test(NAME TelemetryDeviceInfoTests COMMAND telemetry_device_info_tests)
endif()

# Dedicated white-box unit tests for the continuous-batching Engine. Like reinit_tests, this binary
# links the genai OBJECT library (not the public shared DLL) so it can exercise internal Engine
# types (Block/BlockPool, the scheduler, cache manager, model executor, and Request invariants)
# directly. It is kept separate from unit_tests so that internal test-only fakes/helpers do not leak
# into the public-API suite and Engine failures are attributable to Engine correctness.
# It hosts pure unit tests (no model, no ONNX session, no GPU) alongside component
# tests that mint requests from a tiny CPU fixture model; the fixture model only loads and never
# runs the graph, so the suite still needs no GPU and no real inference.
# Extensions populates JSON without adding its CMake subdirectory or target.
FetchContent_GetProperties(nlohmann_json)

file(GLOB engine_unit_test_srcs CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/engine/*.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/engine/*.cpp"
)
list(APPEND engine_unit_test_srcs
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/position_inputs_tests.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/audio_speech_validation_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/dflash2_config_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/mtp_config_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/model_package_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm2_audio_frames_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm2_vl_image_geometry_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm3_audio_processor_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/lfm3_vl_image_processor_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/marian_shortlist_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/multi_modal_device_placement_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/nemotron_omni_image_grid_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/nemotron_omni_pipeline_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/qwen2vl_position_inputs_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/search_checkpoint_tests.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/shared_initializers_test.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/state_graph_capture_tests.cpp"
)
add_executable(engine_unit_tests ${engine_unit_test_srcs})
target_include_directories(engine_unit_tests PRIVATE
  ${ORT_HEADER_DIR}
  ${onnxruntime_extensions_SOURCE_DIR}/shared/api
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp
  "${nlohmann_json_SOURCE_DIR}/include"
)
# onnxruntime-genai-obj propagates its PUBLIC usage requirements (ORT + extensions include dirs and
# link libs), so those are inherited here.
target_link_libraries(engine_unit_tests PRIVATE
  onnxruntime-genai-obj
  GTest::gtest
)
# The shared library stages the ORT runtime (and CUDA add-on) next to itself; depend on it so those
# are present in engine_unit_tests' output directory at run time.
add_dependencies(engine_unit_tests onnxruntime-genai)
if(USE_CUDA AND CMAKE_CUDA_COMPILER AND ENABLE_CUDA_KERNEL_TESTS)
  target_compile_definitions(engine_unit_tests PRIVATE ORTGENAI_TEST_CUDA_GRAPHS=1)
  target_include_directories(engine_unit_tests PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(engine_unit_tests PRIVATE cudart)
  set_target_properties(engine_unit_tests PROPERTIES LINKER_LANGUAGE CUDA)
endif()
set(CUSTOM_OPS_TEST_LIB_DIR "${CMAKE_CURRENT_BINARY_DIR}/custom_ops_test_libs")
foreach(custom_ops_test_tag IN ITEMS first second)
  set(custom_ops_test_target "custom_ops_test_${custom_ops_test_tag}")
  add_library(${custom_ops_test_target} SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/engine/custom_ops_test_lib/custom_ops_test_lib.cpp")
  target_include_directories(${custom_ops_test_target} PRIVATE ${ORT_HEADER_DIR})
  target_compile_definitions(${custom_ops_test_target} PRIVATE
    ORTGENAI_TEST_CUSTOM_OPS_TAG="${custom_ops_test_tag}")
  set_target_properties(${custom_ops_test_target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CUSTOM_OPS_TEST_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CUSTOM_OPS_TEST_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CUSTOM_OPS_TEST_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CUSTOM_OPS_TEST_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CUSTOM_OPS_TEST_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CUSTOM_OPS_TEST_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CUSTOM_OPS_TEST_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CUSTOM_OPS_TEST_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_MINSIZEREL "${CUSTOM_OPS_TEST_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CUSTOM_OPS_TEST_LIB_DIR}"
    FOLDER "Tests"
  )
  if (NOT MSVC)
    target_compile_options(${custom_ops_test_target} PRIVATE "-fvisibility=hidden")
  endif()
endforeach()
target_compile_definitions(engine_unit_tests PRIVATE
  ORTGENAI_TEST_CUSTOM_OPS_LIB_DIR="${CUSTOM_OPS_TEST_LIB_DIR}"
  ORTGENAI_TEST_CUSTOM_OPS_FIRST_FILENAME="$<TARGET_FILE_NAME:custom_ops_test_first>"
  ORTGENAI_TEST_CUSTOM_OPS_SECOND_FILENAME="$<TARGET_FILE_NAME:custom_ops_test_second>"
)
add_dependencies(engine_unit_tests custom_ops_test_first custom_ops_test_second)
# A plane library as it shipped before the INT8 embedding table and INT8 PLE shards (no qwen4_plane_capabilities export), for
# the loader tests in qwen4_plane_tests.cpp: it does no GPU work, so they need neither CUDA nor ENABLE_QWEN4_PLANE.
add_library(qwen4_legacy_plane_test_lib SHARED
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/engine/qwen4_legacy_plane_lib/qwen4_legacy_plane_lib.cpp")
target_include_directories(qwen4_legacy_plane_test_lib PRIVATE ${CMAKE_SOURCE_DIR}/src)
set_target_properties(qwen4_legacy_plane_test_lib PROPERTIES FOLDER "Tests")
if (NOT MSVC)
  target_compile_options(qwen4_legacy_plane_test_lib PRIVATE "-fvisibility=hidden")
endif()
target_compile_definitions(engine_unit_tests PRIVATE
  ORTGENAI_TEST_QWEN4_LEGACY_PLANE_LIB_PATH="$<TARGET_FILE:qwen4_legacy_plane_test_lib>"
)
add_dependencies(engine_unit_tests qwen4_legacy_plane_test_lib)
if(TARGET qwen4_plane)
  target_compile_definitions(engine_unit_tests PRIVATE
    ORTGENAI_TEST_QWEN4_PLANE_LIB_PATH="$<TARGET_FILE:qwen4_plane>"
  )
  add_dependencies(engine_unit_tests qwen4_plane)
endif()
if(TARGET qwen38_plane)
  # The deprecated ENABLE_QWEN38_PLANE flag also emits the plane under its old file name (see the qwen38_plane target).
  target_compile_definitions(engine_unit_tests PRIVATE
    ORTGENAI_TEST_QWEN38_PLANE_LIB_PATH="$<TARGET_FILE_DIR:qwen4_plane>/${QWEN38_PLANE_LEGACY_FILE}"
  )
  add_dependencies(engine_unit_tests qwen38_plane)
endif()
# The plane is compiled into onnxruntime-genai-cuda as well, and the built-in lookup of Qwen4Plane (an empty library path) loads
# that library from beside the module that holds the loader, which is this binary: the loader test is expected to load it
# exactly when the target is part of the build.
if(TARGET onnxruntime-genai-cuda)
  target_compile_definitions(engine_unit_tests PRIVATE
    ORTGENAI_TEST_GENAI_CUDA_LIB_PATH="$<TARGET_FILE:onnxruntime-genai-cuda>"
  )
  add_dependencies(engine_unit_tests onnxruntime-genai-cuda)
endif()
set_target_properties(engine_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:onnxruntime-genai>"
    FOLDER "Tests"
)
if (NOT MSVC)
  target_compile_options(engine_unit_tests PRIVATE "-fvisibility=hidden")
endif()

add_test(NAME EngineUnitTests COMMAND engine_unit_tests)
set_tests_properties(EngineUnitTests PROPERTIES LABELS "engine;unit")

# Keep the legacy add-on beside its own executable, never beside the production CUDA add-on.
# This exercises the real version gate without CUDA or a device.
if(WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(device_interface_test_dir "${CMAKE_CURRENT_BINARY_DIR}/device_interface_version/$<CONFIG>")
  add_library(legacy_device_interface_test_addon SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/device_interface_version_tests/legacy_cuda_addon.cpp")
  set_target_properties(legacy_device_interface_test_addon PROPERTIES
    OUTPUT_NAME "onnxruntime-genai-cuda"
    RUNTIME_OUTPUT_DIRECTORY "${device_interface_test_dir}"
    LIBRARY_OUTPUT_DIRECTORY "${device_interface_test_dir}"
    ARCHIVE_OUTPUT_DIRECTORY "${device_interface_test_dir}"
    FOLDER "Tests"
  )
  add_executable(device_interface_version_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/device_interface_version_tests/device_interface_version_tests.cpp")
  target_include_directories(device_interface_version_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
  )
  target_link_libraries(device_interface_version_tests PRIVATE
    onnxruntime-genai-obj
    GTest::gtest
    legacy_device_interface_test_addon
  )
  set_target_properties(device_interface_version_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${device_interface_test_dir}"
    FOLDER "Tests"
  )
  if(NOT MSVC)
    target_compile_options(legacy_device_interface_test_addon PRIVATE "-fvisibility=hidden")
    target_compile_options(device_interface_version_tests PRIVATE "-fvisibility=hidden")
  endif()
  file(GLOB device_interface_test_ort_libraries
    "${ORT_LIB_DIR}/*.dll" "${ORT_LIB_DIR}/*.so*" "${ORT_LIB_DIR}/*.dylib")
  if(device_interface_test_ort_libraries)
    add_custom_command(TARGET device_interface_version_tests POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${device_interface_test_ort_libraries} "$<TARGET_FILE_DIR:device_interface_version_tests>"
      COMMAND_EXPAND_LISTS
    )
  endif()
  add_test(NAME DeviceInterfaceVersionTests COMMAND device_interface_version_tests)
  set_tests_properties(DeviceInterfaceVersionTests PROPERTIES LABELS "engine;unit")
endif()

# Seed the same observation on every platform; Windows cannot set an oversized environment value.
set(gamma_modes Default Override Seeded)
if(NOT WIN32)
  list(APPEND gamma_modes Oversized)
endif()
foreach(mode IN LISTS gamma_modes)
  string(TOLOWER "${mode}" gamma_mode)
  add_test(NAME DFlash2AdaptiveGamma${mode}
      COMMAND engine_unit_tests --gtest_brief=0 --gtest_repeat=1 --gtest_filter=Dflash2ConfigTest.AdaptiveDraftWidthProposalCountsAnchorAtContextThreshold)
  set_tests_properties(DFlash2AdaptiveGamma${mode} PROPERTIES
      LABELS "engine;unit"
      # Fail fast instead of waiting for the CTest default timeout if a proposal hangs.
      TIMEOUT 60
      ENVIRONMENT "ORTGENAI_TEST_DFLASH2_GAMMA_MODE=${gamma_mode}"
      ENVIRONMENT_MODIFICATION "ORTGENAI_DFLASH2_ADAPTIVE_GAMMA=unset:"
      FAIL_REGULAR_EXPRESSION "\\[  SKIPPED \\];Running 0 tests"
  )
endforeach()
