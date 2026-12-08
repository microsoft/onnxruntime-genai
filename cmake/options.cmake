include(CMakeDependentOption)

# features
option(USE_CUDA "Build with CUDA support" ON)
option(USE_TRT_RTX "Build with TensorRT-RTX support" OFF)
option(USE_DML "Build with DML support" OFF)
option(USE_WINML "Build with WinML support" OFF)
option(USE_GUIDANCE "Build with guidance support" OFF)
option(ENABLE_MSVC_SPECTRE "Enable MSVC Spectre variant 1 mitigations" ON)
set(NUGET_PACKAGE_SOURCE "" CACHE STRING "Override the NuGet package source used by the build")
set(NUGET_CONFIG_FILE "" CACHE FILEPATH "Use a custom NuGet configuration file")

# bindings
option(ENABLE_JAVA "Build the Java API." OFF)
cmake_dependent_option(PUBLISH_JAVA_MAVEN_LOCAL "Publish Java artifacts to local Maven repo" OFF "ENABLE_JAVA" ON)
option(ENABLE_PYTHON "Build the Python API." ON)
cmake_dependent_option(BUILD_WHEEL "Build the python wheel" ON "ENABLE_PYTHON" OFF)

# testing
option(ENABLE_TESTS "Enable tests" ON)
option(TEST_PHI2 "Enable tests for Phi-2" OFF)
option(TEST_QWEN_2_5 "Enable tests for Qwen-2.5 0.5B" OFF)

# performance
option(ENABLE_MODEL_BENCHMARK "Build model benchmark program" ON)
option(ENABLE_ENGINE_BENCHMARK "Build the GenAI engine benchmark program" OFF)
option(ENABLE_QWEN4_PLANE "Build libqwen4_plane, the CUDA data plane of the qwen4_graph model type (Linux and Windows, CUDA only)" OFF)
option(ENABLE_QWEN38_PLANE "Deprecated alias for ENABLE_QWEN4_PLANE" OFF)

# diagnostics
option(ENABLE_TRACING "Enable recording of tracing data" OFF)

# telemetry
if(CMAKE_SYSTEM_NAME STREQUAL "AIX" OR MAC_CATALYST)
  option(ENABLE_TELEMETRY "Enable telemetry data collection via 1DS SDK" OFF)
else()
  option(ENABLE_TELEMETRY "Enable telemetry data collection via 1DS SDK" ON)
endif()
set(ORTGENAI_TELEMETRY_TENANT_TOKEN "" CACHE STRING "Override the compiled-in 1DS telemetry ingestion token")
