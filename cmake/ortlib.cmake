# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if(USE_WINML)
  message(STATUS "----- Building with WinML support ----- ")

  if(NOT DEFINED WINML_SDK_VERSION OR WINML_SDK_VERSION STREQUAL "")
    #set(WINML_SDK_VERSION "2.1.1")
    # message(STATUS "WINML_SDK_VERSION not set, defaulting to ${WINML_SDK_VERSION}")
    message(FATAL_ERROR "WINML_SDK_VERSION must be set when USE_WINML=ON. Configure CMake with -DWINML_SDK_VERSION=<version>.")
  endif()

  string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" _winml_generator_platform)
  if(_winml_generator_platform STREQUAL "x64")
      set(ORT_PLATFORM "x64")
  elseif(_winml_generator_platform STREQUAL "arm64" OR _winml_generator_platform STREQUAL "arm64x")
      set(ORT_PLATFORM "arm64")
  elseif(_winml_generator_platform STREQUAL "arm64ec")
      set(ORT_PLATFORM "arm64ec")
  else()
      message(FATAL_ERROR "Unsupported platform for GenAI: ${CMAKE_GENERATOR_PLATFORM}")
      return()
  endif()

  include(cmake/nuget.cmake)

  # We could have this as a variable in the build pipeline...
  install_nuget_package(
    Microsoft.Windows.AI.MachineLearning
    ${WINML_SDK_VERSION}
    WINML_ROOT)

  message(STATUS "WINML_ROOT: ${WINML_ROOT}")
  message(STATUS "WINML_SDK_VERSION: ${WINML_SDK_VERSION}")
  message(STATUS "ORT_PLATFORM: ${ORT_PLATFORM}")
  message(STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")
  message(STATUS "CMAKE_GENERATOR_PLATFORM: ${CMAKE_GENERATOR_PLATFORM}")

  if(ORT_HOME)
    message(STATUS "WARNING: ORT_HOME will be overridden with USE_WINML=ON")
  endif()

  set(ORT_HOME "${CMAKE_CURRENT_SOURCE_DIR}/ort")
  file(MAKE_DIRECTORY "${ORT_HOME}/lib")
  file(MAKE_DIRECTORY "${ORT_HOME}/include")

  file (GLOB ORT_HEADERS_1 CONFIGURE_DEPENDS "${WINML_ROOT}/include/winml/*.h")
  file (GLOB ORT_HEADERS_2 CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/.winml/include/*.h")

  file(COPY ${ORT_HEADERS_1} DESTINATION "${ORT_HOME}/include")
  file(COPY ${ORT_HEADERS_2} DESTINATION "${ORT_HOME}/include")

  file(GLOB ORT_LIBS_1 CONFIGURE_DEPENDS "${WINML_ROOT}/lib/native/${ORT_PLATFORM}/onnxruntime.lib")
  file(COPY ${ORT_LIBS_1} DESTINATION "${ORT_HOME}/lib")

  message(STATUS "USE_WINML: ORT_HOME set to: ${ORT_HOME}")
endif()

if(ORT_HOME)
  # If ORT_HOME is specified at build time, use ORT_HOME to get the onnxruntime headers and libraries
  message(STATUS "Using ONNX Runtime from: ${ORT_HOME} [as provided]")

  # Make sure the path provided is absolute, as some tools don't react well to relative paths.
  get_filename_component(ORT_HOME ${ORT_HOME} ABSOLUTE)
  message(STATUS "Using ONNX Runtime from: ${ORT_HOME} [absolute]")

  # The Apple packaging pipeline extracts Microsoft.ML.OnnxRuntime from Lotus
  # and passes the NuGet package root directly. Support that layout so macOS
  # uses its dylib while iOS/Catalyst uses the packaged XCFramework.
  if (APPLE AND EXISTS "${ORT_HOME}/build/native/include/onnxruntime_c_api.h")
    set(ORT_HEADER_DIR ${ORT_HOME}/build/native/include)
    if (IOS OR MAC_CATALYST)
      set(_ort_xcframework_dir ${ORT_HOME}/runtimes/ios/native/onnxruntime.xcframework)
      if (NOT EXISTS "${_ort_xcframework_dir}")
        set(_ort_xcframework_zip ${ORT_HOME}/runtimes/ios/native/onnxruntime.xcframework.zip)
        if (NOT EXISTS "${_ort_xcframework_zip}")
          message(FATAL_ERROR "Expected the ONNX Runtime XCFramework archive at ${_ort_xcframework_zip}. Actual: Not found.")
        endif()
        file(ARCHIVE_EXTRACT INPUT ${_ort_xcframework_zip} DESTINATION ${ORT_HOME}/runtimes/ios/native/)
      endif()
      set(ORT_LIB_DIR ${ORT_HOME}/runtimes/ios/native)
    else()
      set(ORT_BINARY_PLATFORM "x64")
      if (CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        set(ORT_BINARY_PLATFORM "arm64")
      endif()
      set(ORT_LIB_DIR ${ORT_HOME}/runtimes/osx-${ORT_BINARY_PLATFORM}/native)
    endif()
  elseif (ANDROID)
    # Paths are based on the directory structure of the ORT Android AAR.
    set(ORT_HEADER_DIR ${ORT_HOME}/headers)
    set(ORT_LIB_DIR ${ORT_HOME}/jni/${ANDROID_ABI})
  elseif (IOS OR MAC_CATALYST)
    set(ORT_HEADER_DIR ${ORT_HOME}/Headers)
    set(ORT_LIB_DIR ${ORT_HOME}/)
  elseif (CMAKE_SYSTEM_NAME MATCHES "AIX")
    set(ORT_HEADER_DIR ${ORT_HOME}/include/onnxruntime)
    set(ORT_LIB_DIR ${ORT_HOME}/lib)
  else()
    set(ORT_HEADER_DIR ${ORT_HOME}/include)
    set(ORT_LIB_DIR ${ORT_HOME}/lib)
  endif()
else()
  # The ONNX Runtime packages on the feed do not contain linux-riscv64 binaries.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
    message(FATAL_ERROR "No prebuilt ONNX Runtime package is available for Linux riscv64. Set ORT_HOME to a riscv64 build of ONNX Runtime.")
  endif()

  # If ORT_HOME is not specified, download the onnxruntime headers and libraries from the nightly feed
  set(ORT_VERSION "1.26.0")
  set(ORT_FEED_ORG_NAME "aiinfra")
  set(ORT_FEED_PROJECT "2692857e-05ef-43b4-ba9c-ccf1c22c437c")
  set(ORT_NIGHTLY_FEED_ID "7982ae20-ed19-4a35-a362-a96ac99897b7")

  if (USE_DML)
    set(ORT_VERSION "1.24.4")
    set(ORT_PACKAGE_NAME "Microsoft.ML.OnnxRuntime.DirectML")
  elseif(USE_CUDA)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      set(ORT_PACKAGE_NAME "Microsoft.ML.OnnxRuntime.Gpu.Linux")
    elseif(WIN32)
      if (CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64" OR CMAKE_GENERATOR_PLATFORM STREQUAL "arm64" OR CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64EC")
        set(ORT_PACKAGE_NAME "Microsoft.ML.OnnxRuntime")
      else()
        set(ORT_PACKAGE_NAME "Microsoft.ML.OnnxRuntime.Gpu.Windows")
      endif()
    else()
      message(FATAL_ERROR "Unsupported platform for CUDA")
    endif()
  else()
    set(ORT_PACKAGE_NAME "Microsoft.ML.OnnxRuntime")
  endif()

  set(ORT_FETCH_URL "https://pkgs.dev.azure.com/${ORT_FEED_ORG_NAME}/${ORT_FEED_PROJECT}/_apis/packaging/feeds/${ORT_NIGHTLY_FEED_ID}/nuget/packages/${ORT_PACKAGE_NAME}/versions/${ORT_VERSION}/content?api-version=6.0-preview.1")

  message(STATUS "Using ONNX Runtime package ${ORT_PACKAGE_NAME} version ${ORT_VERSION}")

  FetchContent_Declare(
    ortlib
    URL ${ORT_FETCH_URL}
  )
  FetchContent_makeAvailable(ortlib)

  if(USE_DML)
    set(ORT_HEADER_DIR ${ortlib_SOURCE_DIR}/build/native/include)
  elseif(USE_CUDA)
    if (WIN32 AND (CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64" OR CMAKE_GENERATOR_PLATFORM STREQUAL "arm64" OR CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64EC"))
      set(ORT_HEADER_DIR ${ortlib_SOURCE_DIR}/build/native/include)
    else()
      set(ORT_HEADER_DIR ${ortlib_SOURCE_DIR}/buildTransitive/native/include)
    endif()
  else()
    set(ORT_HEADER_DIR ${ortlib_SOURCE_DIR}/build/native/include)
  endif()

  if(ANDROID)
    file(ARCHIVE_EXTRACT INPUT ${ortlib_SOURCE_DIR}/runtimes/android/native/onnxruntime.aar DESTINATION ${ortlib_SOURCE_DIR}/runtimes/android/native/)
    set(ORT_LIB_DIR ${ortlib_SOURCE_DIR}/runtimes/android/native/jni/${ANDROID_ABI})
  elseif (IOS OR MAC_CATALYST)
    file(ARCHIVE_EXTRACT INPUT ${ortlib_SOURCE_DIR}/runtimes/ios/native/onnxruntime.xcframework.zip DESTINATION ${ortlib_SOURCE_DIR}/runtimes/ios/native/)
    set(ORT_LIB_DIR ${ortlib_SOURCE_DIR}/runtimes/ios/native/)
  else()
    set(ORT_BINARY_PLATFORM "x64")
    if (APPLE)
      if(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        set(ORT_BINARY_PLATFORM "arm64")
      endif()
      set(ORT_LIB_DIR ${ortlib_SOURCE_DIR}/runtimes/osx-${ORT_BINARY_PLATFORM}/native)
    elseif(WIN32)
      if (CMAKE_GENERATOR_PLATFORM)
        if (CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64" OR CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64EC" OR CMAKE_GENERATOR_PLATFORM STREQUAL "arm64")
          set(ORT_BINARY_PLATFORM "arm64")
        endif()
      elseif (CMAKE_SYSTEM_PROCESSOR STREQUAL "ARM64")
        set(ORT_BINARY_PLATFORM "arm64")
      endif()
      set(ORT_LIB_DIR ${ortlib_SOURCE_DIR}/runtimes/win-${ORT_BINARY_PLATFORM}/native)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        set(ORT_BINARY_PLATFORM "arm64")
      endif()
      set(ORT_LIB_DIR ${ortlib_SOURCE_DIR}/runtimes/linux-${ORT_BINARY_PLATFORM}/native)
    else()
      message(FATAL_ERROR "Auto download ONNX Runtime for this platform is not supported.")
    endif()
  endif()
endif()

# Download DML headers and libraries
if(USE_DML)
  include(cmake/nuget.cmake)

  set(DML_VERSION "1.15.2")
  set(DML_PACKAGE_NAME "Microsoft.AI.DirectML")
  install_nuget_package(
    ${DML_PACKAGE_NAME}
    ${DML_VERSION}
    DML_ROOT)
  set(DML_HEADER_DIR ${DML_ROOT}/build/native/include)

  set(DML_BINARY_PLATFORM "x64")
  if (CMAKE_GENERATOR_PLATFORM)
    if (CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64" OR CMAKE_GENERATOR_PLATFORM STREQUAL "arm64")
      set(DML_BINARY_PLATFORM "arm64")
    elseif(CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64EC")
      set(DML_BINARY_PLATFORM "arm64ec")
    endif()
  elseif (CMAKE_SYSTEM_PROCESSOR STREQUAL "ARM64")
    set(DML_BINARY_PLATFORM "arm64")
  endif()

  set(DML_LIB_DIR ${DML_ROOT}/runtimes/bin/${DML_BINARY_PLATFORM}-win/native)

  set(D3D12_VERSION "1.614.1")
  set(D3D12_PACKAGE_NAME "Microsoft.Direct3D.D3D12")
  install_nuget_package(
    ${D3D12_PACKAGE_NAME}
    ${D3D12_VERSION}
    D3D12_ROOT)
  set(D3D12_HEADER_DIR ${D3D12_ROOT}/build/native/include)

  set(D3D12_LIB_DIR ${D3D12_ROOT}/build/native/bin/${DML_BINARY_PLATFORM})
endif()

# onnxruntime-extensions can use the same onnxruntime headers
set(ONNXRUNTIME_INCLUDE_DIR ${ORT_HEADER_DIR})
set(ONNXRUNTIME_LIB_DIR ${ORT_LIB_DIR})

message(STATUS "ORT_HEADER_DIR: ${ORT_HEADER_DIR}")
message(STATUS "ORT_LIB_DIR: ${ORT_LIB_DIR}")
