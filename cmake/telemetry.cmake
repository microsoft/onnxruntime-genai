# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# CMake module for 1DS C++ SDK (MAT) telemetry integration.
#
# The 1DS SDK is obtained one of two ways, in priority order:
#
#   1. A caller-supplied MSTelemetry::mat CONFIG package, when already available in the
#      configured CMake environment.
#
#   2. FetchContent source build (default): when the package is not available, the
#      SDK source (pinned in cmake/deps.txt) is downloaded and built locally.
#      This matches onnxruntime-genai's dependency model (ORT_HOME + FetchContent) and works
#      on supported platforms since GenAI uses 1DS everywhere.
#
# Either way this module defines the INTERFACE target `onnxruntime-genai-telemetry`, which
# the main library links, so the rest of the build is agnostic to how the SDK was obtained.
# Caller-supplied packages must already contain the SDK version and auth-mutex lifetime fixes;
# generated source replacements below cannot repair an imported binary.

if(NOT ENABLE_TELEMETRY)
  return()
endif()

if(ANDROID AND NOT ENABLE_JAVA)
  message(WARNING
    "Android telemetry requires the host app to initialize the 1DS Java HttpClient before using GenAI. "
    "Build with ENABLE_JAVA=ON to package the automatic AAR initializer.")
endif()

# ---------------------------------------------------------------------------
# Path 1: caller-supplied package
# ---------------------------------------------------------------------------
if(NOT ANDROID)
  find_package(MSTelemetry CONFIG QUIET)
endif()
if(NOT ANDROID AND TARGET MSTelemetry::mat)
  message(STATUS "Telemetry: using the caller-supplied MSTelemetry::mat package.")

  add_library(onnxruntime-genai-telemetry INTERFACE)
  target_link_libraries(onnxruntime-genai-telemetry INTERFACE MSTelemetry::mat)

  # A static package lets the linker dead-strip unused SDK code. A shared package ships the full
  # MAT library and its dependencies, which GenAI does not package.
  get_target_property(_mat_type MSTelemetry::mat TYPE)
  if(_mat_type STREQUAL "SHARED_LIBRARY")
    message(FATAL_ERROR
      "Telemetry requires a static caller-supplied MSTelemetry::mat target because GenAI packages "
      "do not bundle the MAT shared library or its runtime dependencies.")
  endif()

  return()
endif()

# ---------------------------------------------------------------------------
# Path 2: FetchContent source build
# ---------------------------------------------------------------------------
message(STATUS "Telemetry: MSTelemetry::mat not found; building the 1DS SDK from source via FetchContent.")

include(FetchContent)

# Use the SDK's canonical build options. GenAI consumes only the C++ library and supplies all
# dependencies needed by its packaged static/shared target.
set(MATSDK_BUILD_HEADERS ON CACHE BOOL "Build 1DS SDK headers" FORCE)
set(MATSDK_BUILD_LIBRARY ON CACHE BOOL "Build 1DS SDK library" FORCE)
set(MATSDK_BUILD_TEST_TOOL OFF CACHE BOOL "Disable 1DS SDK test tool" FORCE)
set(MATSDK_BUILD_UNIT_TESTS OFF CACHE BOOL "Disable 1DS SDK unit tests" FORCE)
set(MATSDK_BUILD_FUNC_TESTS OFF CACHE BOOL "Disable 1DS SDK functional tests" FORCE)
set(MATSDK_BUILD_PRIVACYGUARD OFF CACHE BOOL "Disable 1DS privacy guard module" FORCE)
set(MATSDK_BUILD_CDS OFF CACHE BOOL "Disable 1DS CDS module" FORCE)
set(MATSDK_BUILD_LIVEEVENTINSPECTOR OFF CACHE BOOL "Disable 1DS live event inspector" FORCE)
set(MATSDK_BUILD_SIGNALS OFF CACHE BOOL "Disable 1DS signals module" FORCE)
set(MATSDK_BUILD_SANITIZER OFF CACHE BOOL "Disable 1DS sanitizer module" FORCE)
set(MATSDK_BUILD_AZMON OFF CACHE BOOL "Disable 1DS Azure Monitor module" FORCE)
set(MATSDK_BUILD_OBJC_WRAPPER OFF CACHE BOOL "Disable 1DS ObjC wrapper" FORCE)
set(MATSDK_BUILD_SWIFT_WRAPPER OFF CACHE BOOL "Disable 1DS Swift wrapper" FORCE)
set(MATSDK_BUILD_JNI_WRAPPER OFF CACHE BOOL "Disable 1DS JNI wrapper" FORCE)
set(MATSDK_BUILD_PACKAGE OFF CACHE BOOL "Disable 1DS package generation" FORCE)
set(MATSDK_BUILD_APPLE_HTTP ${APPLE} CACHE BOOL "Build the 1DS Apple HTTP client" FORCE)
set(MATSDK_DISABLE_LOGGING ON CACHE BOOL "Compile out internal 1DS SDK logging" FORCE)
set(MATSDK_DISABLE_EXCEPTIONS OFF CACHE BOOL "Retain 1DS SDK exception support" FORCE)
set(MATSDK_USE_WININET OFF CACHE BOOL "Use WinHTTP for desktop Windows telemetry" FORCE)
# Desktop GenAI supplies a hashed, generated device ID; mobile builds use the SDK's platform ID.
if(ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "iOS" OR CMAKE_SYSTEM_NAME STREQUAL "visionOS")
  set(MATSDK_ENABLE_DEVICE_ID ON CACHE BOOL "Use the 1DS platform device ID on mobile" FORCE)
else()
  set(MATSDK_ENABLE_DEVICE_ID OFF CACHE BOOL "Disable native 1DS device ID collection on desktop" FORCE)
endif()
set(MATSDK_ANDROID_USE_ROOM OFF CACHE BOOL "Use native SQLite for Android telemetry storage" FORCE)
set(MATSDK_ENABLE_CAPI_HTTP_CLIENT OFF CACHE BOOL "Disable the alternative Android C API HTTP client" FORCE)
set(MATSDK_ANDROID_HTTP_CLIENT JAVA CACHE STRING "Use the 1DS Java HTTP bridge on Android" FORCE)
set(MATSDK_CURL_TLS_BACKEND MBEDTLS CACHE STRING "Use mbedTLS for 1DS curl" FORCE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(MATSDK_CURL_PROVIDER FETCH CACHE STRING "Build the SDK's pinned curl with mbedTLS" FORCE)
else()
  set(MATSDK_CURL_PROVIDER SYSTEM CACHE STRING "Use the platform HTTP transport" FORCE)
endif()
if(APPLE)
  set(MATSDK_SQLITE_PROVIDER SYSTEM CACHE STRING "Use Apple's system SQLite" FORCE)
  set(MATSDK_ZLIB_PROVIDER SYSTEM CACHE STRING "Use Apple's system libz" FORCE)
  # The SDK skips creating system targets when it detects a vcpkg toolchain.
  # Supply the canonical targets without replacing dependencies provided by the caller.
  if(NOT TARGET SQLite3::SQLite3)
    add_library(SQLite3::SQLite3 INTERFACE IMPORTED)
    if(TARGET SQLite::SQLite3)
      target_link_libraries(SQLite3::SQLite3 INTERFACE SQLite::SQLite3)
    else()
      target_link_libraries(SQLite3::SQLite3 INTERFACE sqlite3)
    endif()
  endif()
  if(NOT TARGET ZLIB::ZLIB)
    add_library(ZLIB::ZLIB INTERFACE IMPORTED)
    target_link_libraries(ZLIB::ZLIB INTERFACE z)
  endif()
else()
  set(MATSDK_SQLITE_PROVIDER MINIMAL CACHE STRING "Build the SDK's minimal private SQLite" FORCE)
  set(MATSDK_ZLIB_PROVIDER VENDORED CACHE STRING "Build the SDK's private zlib" FORCE)
endif()

# BUILD_SHARED_LIBS is a global that onnxruntime-genai's own targets read after this module, and the SDK
# selects mat's library type from it. Save it and restore it after the SDK is configured. Desktop and
# Apple builds use a dead-strippable static library. Android Java/AAR builds use libmat.so so the
# SDK's Java HTTP bridge and GenAI resolve against the same process-wide SDK state; native-only
# Android builds stay static and safely disable telemetry when no Java context is available.
set(_ortgenai_build_shared_libs_saved "${BUILD_SHARED_LIBS}")
if(ANDROID AND ENABLE_JAVA)
  set(BUILD_SHARED_LIBS ON CACHE BOOL "Build the Android 1DS SDK as a shared library" FORCE)
else()
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build the 1DS SDK as a static library" FORCE)
endif()

FetchContent_Declare(
  cpp_client_telemetry
  URL ${DEP_URL_cpp_client_telemetry}
  URL_HASH SHA1=${DEP_SHA1_cpp_client_telemetry}
  EXCLUDE_FROM_ALL
)
# Release archives lack the Git metadata used to derive the SDK's fourth version component.
if(DEFINED BUILD_VERSION)
  set(_ortgenai_saved_mat_build_version "${BUILD_VERSION}")
endif()
set(BUILD_VERSION "3.10.310.1")
FetchContent_MakeAvailable(cpp_client_telemetry)

function(_ortgenai_replace_mat_source original replacement)
  get_target_property(sources mat SOURCES)
  list(FIND sources "${original}" position)
  if(position EQUAL -1)
    message(FATAL_ERROR "Update the 1DS SDK ${original} source replacement for the selected SDK target")
  endif()
  list(REMOVE_ITEM sources "${original}")
  set_property(TARGET mat PROPERTY SOURCES "${sources}")
  target_sources(mat PRIVATE "${replacement}")
endfunction()

function(_ortgenai_replace_sdk_text variable original replacement description)
  string(FIND "${${variable}}" "${original}" position)
  if(position EQUAL -1)
    message(FATAL_ERROR "Update the 1DS SDK ${description} patch for the selected SDK source")
  endif()
  string(REPLACE "${original}" "${replacement}" patched "${${variable}}")
  set(${variable} "${patched}" PARENT_SCOPE)
endfunction()

# A literal survives late uploads without a destructor or a heap buffer leaked on library unload.
# Change both internal PAL declarations in a generated header, leaving downloaded sources intact.
set(ORTGENAI_TELEMETRY_SDK_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/telemetry-sdk")
set(_ortgenai_pal_header "${cpp_client_telemetry_SOURCE_DIR}/lib/pal/PAL.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ortgenai_pal_header}")
file(READ "${_ortgenai_pal_header}" _ortgenai_pal_hpp)
_ortgenai_replace_sdk_text(_ortgenai_pal_hpp
  "const std::string& getSdkVersion() const;" "const char* getSdkVersion() const;"
  "PAL version declaration")
_ortgenai_replace_sdk_text(_ortgenai_pal_hpp
  "inline const std::string& getSdkVersion()" "inline const char* getSdkVersion()"
  "PAL version wrapper")
# Preserve source-local header resolution after moving PAL.hpp out of the SDK tree.
foreach(header DebugTrace.hpp SystemInformationImpl.hpp NetworkInformationImpl.hpp DeviceInformationImpl.hpp typename.hpp WorkerThread.hpp)
  _ortgenai_replace_sdk_text(_ortgenai_pal_hpp
    "#include \"${header}\"" "#include \"pal/${header}\"" "generated PAL ${header} include")
endforeach()
file(CONFIGURE OUTPUT "${ORTGENAI_TELEMETRY_SDK_INCLUDE_DIR}/pal/PAL.hpp"
  CONTENT "${_ortgenai_pal_hpp}" @ONLY)
target_include_directories(mat BEFORE PUBLIC
  "$<BUILD_INTERFACE:${ORTGENAI_TELEMETRY_SDK_INCLUDE_DIR}>")

set(_ortgenai_pal_source "${cpp_client_telemetry_SOURCE_DIR}/lib/pal/PAL.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ortgenai_pal_source}")
file(READ "${_ortgenai_pal_source}" _ortgenai_pal)
set(_ortgenai_version_original [=[        static const std::string sdkVersion(EVTSDK_VERSION_PREFIX "-" OS_NAME "-C++-" ECS_SUPP "-" BUILD_VERSION_STR);
        return sdkVersion;]=])
_ortgenai_replace_sdk_text(_ortgenai_pal "${_ortgenai_version_original}"
  [=[        return EVTSDK_VERSION_PREFIX "-" OS_NAME "-C++-" ECS_SUPP "-" BUILD_VERSION_STR;]=]
  "version-lifetime")
_ortgenai_replace_sdk_text(_ortgenai_pal
  "const std::string& PlatformAbstractionLayer::getSdkVersion() const"
  "const char* PlatformAbstractionLayer::getSdkVersion() const"
  "PAL version definition")
_ortgenai_replace_sdk_text(_ortgenai_pal
  "#include \"PAL.hpp\"" "#include \"pal/PAL.hpp\"" "generated PAL include")
set(ORTGENAI_TELEMETRY_PAL_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/telemetry-sdk/PAL.cpp")
file(CONFIGURE OUTPUT "${ORTGENAI_TELEMETRY_PAL_SOURCE}" CONTENT "${_ortgenai_pal}" @ONLY)
_ortgenai_replace_mat_source("pal/PAL.cpp" "${ORTGENAI_TELEMETRY_PAL_SOURCE}")

# Upload encoding can lazily initialize this mutex after the telemetry owner's exit registration.
# Like the PAL version, it must survive until that owner has joined the real SDK worker.
set(_ortgenai_auth_source "${cpp_client_telemetry_SOURCE_DIR}/lib/api/AuthTokensController.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ortgenai_auth_source}")
file(READ "${_ortgenai_auth_source}" _ortgenai_auth)
set(_ortgenai_auth_original [=[        static std::mutex mutex;
        return mutex;]=])
set(_ortgenai_auth_fixed [=[        using AuthMutex = std::mutex;
        alignas(AuthMutex) static unsigned char storage[sizeof(AuthMutex)];
        static AuthMutex* mutex = ::new (storage) AuthMutex;
        return *mutex;]=])
set(_ortgenai_auth_include "#include \"AuthTokensController.hpp\"")
string(FIND "${_ortgenai_auth}" "${_ortgenai_auth_original}" _ortgenai_auth_position)
string(FIND "${_ortgenai_auth}" "${_ortgenai_auth_include}" _ortgenai_auth_include_position)
if(_ortgenai_auth_position EQUAL -1 OR _ortgenai_auth_include_position EQUAL -1)
  message(FATAL_ERROR "Update the 1DS SDK auth-mutex lifetime patch for the selected SDK source")
endif()
string(REPLACE "${_ortgenai_auth_original}" "${_ortgenai_auth_fixed}"
  _ortgenai_auth "${_ortgenai_auth}")
# The generated copy no longer resides next to the SDK's API header.
string(REPLACE "${_ortgenai_auth_include}" "#include \"api/AuthTokensController.hpp\"\n#include <new>"
  _ortgenai_auth "${_ortgenai_auth}")
set(ORTGENAI_TELEMETRY_AUTH_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/telemetry-sdk/AuthTokensController.cpp")
file(CONFIGURE OUTPUT "${ORTGENAI_TELEMETRY_AUTH_SOURCE}" CONTENT "${_ortgenai_auth}" @ONLY)
_ortgenai_replace_mat_source("api/AuthTokensController.cpp" "${ORTGENAI_TELEMETRY_AUTH_SOURCE}")

if(DEFINED _ortgenai_saved_mat_build_version)
  set(BUILD_VERSION "${_ortgenai_saved_mat_build_version}")
  unset(_ortgenai_saved_mat_build_version)
else()
  unset(BUILD_VERSION)
endif()
if(ANDROID)
  target_compile_definitions(mat PRIVATE ANDROID_SUPPRESS_LOGCAT)
endif()

if(ANDROID)
  set(ORTGENAI_TELEMETRY_ANDROID_JAVA_SOURCE_DIR
    "${cpp_client_telemetry_SOURCE_DIR}/lib/android_build/maesdk/src/main/java")
  set(ORTGENAI_TELEMETRY_LICENSE_FILE "${cpp_client_telemetry_SOURCE_DIR}/LICENSE")
  target_sources(mat PRIVATE
    "${PROJECT_SOURCE_DIR}/cmake/telemetry/android_telemetry_bridge.cpp")

  # https://source.android.com/docs/core/architecture/16kb-page-size/16kb#build-lib-16kb-alignment
  target_link_options(mat PRIVATE "LINKER:-z,max-page-size=16384")
endif()
foreach(_ortgenai_1ds_cache_var
    MATSDK_BUILD_HEADERS
    MATSDK_BUILD_LIBRARY
    MATSDK_BUILD_TEST_TOOL
    MATSDK_BUILD_UNIT_TESTS
    MATSDK_BUILD_FUNC_TESTS
    MATSDK_BUILD_PRIVACYGUARD
    MATSDK_BUILD_CDS
    MATSDK_BUILD_LIVEEVENTINSPECTOR
    MATSDK_BUILD_SIGNALS
    MATSDK_BUILD_SANITIZER
    MATSDK_BUILD_AZMON
    MATSDK_BUILD_OBJC_WRAPPER
    MATSDK_BUILD_SWIFT_WRAPPER
    MATSDK_BUILD_JNI_WRAPPER
    MATSDK_BUILD_PACKAGE
    MATSDK_BUILD_APPLE_HTTP
    MATSDK_DISABLE_LOGGING
    MATSDK_DISABLE_EXCEPTIONS
    MATSDK_USE_WININET
    MATSDK_ENABLE_DEVICE_ID
    MATSDK_ANDROID_USE_ROOM
    MATSDK_ENABLE_CAPI_HTTP_CLIENT
    MATSDK_ANDROID_HTTP_CLIENT
    MATSDK_CURL_PROVIDER
    MATSDK_CURL_TLS_BACKEND
    MATSDK_SQLITE_PROVIDER
    MATSDK_ZLIB_PROVIDER)
  unset(${_ortgenai_1ds_cache_var} CACHE)
endforeach()

if(NOT TARGET mat)
  message(FATAL_ERROR "Telemetry: the 1DS SDK 'mat' target was not created by FetchContent.")
endif()

if(APPLE)
  # Objective-C class names are process-global, even with hidden symbol visibility.
  # Keep GenAI's private SDK delegate distinct from ONNX Runtime's bundled copy.
  target_compile_definitions(mat PRIVATE
    MATStreamingSessionDelegate=ORTGenAIMATStreamingSessionDelegate)

  # Vendored 1DS dependencies emit unavoidable narrowing warnings under the Apple warning policy.
  # Suppress them only for third-party targets so GenAI sources retain the warning.
  foreach(_ortgenai_apple_telemetry_target sqlite3_bundled zlib_bundled mat)
    if(TARGET ${_ortgenai_apple_telemetry_target})
      target_compile_options(${_ortgenai_apple_telemetry_target} PRIVATE -Wno-shorten-64-to-32)
    endif()
  endforeach()
endif()
if(TARGET sqlite3_bundled)
  target_compile_options(sqlite3_bundled PRIVATE
    $<$<COMPILE_LANG_AND_ID:C,GNU>:-Wno-error=stringop-overread>)
endif()

# Guard SDK warnings that the consumer treats as errors without weakening warnings for GenAI targets.
if(MSVC)
  get_target_property(_ortgenai_mat_opts mat COMPILE_OPTIONS)
  if(_ortgenai_mat_opts)
    list(REMOVE_ITEM _ortgenai_mat_opts
      "$<$<COMPILE_LANGUAGE:C>:/w15038>"
      "$<$<COMPILE_LANGUAGE:CXX>:/w15038>")
    set_target_properties(mat PROPERTIES COMPILE_OPTIONS "${_ortgenai_mat_opts}")
  endif()
  target_compile_options(mat PRIVATE /EHsc /wd5038)
else()
  # Guard the SDK's bundled nlohmann/json.hpp use of infinity() against any -ffast-math /
  # -ffinite-math-only in the inherited flags.
  target_compile_options(mat PRIVATE
    -fno-finite-math-only
    -Wno-unused-const-variable
    $<$<CXX_COMPILER_ID:GNU>:-Wno-reorder>
    $<$<CXX_COMPILER_ID:Clang,AppleClang>:-Wno-reorder-ctor>)
endif()

# Restore the caller's BUILD_SHARED_LIBS now that the SDK targets are configured.
set(BUILD_SHARED_LIBS "${_ortgenai_build_shared_libs_saved}" CACHE BOOL "Restored after building 1DS SDK" FORCE)

add_library(onnxruntime-genai-telemetry INTERFACE)
target_link_libraries(onnxruntime-genai-telemetry INTERFACE mat)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # curl is an implementation detail absorbed into the GenAI shared library, not a public GenAI API.
  target_link_options(onnxruntime-genai-telemetry INTERFACE "LINKER:--exclude-libs,libcurl.a")
endif()

# `mat` already exports lib/include/public as a PUBLIC build-interface include, which covers the
# LogManager / LogManagerProvider headers genai uses; also add include/mat so any transitive SDK headers
# resolve, matching ONNX Runtime's telemetry include set. These are build-tree paths, which is fine:
# onnxruntime-genai links this target PRIVATE and never installs/exports it.
target_include_directories(onnxruntime-genai-telemetry INTERFACE
  ${cpp_client_telemetry_SOURCE_DIR}/lib/include/public
  ${cpp_client_telemetry_SOURCE_DIR}/lib/include/mat)
