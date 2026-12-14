# Checking if CUDA is supported
include(CheckLanguage)

if(USE_CUDA OR USE_TRT_RTX)
  # Temporary add -allow-unsupported-compiler
  # Do this before enable_cuda
  if(WIN32 AND NOT CMAKE_CUDA_FLAGS_INIT)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")
  endif()

  # For TRT_RTX, apply the configured CUDA flags
  if(USE_TRT_RTX AND WIN32 AND CMAKE_CUDA_FLAGS_INIT)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS_INIT}")
  endif()

  enable_language(CUDA)
  message( STATUS "CMAKE_CUDA_COMPILER_VERSION: ${CMAKE_CUDA_COMPILER_VERSION}")
  if(CMAKE_CUDA_COMPILER)
    # Don't let cmake set a default value for CMAKE_CUDA_ARCHITECTURES
    cmake_policy(SET CMP0104 OLD)
    enable_language(CUDA)
    message(STATUS "CMAKE_CUDA_COMPILER_VERSION: ${CMAKE_CUDA_COMPILER_VERSION}")
  else()
    message(FATAL_ERROR "CUDA is not supported")
  endif()
endif()

# The plane is built into every CUDA library. Probe through nvcc, not just CXX: CUDA_HOST_COMPILER may select a
# different compiler/standard library, and accepting C++20 syntax alone does not guarantee std::atomic_ref.
if(USE_CUDA)
  function(check_qwen38_plane_atomics)
    include(CheckSourceCompiles)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    check_source_compiles(CUDA "
      #include <atomic>
      int main() {
        alignas(std::atomic_ref<unsigned>::required_alignment) unsigned ready = 0;
        std::atomic_ref<unsigned>(ready).store(1, std::memory_order_release);
        return ready != 1;
      }" QWEN38_CUDA_HAS_ATOMIC_REF)
    if(NOT QWEN38_CUDA_HAS_ATOMIC_REF)
      message(FATAL_ERROR "The CUDA Qwen3.8 plane requires C++20 std::atomic_ref in the CUDA host standard library. Use a supported CUDA toolkit and GCC 11+ (libstdc++) or Visual Studio 2022; GCC 8/9 are not supported.")
    endif()
  endfunction()
  check_qwen38_plane_atomics()
endif()

# CUDA Being enabled will make it not a debug build without this option, so all of the C++ headers will complain
# about a mismatch with the actual debug headers and it'll fail to link. I don't know why this happens, or if this is the best fix.
if(USE_CUDA AND CMAKE_CUDA_COMPILER AND CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_definitions(_DEBUG=1)
endif()

if((USE_CUDA OR USE_TRT_RTX) AND CMAKE_CUDA_COMPILER)
  # Don't let cmake set a default value for CMAKE_CUDA_ARCHITECTURES
  # cmake_policy(SET CMP0104 OLD)
  # enable_language(CUDA)
  # message(STATUS "CMAKE_CUDA_COMPILER_VERSION: ${CMAKE_CUDA_COMPILER_VERSION}")
  # set(CUDA_PROPAGATE_HOST_FLAGS ON)

  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcudafe --diag_suppress=2803 --expt-relaxed-constexpr")
  # Compress embedded device code to reduce the shipped CUDA library size.
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xfatbin=-compress-all -compress-mode=size")
  else()
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xfatbin=-compress-all")
  endif()

  file(GLOB generator_cudalib_srcs CONFIGURE_DEPENDS
    "${GENERATORS_ROOT}/ep/cuda/*.cpp"
    "${GENERATORS_ROOT}/ep/cuda/*.h"
    "${GENERATORS_ROOT}/ep/cuda/*.cu"
    "${GENERATORS_ROOT}/ep/cuda/*.cuh"
    "${GENERATORS_ROOT}/qwen38_plane/*.cu"
    "${GENERATORS_ROOT}/qwen38_plane/*.h"
  )

  # session_options.{h,cpp} are plain C++ (no CUDA kernels) and belong in the
  # main onnxruntime-genai library (added via global_variables.cmake).  Remove
  # them from the CUDA library sources to avoid duplicate compilation.
  list(FILTER generator_cudalib_srcs EXCLUDE REGEX ".*/cuda/session_options\\.(cpp|h)$")

  add_compile_definitions(USE_CUDA=1)
  include_directories("${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
elseif(USE_CUDA)
  # USE_CUDA is true but cmake could not find the cuda compiler
  message(FATAL_ERROR "USE_CUDA is ON but no cuda compiler was found.")
else()
  file(GLOB generator_cuda_srcs "${GENERATORS_ROOT}/*_cuda*.*")
  list(REMOVE_ITEM generator_srcs ${generator_cuda_srcs})
  add_compile_definitions(USE_CUDA=0)
endif()
