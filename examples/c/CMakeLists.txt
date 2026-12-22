cmake_minimum_required(VERSION 3.18.1)

project(ortgenaiapp)
set(CMAKE_CXX_STANDARD 20)

# Download and make available nlohmann/json
include(FetchContent)
FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG        v3.12.0     # Or update to latest release
)
FetchContent_MakeAvailable(nlohmann_json)

# Download and make available CLI11
include(FetchContent)
FetchContent_Declare(
  CLI11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
  GIT_TAG        v2.6.1      # Or update to latest release
)
FetchContent_MakeAvailable(CLI11)

option(USE_CXX "Invoke the C++ example" ON)
option(MODEL_CHAT "Build the Model Chat example" OFF)
option(MODEL_QA "Build the Model Q&A example" OFF)
option(MODEL_MM "Build the Model Multimodal example" OFF)
option(WHISPER "Build the Whisper example" OFF)
option(MODEL_ASR "Build the Model ASR (streaming) example" OFF)
option(MODEL_PD "Build the prefill/decode KV handoff example" OFF)

if(USE_CXX)
  add_compile_definitions(USE_CXX)
endif()

# Set expected library filenames
if(WIN32)
  set(ORT_LIB_FILE "onnxruntime.dll")
  set(OGA_LIB_FILE "onnxruntime-genai.dll")
elseif(APPLE)
  set(ORT_LIB_FILE "libonnxruntime.dylib")
  set(OGA_LIB_FILE "libonnxruntime-genai.dylib")
elseif(CMAKE_SYSTEM_NAME MATCHES "AIX")
  set(ORT_LIB_FILE "libonnxruntime.a")
  set(OGA_LIB_FILE "libonnxruntime-genai.a")
else()
  set(ORT_LIB_FILE "libonnxruntime.so")
  set(OGA_LIB_FILE "libonnxruntime-genai.so")
endif()

# Set default variables to examples/c/include and examples/c/lib if not specified
if(NOT ORT_INCLUDE_DIR)
  set(ORT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include")
endif()
if(NOT OGA_INCLUDE_DIR)
  set(OGA_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include")
endif()
if(NOT ORT_LIB_DIR)
  set(ORT_LIB_DIR "${CMAKE_SOURCE_DIR}/lib")
endif()
if(NOT OGA_LIB_DIR)
  set(OGA_LIB_DIR "${CMAKE_SOURCE_DIR}/lib")
endif()

# Print paths to provided directories
message(STATUS "ORT_INCLUDE_DIR: ${ORT_INCLUDE_DIR}")
message(STATUS "ORT_LIB_DIR: ${ORT_LIB_DIR}")
message(STATUS "OGA_INCLUDE_DIR: ${OGA_INCLUDE_DIR}")
message(STATUS "OGA_LIB_DIR: ${OGA_LIB_DIR}")

# Store all library files in each directory
file(GLOB ort_libs "${ORT_LIB_DIR}/*")
file(GLOB oga_libs "${OGA_LIB_DIR}/*")

function(prepare_executable executable)
  # Link directory and library for ORT and ORT GenAI
  target_link_directories(${executable} PRIVATE ${ORT_LIB_DIR})
  target_link_libraries(${executable} PRIVATE ${ORT_LIB_FILE})
  target_link_directories(${executable} PRIVATE ${OGA_LIB_DIR})
  target_link_libraries(${executable} PRIVATE ${OGA_LIB_FILE})

  # Set RPATH so the executable can find shared libraries at their build locations
  if(UNIX)
    set_target_properties(${executable} PROPERTIES
      BUILD_RPATH "${ORT_LIB_DIR};${OGA_LIB_DIR}"
    )
  endif()

  # Add include directories for each executable
  target_include_directories(${executable} PRIVATE ${ORT_INCLUDE_DIR})
  target_include_directories(${executable} PRIVATE ${OGA_INCLUDE_DIR})

  target_link_libraries(${executable} PUBLIC onnxruntime)
  target_link_libraries(${executable} PUBLIC onnxruntime-genai)

  foreach(DEPENDENCY_FILE ${ort_libs})
    if (NOT IS_DIRECTORY ${DEPENDENCY_FILE})
      add_custom_command(
        TARGET ${executable} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DEPENDENCY_FILE} $<TARGET_FILE_DIR:${executable}>
      )
    endif()
  endforeach()

  foreach(DEPENDENCY_FILE ${oga_libs})
    if (NOT IS_DIRECTORY ${DEPENDENCY_FILE})
      add_custom_command(
        TARGET ${executable} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DEPENDENCY_FILE} $<TARGET_FILE_DIR:${executable}>
      )
    endif()
  endforeach()
endfunction()

set(EXAMPLES_SOURCE_DIR ${CMAKE_SOURCE_DIR}/src)

if(MODEL_CHAT)
  add_executable(model_chat ${EXAMPLES_SOURCE_DIR}/model_chat.cpp ${EXAMPLES_SOURCE_DIR}/common.cpp)
  prepare_executable(model_chat)
  target_link_libraries(model_chat PRIVATE nlohmann_json::nlohmann_json)
  target_link_libraries(model_chat PRIVATE CLI11::CLI11)
endif()

if(MODEL_QA)
  add_executable(model_qa ${EXAMPLES_SOURCE_DIR}/model_qa.cpp ${EXAMPLES_SOURCE_DIR}/common.cpp)
  prepare_executable(model_qa)
  target_link_libraries(model_qa PRIVATE nlohmann_json::nlohmann_json)
  target_link_libraries(model_qa PRIVATE CLI11::CLI11)
endif()

if(MODEL_MM)
  add_executable(model_mm ${EXAMPLES_SOURCE_DIR}/model_mm.cpp ${EXAMPLES_SOURCE_DIR}/common.cpp)
  prepare_executable(model_mm)
  target_link_libraries(model_mm PRIVATE nlohmann_json::nlohmann_json)
  target_link_libraries(model_mm PRIVATE CLI11::CLI11)
endif()

if(WHISPER)
  add_executable(whisper ${EXAMPLES_SOURCE_DIR}/whisper.cpp ${EXAMPLES_SOURCE_DIR}/common.cpp)
  prepare_executable(whisper)
  target_link_libraries(whisper PRIVATE nlohmann_json::nlohmann_json)
  target_link_libraries(whisper PRIVATE CLI11::CLI11)
endif()

if(MODEL_ASR)
  add_executable(model_asr ${EXAMPLES_SOURCE_DIR}/model_asr.cpp)
  prepare_executable(model_asr)
  target_link_libraries(model_asr PRIVATE nlohmann_json::nlohmann_json)
endif()

if(MODEL_PD)
  if(NOT USE_CXX)
    message(FATAL_ERROR "The model_pd example uses the C++ API (USE_CXX=ON)")
  endif()
  add_executable(model_pd ${EXAMPLES_SOURCE_DIR}/model_pd.cpp)
  prepare_executable(model_pd)
  target_link_libraries(model_pd PRIVATE CLI11::CLI11)
endif()

include(CTest)
if(BUILD_TESTING)
  if(TARGET model_pd)
    add_test(NAME model_pd_help COMMAND model_pd --help)
    add_test(NAME model_pd_invalid_token_count COMMAND model_pd unused --new-tokens 0)
    set_tests_properties(model_pd_invalid_token_count PROPERTIES PASS_REGULAR_EXPRESSION "--new-tokens:")
  endif()
  set(EXAMPLE_TEST_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../test/models/hf-internal-testing/tiny-random-gpt2-fp32")
  foreach(example model_qa model_chat model_mm)
    if(TARGET ${example})
      add_test(NAME ${example}_invalid_max_length
        COMMAND ${CMAKE_COMMAND} -DEXAMPLE=$<TARGET_FILE:${example}>
          -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid_max_length.cmake)
      add_test(NAME ${example}_invalid_batch_beam
        COMMAND ${CMAKE_COMMAND} -DEXAMPLE=$<TARGET_FILE:${example}>
          -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid_batch_beam.cmake)
      add_test(NAME ${example}_oversized_max_length
        COMMAND ${CMAKE_COMMAND} -DEXAMPLE=$<TARGET_FILE:${example}>
          -DMODEL_DIR=${EXAMPLE_TEST_MODEL_DIR}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/oversized_max_length.cmake)
    endif()
  endforeach()
  foreach(example model_qa model_chat)
    if(TARGET ${example})
      add_test(NAME ${example}_valid_max_length
        COMMAND ${CMAKE_COMMAND} -DEXAMPLE=$<TARGET_FILE:${example}>
          -DMODEL_DIR=${EXAMPLE_TEST_MODEL_DIR}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/valid_max_length.cmake)
    endif()
  endforeach()
endif()
