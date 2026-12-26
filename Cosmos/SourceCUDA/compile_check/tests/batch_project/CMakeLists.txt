# A small stand-alone CUDA project: one executable that is also a test.
#
#   cmake -S . -B build -DCOSMOS_SOURCE=<repository>/Cosmos/Source
#   cmake --build build
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
#     ctest --test-dir build --output-on-failure

# 3.25.2 is the first release that has C++20 for nvcc.
cmake_minimum_required(VERSION 3.25.2)

# Before project(), which tests the compiler with it. 86 is a GeForce RTX 3060.
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Compute capabilities, no dot")

project(cosmos_cuda LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(COSMOS_SOURCE "" CACHE PATH "The directory Cosmos/Source")
if(NOT EXISTS "${COSMOS_SOURCE}/Utilities/HostDevice.h")
  message(FATAL_ERROR "Set COSMOS_SOURCE to the directory Cosmos/Source")
endif()

add_library(cosmos_headers INTERFACE)
target_include_directories(cosmos_headers INTERFACE "${COSMOS_SOURCE}")
target_compile_features(cosmos_headers INTERFACE cxx_std_20 cuda_std_20)
target_compile_options(cosmos_headers INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  # A host function reached from the device is an error, not a dropped call.
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Wall,-Wextra>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--Werror=cross-execution-space-call>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--display-error-number>)

add_executable(batch_example batch_example.cu)
target_link_libraries(batch_example PRIVATE cosmos_headers)
set_target_properties(batch_example PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

enable_testing()
add_test(NAME batch_example COMMAND batch_example)
