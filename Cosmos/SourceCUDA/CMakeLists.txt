# Batches of flights, engine balances and panel sweeps on an NVIDIA GPU. A
# project of its own, so the rest of Cosmos builds without CUDA.
#
#   Cosmos/SourceCUDA/check_on_gpu.sh
#
# configures, builds and runs all of it.

# 3.25.2 is the first release with C++20 for nvcc.
CMAKE_MINIMUM_REQUIRED(VERSION 3.25.2)

# PROJECT() tests the compiler with it. 86 is a GeForce RTX 3060.
SET(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Compute capabilities, no dot")

PROJECT(COSMOS_CUDA LANGUAGES CXX CUDA)

IF(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  SET(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
ENDIF()

# The same GoogleTest as in Cosmos/Source. It asks for a CMake older than CMake
# 4 supports.
INCLUDE(FetchContent)
SET(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/609281088cfefc76f9d0ce82e1ff6c30cc3591e5.zip
)
FetchContent_MakeAvailable(googletest)
UNSET(CMAKE_POLICY_VERSION_MINIMUM)

FIND_PACKAGE(Threads REQUIRED)

# The physics: headers that the host and the device share.
ADD_LIBRARY(CosmosHeaders INTERFACE)
TARGET_INCLUDE_DIRECTORIES(CosmosHeaders INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/../Source)
TARGET_LINK_LIBRARIES(CosmosHeaders INTERFACE Threads::Threads)
TARGET_COMPILE_OPTIONS(CosmosHeaders INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Wall,-Wextra>
  # Without it, a host function that a kernel reaches is only a warning.
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--Werror=cross-execution-space-call>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--display-error-number>)

ADD_EXECUTABLE(CheckCUDA
  UnitTests/BatchOnDevice_tests.cpp
  UnitTests/RotationBatch.cu
  )
TARGET_LINK_LIBRARIES(CheckCUDA CosmosHeaders gtest_main)
SET_TARGET_PROPERTIES(CheckCUDA PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)

ENABLE_TESTING()
ADD_TEST(NAME CheckCUDA COMMAND CheckCUDA)
