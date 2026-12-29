cmake_minimum_required(VERSION 3.20)
set(CMAKE_CUDA_ARCHITECTURES "native")

include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda-samples/cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(raytracer LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda-samples/cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../cuda-samples/Common)

add_subdirectory(utils)

add_executable(rayTraceTest raytest.cu)
target_link_libraries(rayTraceTest utils)

target_compile_options(rayTraceTest PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

set_target_properties(rayTraceTest PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_compile_features(rayTraceTest PRIVATE cxx_std_17 cuda_std_17)


