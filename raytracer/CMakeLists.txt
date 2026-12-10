cmake_minimum_required(VERSION 3.20)
set(CMAKE_CUDA_ARCHITECTURES "native")

include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda-samples/cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(GTestProject)

include(ExternalProject)

set(EXTERNAL_INSTALL_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}/../external)

ExternalProject_Add(googletest
    GIT_REPOSITORY https://github.com/google/googletest
    CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${EXTERNAL_INSTALL_LOCATION}
    GIT_TAG "origin/main"
)

include_directories(${EXTERNAL_INSTALL_LOCATION}/include)
link_directories(${EXTERNAL_INSTALL_LOCATION}/lib)

project(raytracer LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda-samples/cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../cuda-samples/Common)

add_executable(ObjTest obj_reader_test.cpp)
add_dependencies(ObjTest googletest)
target_link_libraries(ObjTest gtest gtest_main)

add_executable(rayTraceTest raytest.cu)

target_compile_options(rayTraceTest PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

set_target_properties(rayTraceTest PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_compile_features(rayTraceTest PRIVATE cxx_std_17 cuda_std_17)


