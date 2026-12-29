cmake_minimum_required(VERSION 3.20)
set(CMAKE_CUDA_ARCHITECTURES "native")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(GTestProject)

include(ExternalProject)

set(EXTERNAL_INSTALL_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}/../../external)

ExternalProject_Add(googletest
    GIT_REPOSITORY https://github.com/google/googletest
    CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${EXTERNAL_INSTALL_LOCATION}
    GIT_TAG "origin/main"
)

include_directories(${EXTERNAL_INSTALL_LOCATION}/include)
link_directories(${EXTERNAL_INSTALL_LOCATION}/lib)

add_library(utils obj_utils.cpp)
target_sources(utils PUBLIC obj_utils.h)
target_include_directories(utils INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

project(ObjTest LANGUAGES C CXX)

add_executable(ObjTest obj_utils_test.cpp)
add_dependencies(ObjTest googletest)
target_link_libraries(ObjTest gtest gtest_main utils)


