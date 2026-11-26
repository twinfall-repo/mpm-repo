cmake_minimum_required(VERSION 3.16)
project(TWINFALL VERSION 1.0 LANGUAGES C CXX)

# --- Export compile commands for IntelliSense ---
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- C++ standard ---
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Build type: Release unless asked otherwise (-DCMAKE_BUILD_TYPE=Debug) ---
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug or Release)" FORCE)
endif()
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -DDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# --- Add Eigen library ---
add_subdirectory(external/eigen)
find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)   # restart checkpoints are compressed on several threads

# --- SuiteSparse and OpenBLAS, built by external/build_deps.sh ---
set(DEPS_PREFIX ${PROJECT_SOURCE_DIR}/external/install)
if(NOT EXISTS ${DEPS_PREFIX}/lib/cmake/UMFPACK/UMFPACKConfig.cmake)
    message(FATAL_ERROR "Dependencies not built. Run: ./setup.sh")
endif()
list(PREPEND CMAKE_PREFIX_PATH ${DEPS_PREFIX})
find_package(UMFPACK REQUIRED CONFIG)
find_package(CHOLMOD REQUIRED CONFIG)

# --- Library sources: quadgrid, skipping files with main() ---
set(LIB_SOURCES "")
file(GLOB_RECURSE TMP CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/quadgrid/src/*.cpp)
foreach(file ${TMP})
    file(READ ${file} CONTENTS)
    if(CONTENTS MATCHES "\\bint\\s+main\\s*\\(")
        message(STATUS "Skipping file with main(): ${file}")
        continue()
    endif()
    list(APPEND LIB_SOURCES ${file})
endforeach()

# --- twinfall_core: everything but main(), shared by TWINFALL and the tests ---
add_library(twinfall_core STATIC
    ${PROJECT_SOURCE_DIR}/src/Aggregation.cpp
    ${PROJECT_SOURCE_DIR}/src/ElasticityAssembler.cpp
    ${PROJECT_SOURCE_DIR}/src/LinearSolver.cpp
    ${PROJECT_SOURCE_DIR}/src/PhaseFieldAssembler.cpp
    ${PROJECT_SOURCE_DIR}/src/utils.cpp
    ${LIB_SOURCES}
)
target_include_directories(twinfall_core PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/quadgrid/include
    ${PROJECT_SOURCE_DIR}/external/json/single_include/nlohmann
    ${PROJECT_SOURCE_DIR}/external/eigen
)
target_link_libraries(twinfall_core PUBLIC
    Eigen3::Eigen ZLIB::ZLIB Threads::Threads SuiteSparse::UMFPACK SuiteSparse::CHOLMOD)

# --- The executable ---
add_executable(${PROJECT_NAME} ${PROJECT_SOURCE_DIR}/src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE twinfall_core)

# --- Test suite (GoogleTest, from the submodule): cmake -DTWINFALL_TESTS=ON ---
option(TWINFALL_TESTS "Build the test suite" OFF)
message(STATUS "TWINFALL_TESTS: ${TWINFALL_TESTS}")
if(TWINFALL_TESTS)
    if(NOT EXISTS ${PROJECT_SOURCE_DIR}/external/googletest/CMakeLists.txt)
        message(FATAL_ERROR "GoogleTest missing. Run: git submodule update --init --recursive")
    endif()
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    add_subdirectory(external/googletest EXCLUDE_FROM_ALL)
    enable_testing()
    add_subdirectory(tests)
endif()

# --- Branch tests (standalone, until moved into the GoogleTest suite): -DTWINFALL_BRANCH_TESTS=ON ---
option(TWINFALL_BRANCH_TESTS "Build the standalone tests of this branch" OFF)
if(TWINFALL_BRANCH_TESTS)
    add_executable(test_aggregation ${PROJECT_SOURCE_DIR}/tests_branch/test_aggregation.cpp)
    target_link_libraries(test_aggregation PRIVATE twinfall_core)
    add_executable(test_pf_driver ${PROJECT_SOURCE_DIR}/tests_branch/test_pf_driver.cpp)
    target_link_libraries(test_pf_driver PRIVATE twinfall_core)
endif()
