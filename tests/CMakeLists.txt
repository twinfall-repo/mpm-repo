include(GoogleTest)

# Grids, particles and materials built in memory, shared by all the levels
add_library(twinfall_fixtures STATIC fixtures.cpp)
target_include_directories(twinfall_fixtures PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(twinfall_fixtures PUBLIC twinfall_core GTest::gtest)

# One executable per level; every test is a ctest entry labelled with its level, so that
#   ctest -L unit      runs one level
#   ctest -L "unit|patch"   runs the fast ones (pull requests)
foreach(level unit patch)
    file(GLOB sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${level}/*.cpp)
    message(STATUS "Tests, ${level}: ${sources}")
    add_executable(twinfall_${level}_tests ${sources})
    target_link_libraries(twinfall_${level}_tests PRIVATE twinfall_fixtures GTest::gtest_main)
    gtest_discover_tests(twinfall_${level}_tests
        PROPERTIES LABELS ${level}
        DISCOVERY_TIMEOUT 60)
endforeach()
