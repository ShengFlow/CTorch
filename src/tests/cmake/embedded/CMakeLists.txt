cmake_minimum_required(VERSION 3.31)
project(CTorchConsumer LANGUAGES C CXX)

# A consumer builds just its own targets, then runs CTest from the root.
set(TEST_ENABLED OFF CACHE BOOL "" FORCE)
set(FETCH_GOOGLETEST OFF CACHE BOOL "" FORCE)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../../.." CTorch)
if(NOT TARGET CTorch OR TARGET ct_runtime_tests)
    message(FATAL_ERROR "Unexpected CTorch targets with TEST_ENABLED=OFF")
endif()
enable_testing()
add_test(NAME consumer_smoke COMMAND "${CMAKE_COMMAND}" -E true)
