cmake_minimum_required(VERSION 3.16)
project(scaling-spmv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenMP REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "CMAKE_BUILD_TYPE not set, defaulting to Release")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Performance numbers are only comparable in Release.
# LTO stays off: the timed loop must not see the SpMV body, or the
# compiler can delete repeated iterations.
# Off on clusters: GCC 12 reports a false -Wrestrict inside std::string.
option(SPMV_WERROR "Treat compiler warnings as errors" ON)

function(spmv_warnings target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic $<$<BOOL:${SPMV_WERROR}>:-Werror> -fno-lto)
endfunction()

function(spmv_optimize target)
  target_compile_options(${target} PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-march=native>
    $<$<CONFIG:RelWithDebInfo>:-O3>
    $<$<CONFIG:RelWithDebInfo>:-march=native>
    $<$<CONFIG:RelWithDebInfo>:-g>
    $<$<CONFIG:Debug>:-O0>
    $<$<CONFIG:Debug>:-g>
  )
endfunction()

add_library(spmv_core
  src/mm_io.cpp
  src/spmv.cpp
  src/dense.cpp
  src/stream.cpp
  src/peak.cpp
  src/machine.cpp
  src/traffic.cpp
  src/check.cpp
  src/benchmark.cpp
  src/bcsr.cpp
  src/bcsr_stats.cpp
  src/dist.cpp
  src/reorder.cpp
  src/reorder_rcm.cpp
  src/reorder_degree.cpp
  src/reorder_gp.cpp
  src/reorder_gray.cpp
)
target_include_directories(spmv_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(spmv_core PUBLIC OpenMP::OpenMP_CXX)
spmv_warnings(spmv_core)
spmv_optimize(spmv_core)

# METIS is optional (sudo apt install libmetis-dev). Without it gp_order throws
# and its test is skipped.
find_path(METIS_INCLUDE_DIR metis.h HINTS ENV METIS_ROOT ENV METIS_DIR PATH_SUFFIXES include)
find_library(METIS_LIBRARY metis HINTS ENV METIS_ROOT ENV METIS_DIR PATH_SUFFIXES lib lib64)
# METIS 5.2 built as a static library also needs GKlib.
find_library(GKLIB_LIBRARY GKlib HINTS ENV METIS_ROOT ENV METIS_DIR ENV GKLIB_ROOT PATH_SUFFIXES lib lib64)
if(METIS_INCLUDE_DIR AND METIS_LIBRARY)
  message(STATUS "METIS found: ${METIS_LIBRARY}")
  target_compile_definitions(spmv_core PRIVATE SPMV_HAVE_METIS)
  target_include_directories(spmv_core PRIVATE ${METIS_INCLUDE_DIR})
  target_link_libraries(spmv_core PUBLIC ${METIS_LIBRARY})
  if(GKLIB_LIBRARY)
    target_link_libraries(spmv_core PUBLIC ${GKLIB_LIBRARY})
  endif()
else()
  message(STATUS "METIS not found: --reorder gp is unavailable")
endif()

add_executable(spmv src/main.cpp)
target_link_libraries(spmv PRIVATE spmv_core)
spmv_warnings(spmv)
target_link_options(spmv PRIVATE -fno-lto)

enable_testing()
add_executable(test_correctness tests/test_correctness.cpp)
target_link_libraries(test_correctness PRIVATE spmv_core)
spmv_warnings(test_correctness)
target_link_options(test_correctness PRIVATE -fno-lto)
configure_file(tests/source_dir.hpp.in ${CMAKE_BINARY_DIR}/generated/source_dir.hpp @ONLY)
target_include_directories(test_correctness PRIVATE ${CMAKE_BINARY_DIR}/generated)
add_test(NAME correctness COMMAND test_correctness)

set_target_properties(spmv_core spmv test_correctness PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)

# M4: MPI. Built only when an MPI implementation is found.
find_package(MPI COMPONENTS CXX)
if(MPI_CXX_FOUND)
  add_library(spmv_mpi_core src/mpi_dispatch.cpp src/mpi_spmv.cpp)
  target_link_libraries(spmv_mpi_core PUBLIC spmv_core MPI::MPI_CXX)
  spmv_warnings(spmv_mpi_core)
  spmv_optimize(spmv_mpi_core)

  add_executable(spmv_mpi src/mpi_main.cpp)
  target_link_libraries(spmv_mpi PRIVATE spmv_mpi_core)
  spmv_warnings(spmv_mpi)
  spmv_optimize(spmv_mpi)
  target_link_options(spmv_mpi PRIVATE -fno-lto)

  add_executable(test_mpi tests/test_mpi.cpp)
  target_link_libraries(test_mpi PRIVATE spmv_mpi_core)
  target_include_directories(test_mpi PRIVATE ${CMAKE_BINARY_DIR}/generated)
  spmv_warnings(test_mpi)
  foreach(np 1 2 3 4)
    add_test(NAME mpi_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} --oversubscribe
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS})
  endforeach()
  set_target_properties(spmv_mpi_core spmv_mpi test_mpi PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
else()
  message(STATUS "MPI not found: spmv_mpi and test_mpi are not built (M4)")
endif()
