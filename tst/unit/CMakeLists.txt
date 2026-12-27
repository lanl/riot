# ========================================================================================
#  (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
#  This program was produced under U.S. Government contract 89233218CNA000001 for Los
#  Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
#  for the U.S. Department of Energy/National Nuclear Security Administration. All rights
#  in the program are reserved by Triad National Security, LLC, and the U.S. Department
#  of Energy/National Nuclear Security Administration. The Government is granted for
#  itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
#  license in this material to reproduce, prepare derivative works, distribute copies to
#  the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.

# Unit test executable. New unit-test translation units should be appended to
# the source list below. The custom Catch2 main (catch2_define.cpp) initializes
# and finalizes Kokkos so tests can launch device kernels.
add_executable(
  riot_unit_tests
  catch2_define.cpp
  test_riot_utils.cpp
  test_table_utils.cpp
  test_riemann.cpp
  test_reconstruction.cpp
  test_laser_path.cpp
  test_cad.cpp
)

target_link_libraries(riot_unit_tests PRIVATE
  Catch2::Catch2
  riotlib
)

include(Catch)
catch_discover_tests(riot_unit_tests PROPERTIES TIMEOUT 60)

# STEP readers (see test_cad_step_checks.hpp). The C++ one needs an installed OCCT; the
# Python one skips itself if OCCT's Python bindings are not installed.
if (RIOT_BUILD_CAD)
  target_sources(riot_unit_tests PRIVATE test_cad_step_occt.cpp)
  target_compile_definitions(riot_unit_tests PRIVATE RIOT_ENABLE_OCCT)
  set_source_files_properties(test_cad_step_occt.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${RIOT_OCCT_INCLUDE_DIRS}")
  target_link_libraries(riot_unit_tests PRIVATE ${RIOT_OCCT_LIBRARIES} TKPrim)
endif()
if (RIOT_BUILD_PYTHON)
  target_sources(riot_unit_tests PRIVATE test_cad_step_python.cpp)
  target_compile_definitions(riot_unit_tests PRIVATE RIOT_ENABLE_PYTHON)
endif()
