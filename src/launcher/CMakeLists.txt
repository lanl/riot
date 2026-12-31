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

# The launcher is installed as bin/riot and execs
#   <prefix>/<RIOT_LAUNCHER_LIBEXEC_DIR>/riot-<coordinates>
# where <coordinates> comes from <riot>/coordinates in the input and/or restart file.
# It is deliberately independent of parthenon/kokkos; it only needs HDF5 (to read the
# input embedded in restart files).

set(RIOT_LAUNCHER_NAME riot)
if (RIOT_EXECUTABLE_NAME STREQUAL RIOT_LAUNCHER_NAME)
  message(FATAL_ERROR "RIOT_BUILD_LAUNCHER=ON requires RIOT_EXECUTABLE_NAME to differ "
    "from '${RIOT_LAUNCHER_NAME}' (the launcher's own name), e.g. riot-cartesian.")
endif()

set(RIOT_LAUNCHER_LIBEXEC_DIR "libexec/riot" CACHE STRING
  "Directory, relative to the install prefix, holding the riot-<coordinates> executables")

# Path from the launcher's directory back to the prefix (.. for the default bin)
riot_install_relative_path(_riot_bin_to_prefix "${CMAKE_INSTALL_BINDIR}" ".")

add_executable(riot_launcher launcher.cpp)
set_target_properties(riot_launcher PROPERTIES
  OUTPUT_NAME ${RIOT_LAUNCHER_NAME}
  INSTALL_RPATH_USE_LINK_PATH TRUE)
target_compile_features(riot_launcher PRIVATE cxx_std_17)
target_compile_definitions(riot_launcher PRIVATE
  RIOT_LAUNCHER_LIBEXEC_DIR="${RIOT_LAUNCHER_LIBEXEC_DIR}"
  RIOT_LAUNCHER_BIN_TO_PREFIX="${_riot_bin_to_prefix}")

if (RIOT_ENABLE_HDF5)
  target_compile_definitions(riot_launcher PRIVATE RIOT_LAUNCHER_HAVE_HDF5
    ${HDF5_C_DEFINITIONS})
  target_include_directories(riot_launcher PRIVATE ${HDF5_C_INCLUDE_DIRS})
  target_link_libraries(riot_launcher PRIVATE ${HDF5_C_LIBRARIES})
  if (RIOT_ENABLE_MPI)
    # parallel hdf5.h includes mpi.h
    target_link_libraries(riot_launcher PRIVATE MPI::MPI_CXX)
  endif()
endif()

install(TARGETS riot_launcher
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  COMPONENT riot-launcher)
