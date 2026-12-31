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

set(RIOT_INSTALL_PYTHONDIR "python" CACHE STRING
  "Directory for Riot's bundled Python modules, relative to the install prefix")
set(RIOT_INSTALL_SOURCEDIR "${CMAKE_INSTALL_DATADIR}/riot/source" CACHE STRING
  "Directory for Riot's source snapshot, relative to the install prefix")

if(RIOT_BUILD_PYTHON)
  install(FILES "${PROJECT_SOURCE_DIR}/script/inputs/riot.py"
    DESTINATION "${RIOT_INSTALL_PYTHONDIR}"
    COMPONENT riot-bundle)

  if(TARGET singularity_eos)
    install(TARGETS singularity_eos
      LIBRARY DESTINATION "${RIOT_INSTALL_PYTHONDIR}"
        COMPONENT riot-bundle
      RUNTIME DESTINATION "${RIOT_INSTALL_PYTHONDIR}"
        COMPONENT riot-bundle)
  endif()
endif()

install(FILES "${PROJECT_SOURCE_DIR}/script/rshow.py"
  DESTINATION "${RIOT_INSTALL_PYTHONDIR}"
  COMPONENT riot-bundle)

install(DIRECTORY "${PROJECT_SOURCE_DIR}/script/rshowlib"
  DESTINATION "${RIOT_INSTALL_PYTHONDIR}"
  COMPONENT riot-bundle
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.pyc" EXCLUDE)

install(DIRECTORY
  "${PROJECT_SOURCE_DIR}/external/parthenon/scripts/python/packages/parthenon_tools/parthenon_tools"
  DESTINATION "${RIOT_INSTALL_PYTHONDIR}"
  COMPONENT riot-bundle
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.pyc" EXCLUDE)

# rshow and riot-env.sh find the installed files relative to their own location
riot_install_relative_path(RIOT_BIN_TO_PYTHON
  "${CMAKE_INSTALL_BINDIR}" "${RIOT_INSTALL_PYTHONDIR}")
riot_install_relative_path(RIOT_BIN_TO_PREFIX "${CMAKE_INSTALL_BINDIR}" ".")
riot_install_relative_path(RIOT_PREFIX_TO_BIN "." "${CMAKE_INSTALL_BINDIR}")
riot_install_relative_path(RIOT_PREFIX_TO_PYTHON "." "${RIOT_INSTALL_PYTHONDIR}")
riot_install_relative_path(RIOT_PREFIX_TO_SOURCE "." "${RIOT_INSTALL_SOURCEDIR}")
configure_file("${PROJECT_SOURCE_DIR}/cmake/rshow.in"
  "${PROJECT_BINARY_DIR}/riot-bundle/rshow" @ONLY)
configure_file("${PROJECT_SOURCE_DIR}/cmake/riot-env.sh.in"
  "${PROJECT_BINARY_DIR}/riot-bundle/riot-env.sh" @ONLY)

install(PROGRAMS "${PROJECT_BINARY_DIR}/riot-bundle/rshow"
  DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT riot-bundle)

# Source snapshot. The list of files is determined when installing.
set(_riot_snapshot_paths
  .clang-format
  .github
  .gitignore
  .gitlab-ci.yml
  .gitmodules
  CMakeLists.txt
  LICENSE
  README.md
  cmake
  doc
  external/parthenon
  external/singularity-eos
  external/singularity-opac
  inputs
  licenses
  riot_kokkos.patch
  riot_logo.png
  script
  src
  tst)
find_package(Git QUIET)
if(IS_ABSOLUTE "${RIOT_INSTALL_SOURCEDIR}")
  set(_riot_snapshot_destination "${RIOT_INSTALL_SOURCEDIR}")
else()
  # the prefix can be changed when installing
  set(_riot_snapshot_destination "\${CMAKE_INSTALL_PREFIX}/${RIOT_INSTALL_SOURCEDIR}")
endif()
install(CODE "
  set(RIOT_SNAPSHOT_SOURCE_DIR \"${PROJECT_SOURCE_DIR}\")
  set(RIOT_SNAPSHOT_DESTINATION \"${_riot_snapshot_destination}\")
  set(RIOT_SNAPSHOT_PATHS \"${_riot_snapshot_paths}\")
  set(RIOT_SNAPSHOT_GIT \"${GIT_EXECUTABLE}\")"
  COMPONENT riot-bundle)
install(SCRIPT "${PROJECT_SOURCE_DIR}/cmake/InstallSourceSnapshot.cmake"
  COMPONENT riot-bundle)

# not executable, since it must be sourced
install(FILES "${PROJECT_BINARY_DIR}/riot-bundle/riot-env.sh"
  DESTINATION .
  COMPONENT riot-bundle)

# The riot-bundle component holds everything that does not depend on the coordinate
# system (python, rshow, the source snapshot, riot-env.sh). The executable(s) and the
# launcher are in the riot-executable and riot-launcher components so that
# script/deploy.sh can install executables for several coordinate systems into one
# prefix. For a single build, the riot-install target installs all of them.
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  set(_riot_install_dependencies riot)
  set(_riot_install_components riot-bundle riot-executable)
  if(TARGET singularity_eos)
    list(APPEND _riot_install_dependencies singularity_eos)
  endif()
  if(RIOT_BUILD_LAUNCHER)
    list(APPEND _riot_install_dependencies riot_launcher)
    list(APPEND _riot_install_components riot-launcher)
  endif()

  set(_riot_install_commands)
  foreach(_riot_component IN LISTS _riot_install_components)
    list(APPEND _riot_install_commands
      COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_BINARY_DIR}"
        --prefix "${CMAKE_INSTALL_PREFIX}"
        --config $<CONFIG>
        --component ${_riot_component})
  endforeach()

  add_custom_target(riot-install
    ${_riot_install_commands}
    DEPENDS ${_riot_install_dependencies}
    COMMENT "Installing the relocatable Riot bundle to ${CMAKE_INSTALL_PREFIX}"
    VERBATIM)
endif()
