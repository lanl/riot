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

# Set `out` to the relative path from install directory `from` to install directory `to`.
# Both are relative to the install prefix ("." is the prefix itself) or absolute. Installed
# files use these paths to find each other, so that the install tree can be moved.
function(riot_install_relative_path out from to)
  get_filename_component(_from "${from}" ABSOLUTE BASE_DIR "${CMAKE_INSTALL_PREFIX}")
  get_filename_component(_to "${to}" ABSOLUTE BASE_DIR "${CMAKE_INSTALL_PREFIX}")
  file(RELATIVE_PATH _path "${_from}" "${_to}")
  if(_path STREQUAL "")
    set(_path ".")
  endif()
  set(${out} "${_path}" PARENT_SCOPE)
endfunction()
