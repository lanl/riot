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

# Install-time script that copies a snapshot of the source tree. It is run by
# RiotInstall.cmake, which sets
#   RIOT_SNAPSHOT_SOURCE_DIR  root of the source tree
#   RIOT_SNAPSHOT_DESTINATION install directory of the snapshot
#   RIOT_SNAPSHOT_PATHS       files and directories to copy, relative to the source tree
#   RIOT_SNAPSHOT_GIT         git executable (may be empty)
#
# In a git checkout only files tracked by git are copied (with any local modifications), so
# generated inputs, caches, and other local files are never installed.

set(_files)
set(_have_git_list FALSE)
if(RIOT_SNAPSHOT_GIT AND EXISTS "${RIOT_SNAPSHOT_SOURCE_DIR}/.git")
  execute_process(
    COMMAND "${RIOT_SNAPSHOT_GIT}" -c core.quotePath=false ls-files --recurse-submodules
      -- ${RIOT_SNAPSHOT_PATHS}
    WORKING_DIRECTORY "${RIOT_SNAPSHOT_SOURCE_DIR}"
    OUTPUT_VARIABLE _files
    ERROR_VARIABLE _git_error
    RESULT_VARIABLE _git_result
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_git_result EQUAL 0 AND NOT _files STREQUAL "")
    string(REPLACE "\n" ";" _files "${_files}")
    set(_have_git_list TRUE)
  else()
    set(_files)
    message(WARNING "Could not list the files tracked by git, so the source snapshot may "
      "include untracked files: ${_git_error}")
  endif()
endif()

if(NOT _have_git_list)
  # Not a git checkout (e.g. a release tarball): copy everything except obvious clutter
  foreach(_path IN LISTS RIOT_SNAPSHOT_PATHS)
    if(IS_DIRECTORY "${RIOT_SNAPSHOT_SOURCE_DIR}/${_path}")
      file(GLOB_RECURSE _found LIST_DIRECTORIES FALSE
        RELATIVE "${RIOT_SNAPSHOT_SOURCE_DIR}" "${RIOT_SNAPSHOT_SOURCE_DIR}/${_path}/*")
      list(APPEND _files ${_found})
    else()
      list(APPEND _files "${_path}")
    endif()
  endforeach()
  list(FILTER _files EXCLUDE REGEX
    "(^|/)(\\.git|\\.venv[^/]*|\\.[a-z_]*cache|_?build|_?build-[^/]*|CMakeFiles|__pycache__|\\.ipynb_checkpoints)(/|$)")
  list(FILTER _files EXCLUDE REGEX "(\\.pyc|\\.swp|~)$")
endif()

# Third-party sources nested in the submodules
list(FILTER _files EXCLUDE REGEX
  "^external/(parthenon/external/(Catch2|Kokkos)|singularity-(eos|opac)/utils/(eigen|herumi-fmath|kokkos|kokkos-kernels|ports-of-call|pybind11))(/|$)")

foreach(_file IN LISTS _files)
  set(_source "${RIOT_SNAPSHOT_SOURCE_DIR}/${_file}")
  # skip deleted files and submodules that are not checked out
  if((EXISTS "${_source}" OR IS_SYMLINK "${_source}") AND
     (IS_SYMLINK "${_source}" OR NOT IS_DIRECTORY "${_source}"))
    get_filename_component(_directory "${_file}" DIRECTORY)
    file(INSTALL "${_source}" DESTINATION "${RIOT_SNAPSHOT_DESTINATION}/${_directory}"
      USE_SOURCE_PERMISSIONS)
  endif()
endforeach()
