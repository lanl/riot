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

# An installed Open CASCADE (OCCT) for reading STEP files in C++ (RIOT_BUILD_CAD).
#
# This is for machines where OCCT's Python bindings (pip install cadquery-ocp), which a
# Python build of riot uses otherwise, are not available. Point CMake at the install with
# OpenCASCADE_DIR or CMAKE_PREFIX_PATH. Riot only reads, repairs, and tessellates STEP
# files, so only the toolkits below (and what they depend on) are needed; an OCCT built
# with just those is enough (see the build documentation).
#
# Defines
#   RIOT_OCCT_LIBRARIES     targets to link
#   RIOT_OCCT_INCLUDE_DIRS  include directories, used only by the OCCT reader's sources

find_package(OpenCASCADE REQUIRED CONFIG)
message(STATUS "Using Open CASCADE ${OpenCASCADE_VERSION}: ${OpenCASCADE_INCLUDE_DIR}")
if (OpenCASCADE_VERSION VERSION_LESS 7.6)
  message(WARNING "Open CASCADE ${OpenCASCADE_VERSION} is older than 7.6; STEP length "
    "units are then assumed to be millimeters.")
endif()

# toolkits riot calls into directly
set(RIOT_OCCT_LIBRARIES
  TKDESTEP    # STEPCAFControl_Reader
  TKXCAF      # XCAFApp, XCAFDoc: assembly tree, part names, length unit
  TKLCAF      # TDocStd, TDF, TDataStd
  TKMesh      # BRepMesh_IncrementalMesh
  TKShHealing # ShapeFix_Shape
  TKTopAlgo   # BRepBndLib
  TKBRep      # BRep_Tool, BRep_Builder, TopoDS, TopExp
  TKMath      # gp, Poly_Triangulation, Bnd_Box
  TKernel     # Standard, Message
)
if (OpenCASCADE_VERSION VERSION_LESS 7.8)
  # before 7.8 the STEP readers lived in separate toolkits
  list(TRANSFORM RIOT_OCCT_LIBRARIES REPLACE "^TKDESTEP$" "TKSTEP;TKXDESTEP")
endif()
foreach (tk ${RIOT_OCCT_LIBRARIES})
  if (NOT TARGET ${tk})
    message(FATAL_ERROR "The installed Open CASCADE lacks toolkit ${tk}")
  endif()
endforeach()
set(RIOT_OCCT_INCLUDE_DIRS ${OpenCASCADE_INCLUDE_DIR})
