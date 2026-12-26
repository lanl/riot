//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================
#ifndef RIOT_PGEN_CAD_STEP_READER_HPP_
#define RIOT_PGEN_CAD_STEP_READER_HPP_
// This file was made in part with generative AI.

// Tessellation of a named part of a STEP file into a TriMesh. Only available when riot
// is built with RIOT_BUILD_CAD (Open CASCADE); OCCT is used for nothing else.

#include <string>

#include "tri_mesh.hpp"

namespace riot_cad {

struct StepOptions {
  // label of the part, sub-assembly, or instance to extract; "*" takes every free shape
  std::string part;
  // unit the returned coordinates are expressed in: mm, cm, m, in, ft, um
  std::string length_unit = "mm";
  // maximum chordal deviation of the tessellation, in length_unit
  double linear_deflection = 0.01;
  // maximum angle (radians) between adjacent triangle normals along curved faces
  double angular_deflection = 0.3;
  // run ShapeFix on the part before tessellating it
  bool heal = true;
};

// meters per unit, for mm, cm, m, in/inch, ft/foot, um/micron
double meters_per_unit(const std::string &unit);

TriMesh read_step(const std::string &filename, const StepOptions &opts);

} // namespace riot_cad

#endif // RIOT_PGEN_CAD_STEP_READER_HPP_
