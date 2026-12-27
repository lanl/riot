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

// Tessellation of a named part of a STEP file into a TriMesh, by Open CASCADE (OCCT).
// There are two implementations of the same steps, and read_step() uses whichever this
// build has, preferring the first:
//   * read_step_occt   (step_reader_occt.cpp)   C++, linked against an installed OCCT;
//                       built with RIOT_BUILD_CAD (macro RIOT_ENABLE_OCCT)
//   * read_step_python (step_reader_python.cpp) OCCT's Python bindings (pip install
//                       cadquery-ocp) through riot's embedded Python; built with
//                       RIOT_BUILD_PYTHON, needs the bindings only when a STEP file is
//                       read

#include <string>
#include <vector>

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
  double angular_deflection = 0.1;
  // run ShapeFix on the part before tessellating it
  bool heal = true;
};

// meters per unit, for mm, cm, m, in/inch, ft/foot, um/micron
double meters_per_unit(const std::string &unit);

// read with whichever implementation is available; throws std::runtime_error if none is
TriMesh read_step(const std::string &filename, const StepOptions &opts);
// which implementation read_step uses: "occt", "python", or "" if none was built
const char *step_reader_kind();

#ifdef RIOT_ENABLE_OCCT
TriMesh read_step_occt(const std::string &filename, const StepOptions &opts);

// While alive, OCCT's default message printers report failures only. OCCT otherwise
// writes transfer statistics and informational messages to stdout.
class QuietOCCT {
 public:
  QuietOCCT();
  ~QuietOCCT();
  QuietOCCT(const QuietOCCT &) = delete;
  QuietOCCT &operator=(const QuietOCCT &) = delete;

 private:
  std::vector<int> saved_levels_;
};
#endif

#ifdef RIOT_ENABLE_PYTHON
TriMesh read_step_python(const std::string &filename, const StepOptions &opts);
#endif

} // namespace riot_cad

#endif // RIOT_PGEN_CAD_STEP_READER_HPP_
