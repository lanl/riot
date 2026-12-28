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
// This file was made in part with generative AI.

#include "step_reader.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace riot_cad {

double meters_per_unit(const std::string &unit_in) {
  std::string u = unit_in;
  std::transform(u.begin(), u.end(), u.begin(), ::tolower);
  if (u == "mm" || u == "millimeter" || u == "millimeters") return 1.e-3;
  if (u == "cm" || u == "centimeter" || u == "centimeters") return 1.e-2;
  if (u == "m" || u == "meter" || u == "meters") return 1.0;
  if (u == "um" || u == "micron" || u == "microns") return 1.e-6;
  if (u == "in" || u == "inch" || u == "inches") return 0.0254;
  if (u == "ft" || u == "foot" || u == "feet") return 0.3048;
  throw std::runtime_error("Unknown CAD length unit \"" + unit_in +
                           "\"; expected mm, cm, m, um, in, or ft");
}

const char *step_reader_kind() {
#if defined(RIOT_ENABLE_OCCT)
  return "occt";
#elif defined(RIOT_ENABLE_PYTHON)
  return "python";
#else
  return "";
#endif
}

TriMesh read_step(const std::string &filename, const StepOptions &opts) {
  meters_per_unit(opts.length_unit); // validate before doing any work
#if defined(RIOT_ENABLE_OCCT)
  return read_step_occt(filename, opts);
#elif defined(RIOT_ENABLE_PYTHON)
  return read_step_python(filename, opts);
#else
  throw std::runtime_error(
      "reading STEP files needs Open CASCADE: build riot with Python (the default) and "
      "pip install cadquery-ocp, or with -DRIOT_BUILD_CAD=ON against an installed Open "
      "CASCADE. Alternatively, export the part as STL.");
#endif
}

} // namespace riot_cad
