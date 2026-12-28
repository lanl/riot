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

// STEP reading through OCCT's Python bindings. The Python side, step_reader_ocp.py, is
// compiled into riot (see step_reader_ocp_py.hpp.in), so it never has to be found on a
// path; only the bindings (module OCP, from pip install cadquery-ocp) must be importable
// by the embedded interpreter.

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <utils/error_checking.hpp> // py_caller.hpp needs PARTHENON_REQUIRE

#include "riot_utils/py_caller.hpp"
#include "step_reader.hpp"
#include "step_reader_ocp_py.hpp" // generated

namespace riot_cad {

namespace {
// the compiled module, built once; the interpreter owns it until it finalizes
PyObject *step_module() {
  static PyObject *mod = nullptr;
  if (mod) return mod;
  PyPtr code(
      Py_CompileString(kStepReaderOcpPy, "riot/cad/step_reader_ocp.py", Py_file_input));
  if (!code) throw std::runtime_error("compiling STEP reader: " + fetch_python_error());
  mod = PyImport_ExecCodeModule("riot_step_reader_ocp", code.get());
  if (!mod) throw std::runtime_error("loading STEP reader: " + fetch_python_error());
  return mod;
}
} // namespace

TriMesh read_step_python(const std::string &filename, const StepOptions &opts) {
  if (!Py_IsInitialized()) PythonEnv::initialize();
  GILGuard gil;
  PyPtr func(PyObject_GetAttrString(step_module(), "read_step"));
  if (!func) throw std::runtime_error(fetch_python_error());
  PyPtr result(PyObject_CallFunction(func.get(), "ssdddO", filename.c_str(),
                                     opts.part.c_str(), meters_per_unit(opts.length_unit),
                                     opts.linear_deflection, opts.angular_deflection,
                                     opts.heal ? Py_True : Py_False));
  if (!result) throw std::runtime_error(fetch_python_error());
  if (!PyTuple_Check(result.get()) || PyTuple_Size(result.get()) != 3)
    throw std::runtime_error("STEP reader returned an unexpected value");

  const auto xyz =
      pcall::FromPy<std::vector<double>>::convert(PyTuple_GetItem(result.get(), 0));
  const auto ids =
      pcall::FromPy<std::vector<int32_t>>::convert(PyTuple_GetItem(result.get(), 1));
  const auto untriangulated = PyLong_AsLong(PyTuple_GetItem(result.get(), 2));
  if (xyz.size() % 3 != 0 || ids.size() % 3 != 0)
    throw std::runtime_error("STEP reader returned malformed arrays");

  TriMesh mesh;
  mesh.verts.resize(xyz.size() / 3);
  for (std::size_t n = 0; n < mesh.verts.size(); n++)
    mesh.verts[n] = {xyz[3 * n], xyz[3 * n + 1], xyz[3 * n + 2]};
  mesh.tris.resize(ids.size() / 3);
  const auto nv = static_cast<int32_t>(mesh.verts.size());
  for (std::size_t n = 0; n < mesh.tris.size(); n++) {
    for (int k = 0; k < 3; k++) {
      const int32_t id = ids[3 * n + k];
      if (id < 0 || id >= nv)
        throw std::runtime_error("STEP reader returned an out-of-range vertex index");
      mesh.tris[n][k] = id;
    }
  }
  if (untriangulated > 0) {
    // leaves holes; the closure check downstream reports them and picks a robust rule
    std::cerr << "### WARNING: " << untriangulated << " faces of STEP part \""
              << opts.part << "\" could not be tessellated" << std::endl;
  }
  return mesh;
}

} // namespace riot_cad
