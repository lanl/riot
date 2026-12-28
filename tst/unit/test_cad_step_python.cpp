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

// Unit tests for the Python STEP reader (src/riot_pgen/cad/step_reader_python.cpp), used
// in Python builds without RIOT_BUILD_CAD. It needs OCCT's Python bindings (pip install
// cadquery-ocp) in the environment the tests run in; the test is skipped without them.
// The test file is written with the same bindings; see test_cad_step_checks.hpp for
// what is checked.

#include <cstdio>
#include <string>

#include "riot_utils/py_init.hpp"
#include "test_cad_step_checks.hpp"

using namespace riot_cad_test;

namespace {

const char *kWriter = R"py(
import math
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCP.IFSelect import IFSelect_ReturnStatus
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_StepModelType
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

def write_test_assembly(filename):
    from OCP.Message import Message, Message_Gravity
    printers = Message.DefaultMessenger_s().Printers()  # quiet OCCT's transfer report
    for i in range(1, printers.Length() + 1):
        printers.Value(i).SetTraceLevel(Message_Gravity.Message_Fail)
    fmt = TCollection_ExtendedString("MDTV-XCAF")
    doc = TDocStd_Document(fmt)
    XCAFApp_Application.GetApplication_s().NewDocument(fmt, doc)
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, 1.0e-3)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    name = lambda label, n: TDataStd_Name.Set_s(label, TCollection_ExtendedString(n))
    assembly = st.NewShape(); name(assembly, "assembly")
    ball = st.AddShape(BRepPrimAPI_MakeSphere(10.0).Shape(), False); name(ball, "ball")
    block = st.AddShape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), False); name(block, "block")
    to_ball = gp_Trsf(); to_ball.SetTranslation(gp_Vec(20.0, 0.0, 0.0))
    st.AddComponent(assembly, ball, TopLoc_Location(to_ball))
    name(st.AddComponent(assembly, block, TopLoc_Location()), "block_a")
    rot = gp_Trsf(); rot.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.pi / 2)
    shift = gp_Trsf(); shift.SetTranslation(gp_Vec(0.0, 50.0, 0.0))
    name(st.AddComponent(assembly, block, TopLoc_Location(shift.Multiplied(rot))), "block_b")
    st.UpdateAssemblies()
    w = STEPCAFControl_Writer(); w.SetNameMode(True)
    if not w.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs):
        raise RuntimeError("STEP transfer failed")
    if w.Write(filename) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError("STEP write failed")

)py";

// write the assembly with the bindings; false if they cannot be imported
bool write_test_assembly_with_ocp(const std::string &file) {
  if (!Py_IsInitialized()) PythonEnv::initialize();
  GILGuard gil;
  PyPtr ocp(PyImport_ImportModule("OCP"));
  if (!ocp) {
    PyErr_Clear();
    return false;
  }
  PyPtr code(Py_CompileString(kWriter, "test_cad_step_writer.py", Py_file_input));
  REQUIRE(code);
  PyPtr mod(PyImport_ExecCodeModule("riot_test_cad_step_writer", code.get()));
  REQUIRE(mod);
  PyPtr res(PyObject_CallMethod(mod.get(), "write_test_assembly", "s", file.c_str()));
  if (!res) FAIL("writing the test STEP file: " + fetch_python_error());
  return true;
}

} // namespace

TEST_CASE("CAD STEP (Python OCP reader): parts, instances, placement, and units",
          "[cad][step]") {
#ifdef RIOT_ENABLE_OCCT
  // riot reads STEP with the linked OCCT then, and importing the bindings would load a
  // second, different OCCT into the process
  SKIP("riot is linked against Open CASCADE, so the Python reader is not used");
#endif
  if (!write_test_assembly_with_ocp(kStepFile))
    SKIP("OCCT Python bindings (module OCP) are not installed");
  check_step_reader(read_step_python);
  std::remove(kStepFile.c_str());
}
