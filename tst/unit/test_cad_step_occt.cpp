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

// Unit tests for the C++ STEP reader (src/riot_pgen/cad/step_reader_occt.cpp), built
// with RIOT_BUILD_CAD against an installed Open CASCADE. The test file is written with
// OCCT's own STEP writer; see test_cad_step_checks.hpp for what is checked.

#include <cstdio>

#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeSphere.hxx>
#include <STEPCAFControl_Writer.hxx>
#include <TDataStd_Name.hxx>
#include <TDocStd_Document.hxx>
#include <TopLoc_Location.hxx>
#include <XCAFApp_Application.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include <gp_Ax1.hxx>
#include <gp_Trsf.hxx>

#include "test_cad_step_checks.hpp"

using namespace riot_cad_test;

namespace {
void write_test_assembly(const std::string &file) {
  QuietOCCT quiet;
  Handle(TDocStd_Document) doc;
  XCAFApp_Application::GetApplication()->NewDocument("MDTV-XCAF", doc);
  XCAFDoc_DocumentTool::SetLengthUnit(doc, 1.e-3); // millimeters
  Handle(XCAFDoc_ShapeTool) st = XCAFDoc_DocumentTool::ShapeTool(doc->Main());

  TDF_Label assembly = st->NewShape();
  TDataStd_Name::Set(assembly, "assembly");
  TDF_Label ball = st->AddShape(BRepPrimAPI_MakeSphere(10.0).Shape(), false);
  TDataStd_Name::Set(ball, "ball");
  TDF_Label block = st->AddShape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), false);
  TDataStd_Name::Set(block, "block");

  gp_Trsf to_ball;
  to_ball.SetTranslation(gp_Vec(20.0, 0.0, 0.0));
  st->AddComponent(assembly, ball, TopLoc_Location(to_ball));
  TDF_Label a = st->AddComponent(assembly, block, TopLoc_Location());
  TDataStd_Name::Set(a, "block_a");
  gp_Trsf rot, shift;
  rot.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), M_PI / 2);
  shift.SetTranslation(gp_Vec(0.0, 50.0, 0.0));
  TDF_Label b = st->AddComponent(assembly, block, TopLoc_Location(shift * rot));
  TDataStd_Name::Set(b, "block_b");
  st->UpdateAssemblies();

  STEPCAFControl_Writer writer;
  writer.SetNameMode(true);
  REQUIRE(writer.Transfer(doc, STEPControl_AsIs));
  REQUIRE(writer.Write(file.c_str()) == IFSelect_RetDone);
}
} // namespace

TEST_CASE("CAD STEP (C++ OCCT reader): parts, instances, placement, and units",
          "[cad][step]") {
  write_test_assembly(kStepFile);
  check_step_reader(read_step_occt);
  std::remove(kStepFile.c_str());
}
