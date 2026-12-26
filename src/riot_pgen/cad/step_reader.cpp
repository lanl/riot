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
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

// ---- OCCT (github.com/Open-Cascade-SAS/OCCT) ----
#include <BRepBndLib.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <Poly_Triangulation.hxx>
#include <STEPCAFControl_Reader.hxx>
#include <ShapeFix_Shape.hxx>
#include <Standard_Version.hxx>
#include <TDF_LabelSequence.hxx>
#include <TDataStd_Name.hxx>
#include <TDocStd_Document.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Face.hxx>
#include <XCAFApp_Application.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include <gp_Pnt.hxx>
#include <gp_Trsf.hxx>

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

namespace {

std::string label_name(const TDF_Label &label) {
  Handle(TDataStd_Name) attr;
  if (label.FindAttribute(TDataStd_Name::GetID(), attr)) {
    TCollection_AsciiString ascii(attr->Get());
    return ascii.ToCString();
  }
  return {};
}

// Walk the assembly tree. A label matches if its own name or (for an instance) the name
// of the shape it refers to equals `target`; the whole subtree under a match is taken,
// placed by the product of the instance locations above it.
void collect(const Handle(XCAFDoc_ShapeTool) & tool, const TDF_Label &label,
             const TopLoc_Location &parent, const std::string &target,
             std::vector<TopoDS_Shape> &found, std::vector<std::string> &names) {
  TopLoc_Location loc = parent;
  TDF_Label proto = label;
  std::string name = label_name(label), ref_name;
  if (XCAFDoc_ShapeTool::IsReference(label)) {
    loc = parent * XCAFDoc_ShapeTool::GetLocation(label);
    XCAFDoc_ShapeTool::GetReferredShape(label, proto);
    ref_name = label_name(proto);
  }
  if (!name.empty()) names.push_back(name);
  if (!ref_name.empty() && ref_name != name) names.push_back(ref_name);

  if (target == "*" || name == target || (!ref_name.empty() && ref_name == target)) {
    TopoDS_Shape s = XCAFDoc_ShapeTool::GetShape(proto);
    if (!s.IsNull()) found.push_back(s.Moved(loc));
    return;
  }
  if (XCAFDoc_ShapeTool::IsAssembly(proto)) {
    TDF_LabelSequence comps;
    XCAFDoc_ShapeTool::GetComponents(proto, comps, Standard_False);
    for (Standard_Integer i = 1; i <= comps.Length(); i++)
      collect(tool, comps.Value(i), loc, target, found, names);
  }
}

} // namespace

TriMesh read_step(const std::string &filename, const StepOptions &opts) {
  Handle(TDocStd_Document) doc;
  Handle(XCAFApp_Application) app = XCAFApp_Application::GetApplication();
  app->NewDocument("MDTV-XCAF", doc);

  STEPCAFControl_Reader reader;
  reader.SetColorMode(Standard_False);
  reader.SetNameMode(Standard_True);
  reader.SetLayerMode(Standard_False);
  if (reader.ReadFile(filename.c_str()) != IFSelect_RetDone)
    throw std::runtime_error("Failed to read STEP file: " + filename);
  if (!reader.Transfer(doc))
    throw std::runtime_error("Failed to transfer STEP file into an XDE document: " +
                             filename);

  // OCCT converts the file's own unit to the document's; find out what that is
  double doc_m_per_unit = 1.e-3; // OCCT's historical default, millimeters
#if OCC_VERSION_HEX >= 0x070600
  {
    Standard_Real scale = 0.0;
    if (XCAFDoc_DocumentTool::GetLengthUnit(doc, scale) && scale > 0.0)
      doc_m_per_unit = scale;
  }
#endif
  const double to_unit = doc_m_per_unit / meters_per_unit(opts.length_unit);

  Handle(XCAFDoc_ShapeTool) tool = XCAFDoc_DocumentTool::ShapeTool(doc->Main());
  if (tool.IsNull()) throw std::runtime_error("No shapes found in STEP file " + filename);
  TDF_LabelSequence free_labels;
  tool->GetFreeShapes(free_labels);
  std::vector<TopoDS_Shape> found;
  std::vector<std::string> names;
  for (Standard_Integer i = 1; i <= free_labels.Length(); i++)
    collect(tool, free_labels.Value(i), TopLoc_Location(), opts.part, found, names);
  if (found.empty()) {
    std::ostringstream os;
    os << "Part \"" << opts.part << "\" not found in STEP file " << filename
       << ". Labels in the file:";
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto &n : names)
      os << " \"" << n << "\"";
    throw std::runtime_error(os.str());
  }

  // gather everything that matched into one compound
  TopoDS_Compound comp;
  BRep_Builder builder;
  builder.MakeCompound(comp);
  for (auto &s : found) {
    if (opts.heal) {
      Handle(ShapeFix_Shape) fixer = new ShapeFix_Shape(s);
      fixer->Perform();
      builder.Add(comp, fixer->Shape());
    } else {
      builder.Add(comp, s);
    }
  }

  // tessellate. Deflection is given in length_unit; OCCT works in document units.
  Bnd_Box box;
  BRepBndLib::Add(comp, box, false);
  double diag = box.IsVoid() ? 0.0 : std::sqrt(box.SquareExtent());
  double defl = opts.linear_deflection / to_unit;
  // guard against tessellating a large part at an absurd resolution
  defl = std::max(defl, 1.e-6 * diag);
  BRepMesh_IncrementalMesh mesher(comp, defl, Standard_False, opts.angular_deflection,
                                  Standard_True);
  if (!mesher.IsDone()) throw std::runtime_error("Tessellation of STEP part failed");

  TriMesh mesh;
  int64_t untriangulated = 0;
  for (TopExp_Explorer ex(comp, TopAbs_FACE); ex.More(); ex.Next()) {
    const TopoDS_Face &face = TopoDS::Face(ex.Current());
    TopLoc_Location loc;
    Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(face, loc);
    if (tri.IsNull()) {
      untriangulated++;
      continue;
    }
    const gp_Trsf trsf = loc.Transformation();
    const auto base = static_cast<int32_t>(mesh.verts.size());
    for (Standard_Integer i = 1; i <= tri->NbNodes(); i++) {
#if OCC_VERSION_HEX >= 0x070600
      gp_Pnt p = tri->Node(i);
#else
      gp_Pnt p = tri->Nodes()(i);
#endif
      p.Transform(trsf);
      mesh.verts.push_back({p.X() * to_unit, p.Y() * to_unit, p.Z() * to_unit});
    }
    const bool reversed = (face.Orientation() == TopAbs_REVERSED);
    for (Standard_Integer i = 1; i <= tri->NbTriangles(); i++) {
      Standard_Integer n1, n2, n3;
#if OCC_VERSION_HEX >= 0x070600
      tri->Triangle(i).Get(n1, n2, n3);
#else
      tri->Triangles()(i).Get(n1, n2, n3);
#endif
      if (reversed) std::swap(n2, n3);
      mesh.tris.push_back({base + n1 - 1, base + n2 - 1, base + n3 - 1});
    }
  }
  if (untriangulated > 0) {
    // leaves holes; the closure check downstream reports them and picks a robust rule
    std::cerr << "### WARNING: " << untriangulated << " faces of STEP part \""
              << opts.part << "\" could not be tessellated" << std::endl;
  }
  if (mesh.tris.empty())
    throw std::runtime_error("STEP part \"" + opts.part + "\" has no faces");
  return mesh;
}

} // namespace riot_cad
