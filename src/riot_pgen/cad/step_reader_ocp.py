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

"""Read and tessellate a named part of a STEP file with OCCT's Python bindings.

This is the STEP reader riot uses when it is built with Python but without a linked
Open CASCADE (RIOT_BUILD_CAD=OFF). It is compiled into the riot executable, so only the
bindings themselves must be importable: ``pip install cadquery-ocp`` (module ``OCP``).

It mirrors src/riot_pgen/cad/step_reader.cpp step for step, so both produce the same
surface: find the part by label anywhere in the assembly tree, keep the placement of
each instance, heal, tessellate, and gather the triangles with outward orientation.
"""

import numpy as np


def _import_ocp():
    try:
        import OCP  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "reading STEP files needs Open CASCADE. Install its Python bindings in the "
            "Python environment riot runs with (pip install cadquery-ocp), or rebuild "
            "riot with -DRIOT_BUILD_CAD=ON against an installed Open CASCADE. "
            "(import OCP failed: %s)" % e
        )


class _Quiet:
    """Show only failures from OCCT's message printers while reading."""

    def __enter__(self):
        from OCP.Message import Message, Message_Gravity

        self.printers = []
        seq = Message.DefaultMessenger_s().Printers()
        for i in range(1, seq.Length() + 1):
            p = seq.Value(i)
            self.printers.append((p, p.GetTraceLevel()))
            p.SetTraceLevel(Message_Gravity.Message_Fail)
        return self

    def __exit__(self, *args):
        for p, level in self.printers:
            p.SetTraceLevel(level)
        return False


def _label_name(label):
    from OCP.TDataStd import TDataStd_Name

    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def _collect(label, parent_loc, target, found, names):
    from OCP.collections import Sequence_TDF_Label
    from OCP.TDF import TDF_Label
    from OCP.XCAFDoc import XCAFDoc_ShapeTool as ST

    loc = parent_loc
    proto = label
    name = _label_name(label)
    ref_name = ""
    if ST.IsReference_s(label):
        loc = parent_loc.Multiplied(ST.GetLocation_s(label))
        proto = TDF_Label()
        ST.GetReferredShape_s(label, proto)
        ref_name = _label_name(proto)
    if name:
        names.append(name)
    if ref_name and ref_name != name:
        names.append(ref_name)

    if target == "*" or name == target or (ref_name and ref_name == target):
        shape = ST.GetShape_s(proto)
        if not shape.IsNull():
            found.append(shape.Moved(loc))
        return
    if ST.IsAssembly_s(proto):
        comps = Sequence_TDF_Label()
        ST.GetComponents_s(proto, comps, False)
        for i in range(1, comps.Length() + 1):
            _collect(comps.Value(i), loc, target, found, names)


def _doc_meters_per_unit(doc):
    # XCAFDoc_DocumentTool::GetLengthUnit returns through a double&, which the
    # bindings cannot pass back, so read the attribute it reads
    from OCP.XCAFDoc import XCAFDoc_LengthUnit

    attr = XCAFDoc_LengthUnit()
    if doc.Main().Root().FindAttribute(XCAFDoc_LengthUnit.GetID_s(), attr):
        value = attr.GetUnitValue()
        if value > 0.0:
            return value
    return 1.0e-3  # OCCT's historical default, millimeters


def read_step(
    filename, part, meters_per_target_unit, linear_deflection, angular_deflection, heal
):
    """Tessellate the part labeled ``part`` ("*" for everything) of a STEP file.

    ``linear_deflection`` is in the target unit, whose size in meters is
    ``meters_per_target_unit``. Returns (vertices, triangles, untriangulated faces):
    an (N, 3) float64 array in the target unit, an (M, 3) int32 array of vertex indices
    oriented with outward normals, and the number of faces that could not be
    tessellated.
    """
    _import_ocp()
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.Bnd import Bnd_Box
    from OCP.collections import Sequence_TDF_Label
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_Orientation, TopAbs_ShapeEnum
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Compound
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    with _Quiet():
        fmt = TCollection_ExtendedString("MDTV-XCAF")
        doc = TDocStd_Document(fmt)
        XCAFApp_Application.GetApplication_s().NewDocument(fmt, doc)

        reader = STEPCAFControl_Reader()
        reader.SetColorMode(False)
        reader.SetNameMode(True)
        reader.SetLayerMode(False)
        if reader.ReadFile(filename) != IFSelect_ReturnStatus.IFSelect_RetDone:
            raise RuntimeError("Failed to read STEP file: " + filename)
        if not reader.Transfer(doc):
            raise RuntimeError(
                "Failed to transfer STEP file into an XDE document: " + filename
            )

        to_unit = _doc_meters_per_unit(doc) / meters_per_target_unit

        tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        free_labels = Sequence_TDF_Label()
        tool.GetFreeShapes(free_labels)
        found, names = [], []
        for i in range(1, free_labels.Length() + 1):
            _collect(free_labels.Value(i), TopLoc_Location(), part, found, names)
        if not found:
            listed = " ".join('"%s"' % n for n in sorted(set(names)))
            raise RuntimeError(
                'Part "%s" not found in STEP file %s. Labels in the file: %s'
                % (part, filename, listed)
            )

        comp = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(comp)
        for s in found:
            if heal:
                fixer = ShapeFix_Shape(s)
                fixer.Perform()
                builder.Add(comp, fixer.Shape())
            else:
                builder.Add(comp, s)

        box = Bnd_Box()
        BRepBndLib.Add_s(comp, box, False)
        diag = 0.0 if box.IsVoid() else float(np.sqrt(box.SquareExtent()))
        defl = max(linear_deflection / to_unit, 1.0e-6 * diag)
        mesher = BRepMesh_IncrementalMesh(comp, defl, False, angular_deflection, True)
        if not mesher.IsDone():
            raise RuntimeError("Tessellation of STEP part failed")

        verts, tris = [], []
        nverts = 0
        untriangulated = 0
        explorer = TopExp_Explorer(comp, TopAbs_ShapeEnum.TopAbs_FACE)
        while explorer.More():
            face = TopoDS.Face(explorer.Current())
            explorer.Next()
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is None:
                untriangulated += 1
                continue
            nn, nt = tri.NbNodes(), tri.NbTriangles()
            p = np.empty((nn, 3))
            for i in range(nn):
                q = tri.Node(i + 1)
                p[i] = (q.X(), q.Y(), q.Z())
            trsf = loc.Transformation()
            m = np.array([[trsf.Value(r, c) for c in range(1, 5)] for r in range(1, 4)])
            p = p @ m[:, :3].T + m[:, 3]
            t = np.empty((nt, 3), dtype=np.int64)
            for i in range(nt):
                t[i] = tri.Triangle(i + 1).Get()
            if face.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
                t = t[:, [0, 2, 1]]
            verts.append(p * to_unit)
            tris.append(t - 1 + nverts)
            nverts += nn

    if not tris:
        raise RuntimeError('STEP part "%s" has no faces' % part)
    return (
        np.ascontiguousarray(np.concatenate(verts), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(tris), dtype=np.int32),
        untriangulated,
    )
