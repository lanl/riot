//========================================================================================
// (C) (or copyright) 2020-2026. Triad National Security, LLC. All rights reserved.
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

// mask_type = cad: a region whose shape is a solid from an STL or STEP file.
//
// Both formats are reduced to a triangulated surface (STEP via OCCT tessellation, when
// built with RIOT_BUILD_CAD), and the region mask classifies batches of sample points
// against that surface directly (see cad/mesh_solid.hpp). Rank 0 reads and prepares the
// surface and broadcasts it, so the file is read once per run.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <globals.hpp>
#include <utils/error_checking.hpp>

#include "cad/mesh_solid.hpp"
#include "cad/step_reader.hpp"
#include "cad/tri_mesh.hpp"
#include "region_primitives.hpp"

namespace {

std::string lower_extension(const std::string &file) {
  const auto dot = file.find_last_of('.');
  if (dot == std::string::npos) return "";
  std::string ext = file.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  return ext;
}

// smallest spacing at which the region masks will ever be sampled: the finest cell
// width, further divided by the volume-fraction subcell refinement
Real finest_sample_spacing(ParameterInput *pin) {
  int amr_levels = 1;
  if (pin->DoesParameterExist("parthenon/mesh", "refinement") &&
      pin->GetString("parthenon/mesh", "refinement") != "none") {
    amr_levels = pin->GetOrAddInteger("parthenon/mesh", "numlevel", 1);
  }
  const int nlev_max = pin->DoesParameterExist("regions", "nlev_max")
                           ? pin->GetInteger("regions", "nlev_max")
                           : 0;
  Real dx = std::numeric_limits<Real>::max();
  for (int d = 1; d <= 3; d++) {
    const std::string sd = std::to_string(d);
    const int nx = pin->GetInteger("parthenon/mesh", "nx" + sd);
    if (nx <= 1) continue;
    const Real len = pin->GetReal("parthenon/mesh", "x" + sd + "max") -
                     pin->GetReal("parthenon/mesh", "x" + sd + "min");
    dx = std::min(dx, len / nx);
  }
  return dx / (1 << (amr_levels - 1)) / (1 << nlev_max);
}

#ifdef MPI_PARALLEL
void broadcast(riot_cad::TriMesh &mesh) {
  int64_t sizes[2] = {static_cast<int64_t>(mesh.verts.size()),
                      static_cast<int64_t>(mesh.tris.size())};
  PARTHENON_MPI_CHECK(MPI_Bcast(sizes, 2, MPI_INT64_T, 0, MPI_COMM_WORLD));
  mesh.verts.resize(sizes[0]);
  mesh.tris.resize(sizes[1]);
  // in chunks, to stay below the int count limit of MPI
  auto bcast = [](void *data, int64_t count, MPI_Datatype type) {
    constexpr int64_t chunk = 1 << 28;
    for (int64_t off = 0; off < count; off += chunk) {
      const int n = static_cast<int>(std::min(chunk, count - off));
      if (type == MPI_DOUBLE) {
        PARTHENON_MPI_CHECK(
            MPI_Bcast(static_cast<double *>(data) + off, n, type, 0, MPI_COMM_WORLD));
      } else {
        PARTHENON_MPI_CHECK(
            MPI_Bcast(static_cast<int32_t *>(data) + off, n, type, 0, MPI_COMM_WORLD));
      }
    }
  };
  bcast(mesh.verts.data(), 3 * sizes[0], MPI_DOUBLE);
  bcast(mesh.tris.data(), 3 * sizes[1], MPI_INT32_T);
}
#endif

} // namespace

namespace region_primitives {

//----------------------------------------------------------------------------------------
//! \fn  mask_func_t cad
//! \brief mask function of a region defined by a solid in an STL or STEP file
mask_func_t cad(ParameterInput *pin, const std::string &block) {
  using namespace riot_cad;
  const std::string file =
      pin->GetString(block, "cadfile", "STL (.stl) or STEP (.step/.stp) file");
  const std::string default_part =
      pin->DoesParameterExist(block, "name") ? pin->GetString(block, "name") : "";
  const bool part_given = pin->DoesParameterExist(block, "part");
  const std::string part = pin->GetOrAddString(
      block, "part", default_part,
      "Label of the part to extract (STEP), or of the solid section (ASCII STL). "
      "Defaults to the region name. \"*\" takes everything in a STEP file.");
  const bool invert = pin->GetOrAddBoolean(block, "invert", false);

  Transform xform;
  xform.scale = pin->GetOrAddReal(block, "scale", 1.0,
                                  "Factor converting file coordinates to riot units");
  {
    auto tr = pin->GetOrAddVector<Real>(block, "translate", std::vector<Real>{0, 0, 0},
                                        "Offset applied after scaling and rotation");
    auto ax = pin->GetOrAddVector<Real>(block, "rotate_axis", std::vector<Real>{0, 0, 1},
                                        "Axis of rotation applied after scaling");
    PARTHENON_REQUIRE_THROWS(tr.size() == 3 && ax.size() == 3,
                             block + ": translate and rotate_axis need 3 components");
    for (int d = 0; d < 3; d++) {
      xform.translate[d] = tr[d];
      xform.rotate_axis[d] = ax[d];
    }
  }
  xform.rotate_angle_deg =
      pin->GetOrAddReal(block, "rotate_angle", 0.0, "Rotation angle in degrees");
  const Rule rule = rule_from_string(pin->GetOrAddString(
      block, "inside_rule", "auto",
      "Inside/outside test: auto, nonzero, parity, vote, or winding"));
  const Real weld_tol_in = pin->GetOrAddReal(
      block, "weld_tolerance", -1.0,
      "Vertices closer than this (riot units) are merged; < 0 picks 1e-8 of the size");
  const std::string tess_out = pin->GetOrAddString(
      block, "surface_output", "",
      "If set, rank 0 writes the final (transformed) surface to this STL file");

  const std::string ext = lower_extension(file);
  const bool is_step = (ext == "step" || ext == "stp");
  PARTHENON_REQUIRE_THROWS(is_step || ext == "stl",
                           block + ": cadfile must end in .stl, .step, or .stp");

  StepOptions step_opts;
  if (is_step) {
    step_opts.part = part;
    step_opts.length_unit = pin->GetOrAddString(
        block, "length_unit", "mm",
        "Unit that STEP coordinates are converted to before scale is applied");
    const Real defl = pin->GetOrAddReal(
        block, "deflection", -1.0,
        "Tessellation chord tolerance in riot units; < 0 uses a quarter of the finest "
        "sampling spacing");
    step_opts.linear_deflection =
        (defl > 0.0 ? defl : 0.25 * finest_sample_spacing(pin)) / std::abs(xform.scale);
    step_opts.angular_deflection = pin->GetOrAddReal(
        block, "angular_deflection", 0.1, "Tessellation angle tolerance in radians");
    step_opts.heal =
        pin->GetOrAddBoolean(block, "heal", true, "Run ShapeFix on the part");
  }
  PARTHENON_REQUIRE_THROWS(!is_step || std::string(step_reader_kind()) != "",
                           block +
                               ": this riot was built without Python or Open CASCADE, "
                               "so it cannot read STEP files. Export the part as STL, "
                               "or see the CAD section of the documentation.");

  TriMesh mesh;
  std::string load_error, load_note;
  if (parthenon::Globals::my_rank == 0) {
    try {
      if (is_step) {
        mesh = read_step(file, step_opts);
        load_note = std::string("(read with ") + step_reader_kind() + ")";
      } else {
        bool matched = false;
        mesh = read_stl(file, part, &matched);
        if (part_given && !matched)
          load_note = "(no solid named \"" + part + "\"; whole file used)";
      }
      apply(mesh, xform);
      const Real wtol = weld_tol_in >= 0.0 ? weld_tol_in : 1.e-8 * mesh.bbox_diagonal();
      weld(mesh, wtol);
    } catch (const std::exception &e) {
      load_error = e.what();
      mesh = TriMesh();
    }
  }
#ifdef MPI_PARALLEL
  {
    // share failure with every rank so they all abort the same way
    int failed = !load_error.empty();
    PARTHENON_MPI_CHECK(MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD));
    if (failed && load_error.empty()) load_error = "failed on rank 0";
    if (!failed) broadcast(mesh);
  }
#endif
  PARTHENON_REQUIRE_THROWS(load_error.empty(),
                           block + ": could not load " + file + ": " + load_error);

  auto solid = std::make_shared<MeshSolid>(std::move(mesh), rule);
  if (parthenon::Globals::my_rank == 0) {
    const auto &rep = solid->report();
    std::cout << block << ": " << file << (part.empty() ? "" : " [" + part + "] ")
              << load_note << ": " << rep.summary() << "; rule "
              << to_string(solid->rule()) << std::endl;
    if (rep.closure == Closure::open) {
      PARTHENON_WARN(block + ": CAD surface is not closed; inside/outside near the "
                             "holes is approximate. Consider repairing it or raising "
                             "weld_tolerance.");
    }
    if (!tess_out.empty()) write_stl(tess_out, solid->mesh(), block);
  }

  return [solid, invert](const sample_positions_t &x) {
    const std::size_t n = x.size();
    std::vector<char> in(n);
    if constexpr (std::is_same_v<Real, double>) {
      if (n > 0) solid->classify(x.vec.data(), n, in.data());
    } else {
      std::vector<double> xd(x.vec.begin(), x.vec.begin() + 3 * n);
      if (n > 0) solid->classify(xd.data(), n, in.data());
    }
    mask_t mask(n);
    for (std::size_t i = 0; i < n; i++)
      mask[i] = static_cast<bool>(in[i]) ^ invert;
    return mask;
  };
}

} // namespace region_primitives
