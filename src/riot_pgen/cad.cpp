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
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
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
// Ranks that share one copy of each CAD surface (all ranks on a node, or groups of
// <regions>/cad_ranks_per_copy of them), and the communicator of each group's first rank.
// World rank 0, which reads the files, is always a group leader.
struct ShareComms {
  MPI_Comm group = MPI_COMM_NULL, leaders = MPI_COMM_NULL;
  int group_rank = 0, group_size = 1, num_leaders = 1;
};
const ShareComms &share_comms(ParameterInput *pin) {
  static ShareComms c;
  static bool made = false;
  if (made) return c;
  const int per_copy = pin->GetOrAddInteger("regions", "cad_ranks_per_copy", 0,
                                            "Ranks sharing one copy of each CAD surface "
                                            "in memory; 0 means all ranks on a node");
  int world_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm node;
  PARTHENON_MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
                                          world_rank, MPI_INFO_NULL, &node));
  if (per_copy > 0) {
    int node_rank;
    MPI_Comm_rank(node, &node_rank);
    PARTHENON_MPI_CHECK(MPI_Comm_split(node, node_rank / per_copy, world_rank, &c.group));
    MPI_Comm_free(&node);
  } else {
    c.group = node;
  }
  MPI_Comm_rank(c.group, &c.group_rank);
  MPI_Comm_size(c.group, &c.group_size);
  PARTHENON_MPI_CHECK(MPI_Comm_split(
      MPI_COMM_WORLD, c.group_rank == 0 ? 0 : MPI_UNDEFINED, world_rank, &c.leaders));
  int leader = (c.group_rank == 0);
  PARTHENON_MPI_CHECK(
      MPI_Allreduce(&leader, &c.num_leaders, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD));
  made = true;
  return c;
}

void broadcast(riot_cad::TriMesh &mesh, MPI_Comm comm) {
  int64_t sizes[2] = {static_cast<int64_t>(mesh.verts.size()),
                      static_cast<int64_t>(mesh.tris.size())};
  PARTHENON_MPI_CHECK(MPI_Bcast(sizes, 2, MPI_INT64_T, 0, comm));
  mesh.verts.resize(sizes[0]);
  mesh.tris.resize(sizes[1]);
  // in chunks, to stay below the int count limit of MPI
  auto bcast = [comm](void *data, int64_t bytes) {
    constexpr int64_t chunk = 1 << 30;
    for (int64_t off = 0; off < bytes; off += chunk) {
      const int n = static_cast<int>(std::min(chunk, bytes - off));
      PARTHENON_MPI_CHECK(
          MPI_Bcast(static_cast<char *>(data) + off, n, MPI_BYTE, 0, comm));
    }
  };
  bcast(mesh.verts.data(), sizes[0] * static_cast<int64_t>(sizeof(riot_cad::Vec3)));
  bcast(mesh.tris.data(), sizes[1] * static_cast<int64_t>(sizeof(riot_cad::Tri)));
}

// An MPI shared-memory window holding a solid's image. Freeing it is collective over
// the group, which riot does by releasing the region data on every rank together.
struct SharedImage {
  MPI_Win win = MPI_WIN_NULL;
  ~SharedImage() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized && win != MPI_WIN_NULL) MPI_Win_free(&win);
  }
};

// on the group leader, `built` is the solid to share; returns the group's shared copy
std::shared_ptr<riot_cad::MeshSolid> share(std::unique_ptr<riot_cad::MeshSolid> built,
                                           const ShareComms &c) {
  uint64_t bytes = built ? built->image_bytes() : 0;
  PARTHENON_MPI_CHECK(MPI_Bcast(&bytes, 1, MPI_UINT64_T, 0, c.group));
  auto owner = std::make_shared<SharedImage>();
  void *mine = nullptr;
  PARTHENON_MPI_CHECK(
      MPI_Win_allocate_shared(static_cast<MPI_Aint>(c.group_rank == 0 ? bytes : 0), 1,
                              MPI_INFO_NULL, c.group, &mine, &owner->win));
  MPI_Aint size;
  int disp;
  void *image = nullptr;
  PARTHENON_MPI_CHECK(MPI_Win_shared_query(owner->win, 0, &size, &disp, &image));
  PARTHENON_MPI_CHECK(MPI_Win_fence(0, owner->win));
  if (c.group_rank == 0) std::memcpy(image, built->image(), bytes);
  PARTHENON_MPI_CHECK(MPI_Win_fence(0, owner->win));
  built.reset(); // the leader's private copy
  return std::make_shared<riot_cad::MeshSolid>(image, owner);
}
#endif

std::string format_bytes(double b) {
  const char *units[] = {"B", "KB", "MB", "GB", "TB"};
  int u = 0;
  while (b >= 1024.0 && u < 4) {
    b /= 1024.0;
    u++;
  }
  std::ostringstream os;
  os << std::setprecision(3) << b << " " << units[u];
  return os.str();
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

using riot_cad::Vec3;
Vec3 unit(const Vec3 &a, const std::string &what) {
  const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  PARTHENON_REQUIRE_THROWS(n > 0.0, what + " must not be the zero vector");
  return {a[0] / n, a[1] / n, a[2] / n};
}
Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
Vec3 read_vec3(ParameterInput *pin, const std::string &block, const std::string &name,
               const Vec3 &def, const std::string &doc) {
  auto v = pin->GetOrAddVector<Real>(block, name,
                                     std::vector<Real>{def[0], def[1], def[2]}, doc);
  PARTHENON_REQUIRE_THROWS(v.size() == 3, block + "/" + name + " needs 3 components");
  return {v[0], v[1], v[2]};
}

// How a 3D part maps onto riot's reduced-dimension sampling. Riot samples the x-z plane
// (x = radius) in cylindrical runs and the positive x axis in spherical runs. These
// options say which part of the model that is: the part is moved rigidly so that the
// chosen axis, origin, and slice land there. Defaults leave the part where it is.
struct SymmetryFrame {
  bool identity = true;
  std::array<Vec3, 3> rows{Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
  Vec3 origin{0, 0, 0};
  std::string describe;
};

SymmetryFrame symmetry_frame(ParameterInput *pin, const std::string &block,
                             const region_primitives::SamplingGeometry &g) {
  using Coords = region_primitives::SamplingGeometry::Coords;
  SymmetryFrame f;
  if (g.coords == Coords::cartesian) return f;
  const bool cyl = (g.coords == Coords::cylindrical);
  const Vec3 origin = read_vec3(
      pin, block, "symmetry_origin", {0, 0, 0},
      cyl ? "Point on the model's symmetry axis that maps to riot's r = 0, z = 0"
          : "Point of the model at riot's r = 0");
  const Vec3 slice = read_vec3(
      pin, block, "slice_direction", {1, 0, 0},
      cyl ? "Model direction of riot's +r: selects the azimuthal half-plane sampled"
          : "Model direction along which riot's radius is sampled");
  if (cyl) {
    const Vec3 axis = read_vec3(pin, block, "symmetry_axis", {0, 0, 1},
                                "Model direction of riot's symmetry (+z) axis");
    const Vec3 a = unit(axis, block + "/symmetry_axis");
    const double s_a = slice[0] * a[0] + slice[1] * a[1] + slice[2] * a[2];
    Vec3 e{slice[0] - s_a * a[0], slice[1] - s_a * a[1], slice[2] - s_a * a[2]};
    const double sn =
        std::sqrt(slice[0] * slice[0] + slice[1] * slice[1] + slice[2] * slice[2]);
    const double en = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    PARTHENON_REQUIRE_THROWS(en > 1.e-8 * sn,
                             block + "/slice_direction must not be parallel to "
                                     "symmetry_axis");
    e = {e[0] / en, e[1] / en, e[2] / en};
    // riot's x (radius), y (normal to the sampled plane), z (axis)
    f.rows = {e, cross(a, e), a};
    f.identity = (axis == Vec3{0, 0, 1} && slice == Vec3{1, 0, 0});
  } else {
    const Vec3 d = unit(slice, block + "/slice_direction");
    const Vec3 helper = std::abs(d[0]) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    const Vec3 e2 = unit(cross(d, helper), "slice helper");
    f.rows = {d, e2, cross(d, e2)};
    f.identity = (slice == Vec3{1, 0, 0});
  }
  f.origin = origin;
  f.identity = f.identity && origin == Vec3{0, 0, 0};
  return f;
}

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

  const auto sampling = sampling_geometry(pin);
  const SymmetryFrame frame = symmetry_frame(pin, block, sampling);
  SamplingRestriction restriction;
  for (int d = 0; d < 3; d++) {
    restriction.fixed[d] = sampling.fixed[d];
    restriction.value[d] = sampling.value[d];
  }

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
  const auto t_load = std::chrono::steady_clock::now();
  double load_seconds = 0.0, build_seconds = 0.0;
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
      if (!frame.identity) apply_frame(mesh, frame.rows, frame.origin);
      const Real wtol = weld_tol_in >= 0.0 ? weld_tol_in : 1.e-8 * mesh.bbox_diagonal();
      weld(mesh, wtol);
      if (mesh.tris.empty()) throw std::runtime_error("the surface has no triangles");
      if (!tess_out.empty()) write_stl(tess_out, mesh, block);
    } catch (const std::exception &e) {
      load_error = e.what();
      mesh = TriMesh();
    }
    load_seconds = seconds_since(t_load);
  }
#ifdef MPI_PARALLEL
  const ShareComms &comms = share_comms(pin);
  {
    // share failure with every rank so they all abort the same way
    int failed = !load_error.empty();
    PARTHENON_MPI_CHECK(MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD));
    if (failed) {
      // and with rank 0's reason, which is the only one that knows it
      int len = static_cast<int>(load_error.size());
      PARTHENON_MPI_CHECK(MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD));
      load_error.resize(len);
      PARTHENON_MPI_CHECK(MPI_Bcast(load_error.data(), len, MPI_CHAR, 0, MPI_COMM_WORLD));
    }
  }
#endif
  PARTHENON_REQUIRE_THROWS(load_error.empty(),
                           block + ": could not load " + file + ": " + load_error);

  // one copy of the solid per group of ranks: built by the group's leader, then shared
  std::shared_ptr<MeshSolid> solid;
  int ranks_per_copy = 1, copies = 1;
  const auto t_build = std::chrono::steady_clock::now();
#ifdef MPI_PARALLEL
  std::unique_ptr<MeshSolid> built;
  if (comms.group_rank == 0) {
    broadcast(mesh, comms.leaders);
    built = std::make_unique<MeshSolid>(std::move(mesh), rule, restriction);
  }
  mesh = TriMesh();
  build_seconds = seconds_since(t_build);
  solid = share(std::move(built), comms);
  ranks_per_copy = comms.group_size;
  copies = comms.num_leaders;
#else
  solid = std::make_shared<MeshSolid>(std::move(mesh), rule, restriction);
  build_seconds = seconds_since(t_build);
#endif

  if (parthenon::Globals::my_rank == 0) {
    const auto &rep = solid->report();
    std::ostringstream os;
    os << block << ": " << file << (part.empty() ? "" : " [" + part + "]");
    if (!load_note.empty()) os << " " << load_note;
    os << "\n  " << rep.num_tris << " triangles, " << rep.num_verts << " vertices";
    if (solid->culled()) {
      int nfixed = 0;
      for (int d = 0; d < 3; d++)
        nfixed += sampling.fixed[d];
      os << " (" << solid->num_triangles() << " kept: those crossing the sampled "
         << (nfixed == 1 ? "plane" : "line") << ")";
    } else if (restriction.any()) {
      os << " (all kept: a surface with holes needs all of them)";
    }
    os << "; " << rep.summary_closure() << " (rule " << to_string(solid->rule())
       << "), volume " << rep.signed_volume << "\n  "
       << format_bytes(static_cast<double>(solid->image_bytes())) << " per copy x "
       << copies << (copies == 1 ? " copy" : " copies") << " (one per " << ranks_per_copy
       << (ranks_per_copy == 1 ? " rank" : " ranks") << "); read " << std::fixed
       << std::setprecision(2) << load_seconds << " s, built " << build_seconds << " s";
    std::cout << os.str() << std::endl;
    if (rep.closure == Closure::open) {
      PARTHENON_WARN(block + ": CAD surface is not closed; inside/outside near the "
                             "holes is approximate. Consider repairing it or raising "
                             "weld_tolerance.");
    }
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
