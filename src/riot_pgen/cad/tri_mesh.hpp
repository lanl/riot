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
#ifndef RIOT_PGEN_CAD_TRI_MESH_HPP_
#define RIOT_PGEN_CAD_TRI_MESH_HPP_
// This file was made in part with generative AI.

// A triangulated surface, the common representation of every CAD region. STL files are
// read directly; STEP files are tessellated into one of these by step_reader.cpp. This
// file has no dependence on Parthenon or OCCT so it can be unit tested in isolation.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace riot_cad {

using Vec3 = std::array<double, 3>;
using Tri = std::array<int32_t, 3>;

struct TriMesh {
  std::vector<Vec3> verts;
  std::vector<Tri> tris;

  void append(const TriMesh &other);
  std::array<Vec3, 2> bounds() const;
  double bbox_diagonal() const;
};

// How the surface closes up, which decides which inside/outside test is exact for it.
enum class Closure {
  // every undirected edge is traversed equally often in each direction. The winding
  // number is then the same along every ray, so a single signed ray count is exact.
  // Overlapping or touching closed solids (e.g. a multi-body STEP part) are handled
  // correctly, as a union.
  balanced,
  // every undirected edge is used an even number of times but orientation is not
  // consistent. Parity of crossings along any ray is exact.
  even,
  // the surface has holes (edges used an odd number of times). No ray test is exact;
  // classification falls back to a vote of several rays and the winding number.
  open
};

struct MeshReport {
  Closure closure = Closure::open;
  int64_t num_tris = 0, num_verts = 0;
  int64_t num_degenerate_removed = 0;
  int64_t num_odd_edges = 0;        // boundary (hole) or odd non-manifold edges
  int64_t num_unbalanced_edges = 0; // edges whose two directions are used unequally
  int64_t num_nonmanifold_edges = 0;
  double signed_volume = 0.0;
  std::string summary() const;
  // just how the surface closes up, e.g. "closed and consistently oriented"
  std::string summary_closure() const;
};

// ---- STL ----
// Reads binary or ASCII STL. ASCII files may contain several "solid <name>" sections;
// if `solid_name` matches one or more of them only those are returned, otherwise the
// whole file is. Vertices are not welded; call weld().
// `matched` (optional) reports whether solid_name matched a section.
TriMesh read_stl(const std::string &filename, const std::string &solid_name = "",
                 bool *matched = nullptr);
// writes a binary STL (single precision), e.g. to inspect a tessellated STEP part
void write_stl(const std::string &filename, const TriMesh &mesh,
               const std::string &header = "riot");

// ---- processing ----
// merge vertices closer than tol (absolute; tol <= 0 merges bitwise-identical only) and
// drop triangles that become degenerate. Returns the number of triangles dropped.
int64_t weld(TriMesh &mesh, double tol);
// classify the closure of the (welded) surface and compute its signed volume
MeshReport analyze(const TriMesh &mesh);
// flip the orientation of every triangle
void flip(TriMesh &mesh);

// x' = scale * R x + translate, where R rotates by angle_deg about axis
struct Transform {
  double scale = 1.0;
  Vec3 translate{0.0, 0.0, 0.0};
  Vec3 rotate_axis{0.0, 0.0, 1.0};
  double rotate_angle_deg = 0.0;
  bool is_identity() const;
};
void apply(TriMesh &mesh, const Transform &t);
// x'_i = rows[i] . (x - origin); rows must be orthonormal and right handed
void apply_frame(TriMesh &mesh, const std::array<Vec3, 3> &rows, const Vec3 &origin);

} // namespace riot_cad

#endif // RIOT_PGEN_CAD_TRI_MESH_HPP_
