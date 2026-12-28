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
#ifndef RIOT_PGEN_CAD_MESH_SOLID_HPP_
#define RIOT_PGEN_CAD_MESH_SOLID_HPP_
// This file was made in part with generative AI.

// Inside/outside classification of points against a triangulated surface.
//
// Points are classified in batches. A batch is split into rows of points that share two
// coordinates, and one axis-aligned line is intersected with the surface per row (through
// a bounding volume hierarchy); every point on the row is then classified by counting the
// crossings on one side of it. Region initialization samples regular lattices, so a row
// typically holds many points and the cost per point is tiny.
//
// The line/triangle test evaluates each edge function with the edge's vertices in a
// canonical (index) order, so the two triangles sharing an edge see exactly opposite
// values, and breaks exact ties with a consistent symbolic perturbation of the line. A
// line that passes exactly through an edge or vertex is therefore counted once, never
// zero or two times: for a closed surface the crossing count is exact, with no
// tolerances.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tri_mesh.hpp"

namespace riot_cad {

enum class Rule {
  automatic, // nonzero, parity, or vote according to the surface's closure
  nonzero,   // inside if the winding number along a ray is nonzero (union semantics)
  parity,    // inside if a ray crosses the surface an odd number of times
  vote,      // majority of 6 axis-aligned rays, winding number to break ties
  winding    // generalized winding number >= 1/2 (slowest; robust to holes)
};
Rule rule_from_string(const std::string &s);
const char *to_string(Rule r);

// The points a solid will be asked about, when they all lie on a plane or a line: every
// queried point has coordinate value[d] in each fixed direction d. That lets the solid
// keep only the triangles that cross that plane or line, and cast rays only within it.
struct SamplingRestriction {
  std::array<bool, 3> fixed{false, false, false};
  Vec3 value{0.0, 0.0, 0.0};
  bool any() const { return fixed[0] || fixed[1] || fixed[2]; }
};

class MeshSolid {
 public:
  // Build from a (welded) surface. With a restriction, triangles that cannot affect the
  // restricted points are dropped when the rule allows it (nonzero and parity, i.e.
  // closed surfaces); classify() then only accepts points satisfying the restriction.
  explicit MeshSolid(TriMesh mesh, Rule rule = Rule::automatic,
                     const SamplingRestriction &restriction = {});
  // a solid over an image made by another MeshSolid (see image()), e.g. one placed in
  // shared memory; `owner` keeps the image's bytes alive for as long as this solid
  MeshSolid(const void *image, std::shared_ptr<const void> owner);

  // classify n points, packed as x0,y0,z0,x1,y1,z1,...; inside[i] = 1 if point i is in
  void classify(const double *xyz, std::size_t n, char *inside) const;
  bool contains(const Vec3 &p) const;

  // generalized winding number: 1 inside a closed outward-oriented surface, 0 outside,
  // and a smooth "inside-ness" in between for surfaces with holes
  double winding_number(const Vec3 &p) const;

  const MeshReport &report() const { return header_->report; }
  Rule rule() const { return static_cast<Rule>(header_->rule); }
  const std::array<Vec3, 2> &bounds() const { return header_->bounds; }
  // triangles kept, and whether the surface was culled to a sampling restriction
  std::size_t num_triangles() const { return static_cast<std::size_t>(header_->n_tris); }
  bool culled() const { return header_->culled != 0; }

  // All of the solid's data, as one block of bytes that holds no pointers, so it can be
  // copied anywhere (e.g. into memory shared by the ranks of a node) and used in place
  // through the image constructor. Its size is the solid's memory footprint.
  const void *image() const { return image_; }
  std::size_t image_bytes() const { return static_cast<std::size_t>(header_->bytes); }

 private:
  using Vec3f = std::array<float, 3>;
  // a bounding volume hierarchy node: an interior node's children are a and b; a leaf
  // (b < 0) holds triangles [a, a - b)
  struct Node {
    float lo[3], hi[3];
    int32_t a, b;
  };
  // far-field data for the winding number, only kept for rules that need it
  struct FarField {
    double area_normal[3], centroid[3], radius;
  };
  struct Header {
    uint64_t magic, bytes;
    int64_t n_verts, n_tris, n_nodes, n_far;
    int64_t off_verts, off_tris, off_nodes, off_far;
    int32_t rule;
    int32_t culled;   // triangles were dropped for the restriction below
    int32_t fixed[3]; // the sampling restriction, if culled
    double fixed_value[3];
    MeshReport report;          // of the whole surface, before culling
    std::array<Vec3, 2> bounds; // of the stored surface, in the original frame
    Vec3 origin;                // vertices are stored relative to this point
  };
  struct Crossing {
    double t;    // coordinate along the line, relative to origin
    int8_t sign; // +1 where the line enters the solid, -1 where it leaves
  };
  struct RayCounts {
    int winding; // signed count of crossings below the point
    int below;   // number of crossings below the point
    int total;   // number of crossings on the whole line
  };

  void attach(const void *image);
  Vec3 vert(int32_t i) const {
    return {verts_[i][0], verts_[i][1], verts_[i][2]}; // relative to origin
  }
  void line_crossings(int axis, double pu, double pv, std::vector<Crossing> &out) const;
  // ray counts for points idx[...] along axis; one line per distinct row
  void ray_counts(int axis, const double *xyz, const std::vector<std::size_t> &idx,
                  std::vector<RayCounts> &counts) const;
  int choose_axis(const double *xyz, const std::vector<std::size_t> &idx) const;
  double solid_angle_sum(const Vec3 &p, int32_t node) const;

  std::shared_ptr<const void> owner_;
  const void *image_ = nullptr;
  const Header *header_ = nullptr;
  const Vec3f *verts_ = nullptr;
  const Tri *tris_ = nullptr;
  const Node *nodes_ = nullptr;
  const FarField *far_ = nullptr; // null unless the rule uses the winding number
};

} // namespace riot_cad

#endif // RIOT_PGEN_CAD_MESH_SOLID_HPP_
