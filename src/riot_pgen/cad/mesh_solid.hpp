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

class MeshSolid {
 public:
  explicit MeshSolid(TriMesh mesh, Rule rule = Rule::automatic);

  // classify n points, packed as x0,y0,z0,x1,y1,z1,...; inside[i] = 1 if point i is in
  void classify(const double *xyz, std::size_t n, char *inside) const;
  bool contains(const Vec3 &p) const;

  // generalized winding number: 1 inside a closed outward-oriented surface, 0 outside,
  // and a smooth "inside-ness" in between for surfaces with holes
  double winding_number(const Vec3 &p) const;

  const MeshReport &report() const { return report_; }
  Rule rule() const { return rule_; }
  const std::array<Vec3, 2> &bounds() const { return bounds_; }
  const TriMesh &mesh() const { return mesh_; }

 private:
  struct Node {
    double lo[3], hi[3];
    // children (interior) or [first, first + count) in tri_order_ (leaf, count > 0)
    int32_t left_or_first, right_or_count;
    bool leaf;
    // far-field data for the winding number
    Vec3 area_normal, centroid;
    double radius;
  };
  struct Crossing {
    double t;    // coordinate along the line
    int8_t sign; // +1 where the line enters the solid, -1 where it leaves
  };
  struct RayCounts {
    int winding; // signed count of crossings below the point
    int below;   // number of crossings below the point
    int total;   // number of crossings on the whole line
  };

  int32_t build(int32_t first, int32_t count, std::vector<Vec3> &centroids, int depth);
  void line_crossings(int axis, double pu, double pv, std::vector<Crossing> &out) const;
  // ray counts for points idx[...] along axis; one line per distinct row
  void ray_counts(int axis, const double *xyz, const std::vector<std::size_t> &idx,
                  std::vector<RayCounts> &counts) const;
  int choose_axis(const double *xyz, const std::vector<std::size_t> &idx) const;
  double solid_angle_sum(const Vec3 &p, int32_t node) const;

  TriMesh mesh_;
  MeshReport report_;
  Rule rule_;
  std::array<Vec3, 2> bounds_;
  std::vector<Node> nodes_;
  std::vector<int32_t> tri_order_;
};

} // namespace riot_cad

#endif // RIOT_PGEN_CAD_MESH_SOLID_HPP_
