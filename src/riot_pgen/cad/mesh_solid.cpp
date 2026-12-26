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

#include "mesh_solid.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace riot_cad {

Rule rule_from_string(const std::string &s) {
  if (s == "auto" || s == "automatic") return Rule::automatic;
  if (s == "nonzero") return Rule::nonzero;
  if (s == "parity") return Rule::parity;
  if (s == "vote") return Rule::vote;
  if (s == "winding") return Rule::winding;
  throw std::runtime_error("Unknown CAD inside/outside rule \"" + s +
                           "\"; expected auto, nonzero, parity, vote, or winding");
}

const char *to_string(Rule r) {
  switch (r) {
  case Rule::automatic:
    return "auto";
  case Rule::nonzero:
    return "nonzero";
  case Rule::parity:
    return "parity";
  case Rule::vote:
    return "vote";
  case Rule::winding:
    return "winding";
  }
  return "?";
}

namespace {
constexpr int kLeafSize = 8;
constexpr double kFarFieldBeta = 3.0; // far-field winding approximation beyond beta*r

inline Vec3 sub(const Vec3 &a, const Vec3 &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
inline double dot(const Vec3 &a, const Vec3 &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline double norm(const Vec3 &a) { return std::sqrt(dot(a, a)); }

// Signed edge function of the directed edge a->b at point p in the (u,v) plane, with
// the line perturbed to p + (eps, eps^2) so that it is never exactly zero unless the
// edge is degenerate in projection. Computed with the vertices in index order so the
// two triangles sharing an edge get exactly opposite values. Returns the raw value in
// `raw` and the perturbed sign (+1, -1, or 0 for a degenerate edge).
inline int edge_sign(const Vec3 &A, int32_t ia, const Vec3 &B, int32_t ib, int u, int v,
                     double pu, double pv, double &raw) {
  const bool swap = ib < ia;
  const Vec3 &P = swap ? B : A;
  const Vec3 &Q = swap ? A : B;
  const double du = Q[u] - P[u], dv = Q[v] - P[v];
  double e = du * (pv - P[v]) - dv * (pu - P[u]);
  int s;
  if (e > 0.0) {
    s = 1;
  } else if (e < 0.0) {
    s = -1;
  } else {
    // d e / d pu = -dv (first order in eps), d e / d pv = du (second order)
    s = (dv < 0.0) ? 1 : (dv > 0.0 ? -1 : (du > 0.0 ? 1 : (du < 0.0 ? -1 : 0)));
  }
  if (swap) {
    e = -e;
    s = -s;
  }
  raw = e;
  return s;
}

struct RowKey {
  uint64_t a, b;
  bool operator==(const RowKey &o) const { return a == o.a && b == o.b; }
};
struct RowKeyHash {
  size_t operator()(const RowKey &k) const {
    return static_cast<size_t>(k.a * 0x9e3779b97f4a7c15ull ^
                               (k.b + (k.a << 6) + (k.a >> 2)));
  }
};
inline uint64_t bits(double x) {
  if (x == 0.0) x = 0.0; // fold -0
  uint64_t b;
  std::memcpy(&b, &x, sizeof(double));
  return b;
}
} // namespace

// =================== construction ===================
MeshSolid::MeshSolid(TriMesh mesh, Rule rule) : mesh_(std::move(mesh)) {
  if (mesh_.tris.empty()) throw std::runtime_error("CAD surface has no triangles");
  report_ = analyze(mesh_);
  // make outward normals outward so the winding number is +1 inside
  if (report_.signed_volume < 0.0 && report_.closure != Closure::even) {
    flip(mesh_);
    report_.signed_volume = -report_.signed_volume;
  }
  if (rule == Rule::automatic) {
    switch (report_.closure) {
    case Closure::balanced:
      rule_ = Rule::nonzero;
      break;
    case Closure::even:
      rule_ = Rule::parity;
      break;
    case Closure::open:
      rule_ = Rule::vote;
      break;
    }
  } else {
    rule_ = rule;
  }
  bounds_ = mesh_.bounds();

  const auto ntri = static_cast<int32_t>(mesh_.tris.size());
  tri_order_.resize(ntri);
  std::vector<Vec3> centroids(ntri);
  for (int32_t t = 0; t < ntri; t++) {
    tri_order_[t] = t;
    const auto &tr = mesh_.tris[t];
    for (int d = 0; d < 3; d++)
      centroids[t][d] =
          (mesh_.verts[tr[0]][d] + mesh_.verts[tr[1]][d] + mesh_.verts[tr[2]][d]) / 3.0;
  }
  nodes_.reserve(2 * (ntri / kLeafSize + 1));
  build(0, ntri, centroids, 0);
}

int32_t MeshSolid::build(int32_t first, int32_t count, std::vector<Vec3> &centroids,
                         int depth) {
  const auto id = static_cast<int32_t>(nodes_.size());
  nodes_.emplace_back();
  {
    Node &nd = nodes_[id];
    for (int d = 0; d < 3; d++) {
      nd.lo[d] = std::numeric_limits<double>::max();
      nd.hi[d] = -std::numeric_limits<double>::max();
    }
    nd.area_normal = {0, 0, 0};
    Vec3 c{0, 0, 0};
    double area_sum = 0.0;
    for (int32_t n = first; n < first + count; n++) {
      const auto &tr = mesh_.tris[tri_order_[n]];
      for (int k = 0; k < 3; k++) {
        const auto &p = mesh_.verts[tr[k]];
        for (int d = 0; d < 3; d++) {
          nd.lo[d] = std::min(nd.lo[d], p[d]);
          nd.hi[d] = std::max(nd.hi[d], p[d]);
        }
      }
      const auto an = cross(sub(mesh_.verts[tr[1]], mesh_.verts[tr[0]]),
                            sub(mesh_.verts[tr[2]], mesh_.verts[tr[0]]));
      const double area = 0.5 * norm(an);
      for (int d = 0; d < 3; d++) {
        nd.area_normal[d] += 0.5 * an[d];
        c[d] += area * centroids[tri_order_[n]][d];
      }
      area_sum += area;
    }
    if (area_sum > 0.0) {
      for (int d = 0; d < 3; d++)
        c[d] /= area_sum;
    } else {
      for (int d = 0; d < 3; d++)
        c[d] = 0.5 * (nd.lo[d] + nd.hi[d]);
    }
    nd.centroid = c;
    double r = 0.0;
    for (int32_t n = first; n < first + count; n++) {
      const auto &tr = mesh_.tris[tri_order_[n]];
      for (int k = 0; k < 3; k++)
        r = std::max(r, norm(sub(mesh_.verts[tr[k]], c)));
    }
    nd.radius = r;
  }

  if (count <= kLeafSize || depth > 60) {
    nodes_[id].leaf = true;
    nodes_[id].left_or_first = first;
    nodes_[id].right_or_count = count;
    return id;
  }
  // median split along the longest axis of the centroid bounds
  Vec3 clo{std::numeric_limits<double>::max(), std::numeric_limits<double>::max(),
           std::numeric_limits<double>::max()};
  Vec3 chi{-clo[0], -clo[1], -clo[2]};
  for (int32_t n = first; n < first + count; n++) {
    for (int d = 0; d < 3; d++) {
      clo[d] = std::min(clo[d], centroids[tri_order_[n]][d]);
      chi[d] = std::max(chi[d], centroids[tri_order_[n]][d]);
    }
  }
  int axis = 0;
  for (int d = 1; d < 3; d++)
    if (chi[d] - clo[d] > chi[axis] - clo[axis]) axis = d;
  const int32_t half = count / 2;
  std::nth_element(tri_order_.begin() + first, tri_order_.begin() + first + half,
                   tri_order_.begin() + first + count, [&](int32_t a, int32_t b) {
                     return centroids[a][axis] < centroids[b][axis];
                   });
  const int32_t left = build(first, half, centroids, depth + 1);
  const int32_t right = build(first + half, count - half, centroids, depth + 1);
  nodes_[id].leaf = false;
  nodes_[id].left_or_first = left;
  nodes_[id].right_or_count = right;
  return id;
}

// =================== line queries ===================
void MeshSolid::line_crossings(int axis, double pu, double pv,
                               std::vector<Crossing> &out) const {
  out.clear();
  const int u = (axis + 1) % 3, v = (axis + 2) % 3;
  int32_t stack[128];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const Node &nd = nodes_[stack[--sp]];
    if (pu < nd.lo[u] || pu > nd.hi[u] || pv < nd.lo[v] || pv > nd.hi[v]) continue;
    if (!nd.leaf) {
      stack[sp++] = nd.left_or_first;
      stack[sp++] = nd.right_or_count;
      continue;
    }
    for (int32_t n = nd.left_or_first; n < nd.left_or_first + nd.right_or_count; n++) {
      const auto &tr = mesh_.tris[tri_order_[n]];
      const Vec3 &A = mesh_.verts[tr[0]], &B = mesh_.verts[tr[1]],
                 &C = mesh_.verts[tr[2]];
      // e_k is the edge function of the edge opposite vertex k (its barycentric weight)
      double e0, e1, e2;
      const int s0 = edge_sign(B, tr[1], C, tr[2], u, v, pu, pv, e0);
      if (s0 == 0) continue;
      const int s1 = edge_sign(C, tr[2], A, tr[0], u, v, pu, pv, e1);
      if (s1 != s0) continue;
      const int s2 = edge_sign(A, tr[0], B, tr[1], u, v, pu, pv, e2);
      if (s2 != s0) continue;
      const double esum = e0 + e1 + e2;
      double t;
      if (esum != 0.0) {
        t = (e0 * A[axis] + e1 * B[axis] + e2 * C[axis]) / esum;
      } else {
        t = (A[axis] + B[axis] + C[axis]) / 3.0; // only reachable through roundoff
      }
      // s0 > 0: the triangle's normal points along +axis, so the line leaves the solid
      out.push_back({t, static_cast<int8_t>(-s0)});
    }
  }
}

int MeshSolid::choose_axis(const double *xyz, const std::vector<std::size_t> &idx) const {
  // pick the axis whose lines are shared by the most points
  if (idx.size() < 4) return 0;
  std::size_t best_rows = std::numeric_limits<std::size_t>::max();
  int best = 0;
  std::unordered_map<RowKey, int, RowKeyHash> rows;
  for (int axis = 0; axis < 3; axis++) {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    rows.clear();
    rows.reserve(idx.size());
    for (auto i : idx) {
      rows.emplace(RowKey{bits(xyz[3 * i + u]), bits(xyz[3 * i + v])}, 0);
      if (rows.size() >= best_rows) break;
    }
    if (rows.size() < best_rows) {
      best_rows = rows.size();
      best = axis;
    }
  }
  return best;
}

void MeshSolid::ray_counts(int axis, const double *xyz,
                           const std::vector<std::size_t> &idx,
                           std::vector<RayCounts> &counts) const {
  const int u = (axis + 1) % 3, v = (axis + 2) % 3;
  counts.assign(idx.size(), RayCounts{0, 0, 0});
  // group the points into rows sharing (u, v)
  std::unordered_map<RowKey, int, RowKeyHash> row_of;
  row_of.reserve(idx.size());
  std::vector<int> row(idx.size());
  int nrows = 0;
  for (std::size_t n = 0; n < idx.size(); n++) {
    const auto i = idx[n];
    auto it = row_of.emplace(RowKey{bits(xyz[3 * i + u]), bits(xyz[3 * i + v])}, nrows);
    if (it.second) nrows++;
    row[n] = it.first->second;
  }
  // CSR list of the members of each row
  std::vector<int> start(nrows + 1, 0), member(idx.size());
  for (std::size_t n = 0; n < idx.size(); n++)
    start[row[n] + 1]++;
  for (int r = 0; r < nrows; r++)
    start[r + 1] += start[r];
  {
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (std::size_t n = 0; n < idx.size(); n++)
      member[fill[row[n]]++] = static_cast<int>(n);
  }

#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<Crossing> cr;
    std::vector<int> prefix;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
    for (int r = 0; r < nrows; r++) {
      const auto i0 = idx[member[start[r]]];
      line_crossings(axis, xyz[3 * i0 + u], xyz[3 * i0 + v], cr);
      std::sort(cr.begin(), cr.end(),
                [](const Crossing &a, const Crossing &b) { return a.t < b.t; });
      prefix.resize(cr.size() + 1);
      prefix[0] = 0;
      for (std::size_t c = 0; c < cr.size(); c++)
        prefix[c + 1] = prefix[c] + cr[c].sign;
      for (int m = start[r]; m < start[r + 1]; m++) {
        const int n = member[m];
        const double x = xyz[3 * idx[n] + axis];
        // crossings at or below x; a point exactly on the surface counts as past it
        const auto below = static_cast<int>(
            std::upper_bound(cr.begin(), cr.end(), x,
                             [](double val, const Crossing &c) { return val < c.t; }) -
            cr.begin());
        counts[n] = RayCounts{prefix[below], below, static_cast<int>(cr.size())};
      }
    }
  }
}

void MeshSolid::classify(const double *xyz, std::size_t n, char *inside) const {
  // anything outside the surface's bounding box is outside
  std::vector<std::size_t> idx;
  idx.reserve(n);
  for (std::size_t i = 0; i < n; i++) {
    inside[i] = 0;
    const double *p = xyz + 3 * i;
    if (p[0] < bounds_[0][0] || p[0] > bounds_[1][0] || p[1] < bounds_[0][1] ||
        p[1] > bounds_[1][1] || p[2] < bounds_[0][2] || p[2] > bounds_[1][2])
      continue;
    idx.push_back(i);
  }
  if (idx.empty()) return;

  std::vector<RayCounts> counts;
  switch (rule_) {
  case Rule::nonzero:
  case Rule::parity: {
    ray_counts(choose_axis(xyz, idx), xyz, idx, counts);
    for (std::size_t m = 0; m < idx.size(); m++) {
      inside[idx[m]] =
          (rule_ == Rule::nonzero) ? (counts[m].winding != 0) : (counts[m].below & 1);
    }
    break;
  }
  case Rule::vote: {
    // a hole spoils some rays but rarely most of them: rays along +/- each axis
    std::vector<int> votes(idx.size(), 0);
    for (int axis = 0; axis < 3; axis++) {
      ray_counts(axis, xyz, idx, counts);
      for (std::size_t m = 0; m < idx.size(); m++) {
        votes[m] += (counts[m].below & 1) + ((counts[m].total - counts[m].below) & 1);
      }
    }
    for (std::size_t m = 0; m < idx.size(); m++) {
      if (votes[m] != 3) {
        inside[idx[m]] = votes[m] > 3;
      } else {
        const double *p = xyz + 3 * idx[m];
        inside[idx[m]] = winding_number({p[0], p[1], p[2]}) >= 0.5;
      }
    }
    break;
  }
  case Rule::winding: {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (std::size_t m = 0; m < idx.size(); m++) {
      const double *p = xyz + 3 * idx[m];
      inside[idx[m]] = winding_number({p[0], p[1], p[2]}) >= 0.5;
    }
    break;
  }
  case Rule::automatic:
    break; // resolved in the constructor
  }
}

bool MeshSolid::contains(const Vec3 &p) const {
  char in;
  classify(p.data(), 1, &in);
  return in;
}

// =================== winding number ===================
double MeshSolid::solid_angle_sum(const Vec3 &p, int32_t id) const {
  const Node &nd = nodes_[id];
  const Vec3 d = sub(nd.centroid, p);
  const double dist = norm(d);
  if (dist > kFarFieldBeta * nd.radius) {
    // dipole expansion of the cluster's solid angle about its centroid; relative error
    // ~1% at beta = 3, ample for classification at w = 1/2
    return dot(nd.area_normal, d) / (dist * dist * dist);
  }
  if (!nd.leaf) {
    return solid_angle_sum(p, nd.left_or_first) + solid_angle_sum(p, nd.right_or_count);
  }
  double sum = 0.0;
  for (int32_t n = nd.left_or_first; n < nd.left_or_first + nd.right_or_count; n++) {
    const auto &tr = mesh_.tris[tri_order_[n]];
    const Vec3 a = sub(mesh_.verts[tr[0]], p), b = sub(mesh_.verts[tr[1]], p),
               c = sub(mesh_.verts[tr[2]], p);
    const double la = norm(a), lb = norm(b), lc = norm(c);
    const double num = dot(a, cross(b, c));
    const double den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
    // Van Oosterom & Strackee
    sum += 2.0 * std::atan2(num, den);
  }
  return sum;
}

double MeshSolid::winding_number(const Vec3 &p) const {
  return solid_angle_sum(p, 0) / (4.0 * M_PI);
}

} // namespace riot_cad
