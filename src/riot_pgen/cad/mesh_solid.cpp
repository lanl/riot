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
namespace {
constexpr uint64_t kImageMagic = 0x726f6974636164ull; // "riotcad"
constexpr int64_t kAlign = 64;
inline int64_t align_up(int64_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

// topology of the hierarchy while it is built; preorder, so a node's triangles are the
// contiguous range [first, first + count) of the build order
struct BuildNode {
  int32_t a, b; // children, or b < 0 for a leaf
  int32_t first, count;
};

int32_t build_topology(int32_t first, int32_t count, const std::vector<Vec3> &centroids,
                       std::vector<int32_t> &order, std::vector<BuildNode> &nodes,
                       int depth) {
  const auto id = static_cast<int32_t>(nodes.size());
  nodes.push_back({0, 0, first, count});
  if (count <= kLeafSize || depth > 60) {
    nodes[id].a = first;
    nodes[id].b = -count;
    return id;
  }
  // median split along the longest axis of the centroid bounds
  Vec3 clo{std::numeric_limits<double>::max(), std::numeric_limits<double>::max(),
           std::numeric_limits<double>::max()};
  Vec3 chi{-clo[0], -clo[1], -clo[2]};
  for (int32_t n = first; n < first + count; n++) {
    for (int d = 0; d < 3; d++) {
      clo[d] = std::min(clo[d], centroids[order[n]][d]);
      chi[d] = std::max(chi[d], centroids[order[n]][d]);
    }
  }
  int axis = 0;
  for (int d = 1; d < 3; d++)
    if (chi[d] - clo[d] > chi[axis] - clo[axis]) axis = d;
  const int32_t half = count / 2;
  std::nth_element(
      order.begin() + first, order.begin() + first + half, order.begin() + first + count,
      [&](int32_t x, int32_t y) { return centroids[x][axis] < centroids[y][axis]; });
  const int32_t left = build_topology(first, half, centroids, order, nodes, depth + 1);
  const int32_t right =
      build_topology(first + half, count - half, centroids, order, nodes, depth + 1);
  nodes[id].a = left;
  nodes[id].b = right;
  return id;
}
} // namespace

MeshSolid::MeshSolid(TriMesh mesh, Rule rule, const SamplingRestriction &restriction) {
  if (mesh.tris.empty()) throw std::runtime_error("CAD surface has no triangles");
  if (mesh.tris.size() >
      static_cast<std::size_t>(std::numeric_limits<int32_t>::max() / 2))
    throw std::runtime_error("CAD surface has too many triangles");
  MeshReport report = analyze(mesh);
  // make outward normals outward so the winding number is +1 inside
  if (report.signed_volume < 0.0 && report.closure != Closure::even) {
    flip(mesh);
    report.signed_volume = -report.signed_volume;
  }
  if (rule == Rule::automatic) {
    switch (report.closure) {
    case Closure::balanced:
      rule = Rule::nonzero;
      break;
    case Closure::even:
      rule = Rule::parity;
      break;
    case Closure::open:
      rule = Rule::vote;
      break;
    }
  }
  const bool need_far = (rule == Rule::vote || rule == Rule::winding);

  // vertices in single precision about the center of the surface. The line test only
  // needs the two triangles sharing an edge to see the same vertex values, which they
  // still do, so it stays exact for the stored surface.
  const auto mb = mesh.bounds();
  Vec3 origin;
  for (int d = 0; d < 3; d++)
    origin[d] = 0.5 * (mb[0][d] + mb[1][d]);
  std::vector<Vec3f> vf(mesh.verts.size());
  for (std::size_t i = 0; i < mesh.verts.size(); i++)
    for (int d = 0; d < 3; d++)
      vf[i][d] = static_cast<float>(mesh.verts[i][d] - origin[d]);
  mesh.verts = std::vector<Vec3>(); // free the double copy
  auto v = [&](int32_t i) { return Vec3{vf[i][0], vf[i][1], vf[i][2]}; };

  // Keep only triangles that can be crossed by a line lying in the restriction: those
  // whose extent, in the stored vertices, spans the fixed value in every fixed direction.
  // Rays stay within the restriction, and each crossing they find is with such a
  // triangle, so the counts are unchanged. This needs a rule that only counts crossings.
  const bool cull = restriction.any() && (rule == Rule::nonzero || rule == Rule::parity);
  if (cull) {
    Vec3 local;
    for (int d = 0; d < 3; d++)
      local[d] = restriction.value[d] - origin[d];
    std::vector<Tri> kept;
    for (const auto &tr : mesh.tris) {
      bool spans = true;
      for (int d = 0; d < 3 && spans; d++) {
        if (!restriction.fixed[d]) continue;
        const double a = vf[tr[0]][d], b = vf[tr[1]][d], c = vf[tr[2]][d];
        spans = std::min({a, b, c}) <= local[d] && local[d] <= std::max({a, b, c});
      }
      if (spans) kept.push_back(tr);
    }
    // the solid misses the restriction entirely: keep a stand-in so the image is valid
    if (kept.empty()) kept.push_back({0, 0, 0});
    // and only the vertices the kept triangles use
    std::vector<int32_t> remap(vf.size(), -1);
    std::vector<Vec3f> vkept;
    for (auto &tr : kept) {
      for (int k = 0; k < 3; k++) {
        if (remap[tr[k]] < 0) {
          remap[tr[k]] = static_cast<int32_t>(vkept.size());
          vkept.push_back(vf[tr[k]]);
        }
        tr[k] = remap[tr[k]];
      }
    }
    mesh.tris.swap(kept);
    vf.swap(vkept);
  }

  const auto ntri = static_cast<int32_t>(mesh.tris.size());
  std::vector<int32_t> order(ntri);
  std::vector<Vec3> centroids(ntri);
  for (int32_t t = 0; t < ntri; t++) {
    order[t] = t;
    const auto &tr = mesh.tris[t];
    const Vec3 p = v(tr[0]), q = v(tr[1]), r = v(tr[2]);
    for (int d = 0; d < 3; d++)
      centroids[t][d] = (p[d] + q[d] + r[d]) / 3.0;
  }
  std::vector<BuildNode> topo;
  topo.reserve(2 * (ntri / kLeafSize + 1));
  build_topology(0, ntri, centroids, order, topo, 0);

  // lay out the image
  const auto nverts = static_cast<int64_t>(vf.size());
  const auto nnodes = static_cast<int64_t>(topo.size());
  const int64_t nfar = need_far ? nnodes : 0;
  Header h{};
  h.magic = kImageMagic;
  h.n_verts = nverts;
  h.n_tris = ntri;
  h.n_nodes = nnodes;
  h.n_far = nfar;
  h.off_verts = align_up(sizeof(Header));
  h.off_tris = align_up(h.off_verts + nverts * static_cast<int64_t>(sizeof(Vec3f)));
  h.off_nodes = align_up(h.off_tris + ntri * static_cast<int64_t>(sizeof(Tri)));
  h.off_far = align_up(h.off_nodes + nnodes * static_cast<int64_t>(sizeof(Node)));
  h.bytes =
      static_cast<uint64_t>(h.off_far + nfar * static_cast<int64_t>(sizeof(FarField)));
  h.rule = static_cast<int32_t>(rule);
  h.culled = cull ? 1 : 0;
  for (int d = 0; d < 3; d++) {
    h.fixed[d] = (cull && restriction.fixed[d]) ? 1 : 0;
    h.fixed_value[d] = restriction.value[d];
  }
  h.report = report;
  h.origin = origin;

  auto storage = std::make_shared<std::vector<std::max_align_t>>(
      h.bytes / sizeof(std::max_align_t) + 1);
  auto *base = reinterpret_cast<unsigned char *>(storage->data());
  auto *verts = reinterpret_cast<Vec3f *>(base + h.off_verts);
  auto *tris = reinterpret_cast<Tri *>(base + h.off_tris);
  auto *nodes = reinterpret_cast<Node *>(base + h.off_nodes);
  auto *far = reinterpret_cast<FarField *>(base + h.off_far);
  std::copy(vf.begin(), vf.end(), verts);
  for (int32_t n = 0; n < ntri; n++)
    tris[n] = mesh.tris[order[n]];

  // node bounds from the stored vertices, bottom up (children follow their parent)
  for (int64_t id = nnodes - 1; id >= 0; id--) {
    const BuildNode &bn = topo[id];
    Node &nd = nodes[id];
    nd.a = bn.a;
    nd.b = bn.b;
    for (int d = 0; d < 3; d++) {
      nd.lo[d] = std::numeric_limits<float>::max();
      nd.hi[d] = -std::numeric_limits<float>::max();
    }
    if (bn.b < 0) {
      for (int32_t n = bn.first; n < bn.first + bn.count; n++)
        for (int k = 0; k < 3; k++)
          for (int d = 0; d < 3; d++) {
            nd.lo[d] = std::min(nd.lo[d], verts[tris[n][k]][d]);
            nd.hi[d] = std::max(nd.hi[d], verts[tris[n][k]][d]);
          }
    } else {
      for (const int32_t c : {bn.a, bn.b})
        for (int d = 0; d < 3; d++) {
          nd.lo[d] = std::min(nd.lo[d], nodes[c].lo[d]);
          nd.hi[d] = std::max(nd.hi[d], nodes[c].hi[d]);
        }
    }
  }
  for (int d = 0; d < 3; d++) {
    h.bounds[0][d] = origin[d] + nodes[0].lo[d];
    h.bounds[1][d] = origin[d] + nodes[0].hi[d];
  }

  // far-field data, per node over its contiguous range of triangles
  for (int64_t id = 0; id < nfar; id++) {
    const BuildNode &bn = topo[id];
    FarField &ff = far[id];
    Vec3 an_sum{0, 0, 0}, c{0, 0, 0};
    double area_sum = 0.0;
    for (int32_t n = bn.first; n < bn.first + bn.count; n++) {
      const Vec3 p = v(tris[n][0]), q = v(tris[n][1]), r = v(tris[n][2]);
      const auto an = cross(sub(q, p), sub(r, p));
      const double area = 0.5 * norm(an);
      for (int d = 0; d < 3; d++) {
        an_sum[d] += 0.5 * an[d];
        c[d] += area * (p[d] + q[d] + r[d]) / 3.0;
      }
      area_sum += area;
    }
    for (int d = 0; d < 3; d++)
      c[d] = area_sum > 0.0 ? c[d] / area_sum : 0.5 * (nodes[id].lo[d] + nodes[id].hi[d]);
    double rad = 0.0;
    for (int32_t n = bn.first; n < bn.first + bn.count; n++)
      for (int k = 0; k < 3; k++)
        rad = std::max(rad, norm(sub(v(tris[n][k]), c)));
    for (int d = 0; d < 3; d++) {
      ff.area_normal[d] = an_sum[d];
      ff.centroid[d] = c[d];
    }
    ff.radius = rad;
  }

  std::memcpy(base, &h, sizeof(Header));
  owner_ = storage;
  attach(base);
}

MeshSolid::MeshSolid(const void *image, std::shared_ptr<const void> owner)
    : owner_(std::move(owner)) {
  attach(image);
}

void MeshSolid::attach(const void *image) {
  image_ = image;
  header_ = static_cast<const Header *>(image);
  if (header_->magic != kImageMagic)
    throw std::runtime_error("not an image of a CAD surface");
  auto *base = static_cast<const unsigned char *>(image);
  verts_ = reinterpret_cast<const Vec3f *>(base + header_->off_verts);
  tris_ = reinterpret_cast<const Tri *>(base + header_->off_tris);
  nodes_ = reinterpret_cast<const Node *>(base + header_->off_nodes);
  far_ = header_->n_far > 0 ? reinterpret_cast<const FarField *>(base + header_->off_far)
                            : nullptr;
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
    if (nd.b >= 0) {
      stack[sp++] = nd.a;
      stack[sp++] = nd.b;
      continue;
    }
    for (int32_t n = nd.a; n < nd.a - nd.b; n++) {
      const Tri &tr = tris_[n];
      const Vec3 A = vert(tr[0]), B = vert(tr[1]), C = vert(tr[2]);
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
  // pick the axis whose lines are shared by the most points; a culled solid only has the
  // triangles crossed by lines lying in its sampling restriction
  int first_allowed = 0;
  while (header_->fixed[first_allowed])
    first_allowed++;
  if (idx.size() < 4) return first_allowed;
  std::size_t best_rows = std::numeric_limits<std::size_t>::max();
  int best = first_allowed;
  std::unordered_map<RowKey, int, RowKeyHash> rows;
  for (int axis = 0; axis < 3; axis++) {
    if (header_->fixed[axis]) continue;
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
  const Vec3 &origin = header_->origin;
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
      // in the frame the vertices are stored in
      line_crossings(axis, xyz[3 * i0 + u] - origin[u], xyz[3 * i0 + v] - origin[v], cr);
      std::sort(cr.begin(), cr.end(),
                [](const Crossing &a, const Crossing &b) { return a.t < b.t; });
      prefix.resize(cr.size() + 1);
      prefix[0] = 0;
      for (std::size_t c = 0; c < cr.size(); c++)
        prefix[c + 1] = prefix[c] + cr[c].sign;
      for (int m = start[r]; m < start[r + 1]; m++) {
        const int n = member[m];
        const double x = xyz[3 * idx[n] + axis] - origin[axis];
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
    for (int d = 0; d < 3; d++) {
      if (header_->fixed[d] && p[d] != header_->fixed_value[d])
        throw std::invalid_argument(
            "CAD solid queried off the plane or line it was culled to (coordinate " +
            std::to_string(d) + " is " + std::to_string(p[d]) + ", not " +
            std::to_string(header_->fixed_value[d]) + ")");
    }
    const auto &bb = header_->bounds;
    if (p[0] < bb[0][0] || p[0] > bb[1][0] || p[1] < bb[0][1] || p[1] > bb[1][1] ||
        p[2] < bb[0][2] || p[2] > bb[1][2])
      continue;
    idx.push_back(i);
  }
  if (idx.empty()) return;

  std::vector<RayCounts> counts;
  const Rule rule_ = rule();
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
  // p is relative to the origin, like the vertices
  const Node &nd = nodes_[id];
  const FarField &ff = far_[id];
  const Vec3 d{ff.centroid[0] - p[0], ff.centroid[1] - p[1], ff.centroid[2] - p[2]};
  const double dist = norm(d);
  if (dist > kFarFieldBeta * ff.radius) {
    // dipole expansion of the cluster's solid angle about its centroid; relative error
    // ~1% at beta = 3, ample for classification at w = 1/2
    const Vec3 an{ff.area_normal[0], ff.area_normal[1], ff.area_normal[2]};
    return dot(an, d) / (dist * dist * dist);
  }
  if (nd.b >= 0) return solid_angle_sum(p, nd.a) + solid_angle_sum(p, nd.b);
  double sum = 0.0;
  for (int32_t n = nd.a; n < nd.a - nd.b; n++) {
    const Tri &tr = tris_[n];
    const Vec3 a = sub(vert(tr[0]), p), b = sub(vert(tr[1]), p), c = sub(vert(tr[2]), p);
    const double la = norm(a), lb = norm(b), lc = norm(c);
    const double num = dot(a, cross(b, c));
    const double den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
    // Van Oosterom & Strackee
    sum += 2.0 * std::atan2(num, den);
  }
  return sum;
}

double MeshSolid::winding_number(const Vec3 &p) const {
  if (!far_)
    throw std::runtime_error(
        "winding number requested from a CAD solid built without it");
  const Vec3 &o = header_->origin;
  return solid_angle_sum({p[0] - o[0], p[1] - o[1], p[2] - o[2]}, 0) / (4.0 * M_PI);
}

} // namespace riot_cad
