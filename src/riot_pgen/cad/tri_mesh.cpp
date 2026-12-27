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

#include "tri_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace riot_cad {

void TriMesh::append(const TriMesh &other) {
  const auto off = static_cast<int32_t>(verts.size());
  verts.insert(verts.end(), other.verts.begin(), other.verts.end());
  tris.reserve(tris.size() + other.tris.size());
  for (const auto &t : other.tris)
    tris.push_back({t[0] + off, t[1] + off, t[2] + off});
}

std::array<Vec3, 2> TriMesh::bounds() const {
  constexpr double big = std::numeric_limits<double>::max();
  std::array<Vec3, 2> b{Vec3{big, big, big}, Vec3{-big, -big, -big}};
  for (const auto &v : verts) {
    for (int d = 0; d < 3; d++) {
      b[0][d] = std::min(b[0][d], v[d]);
      b[1][d] = std::max(b[1][d], v[d]);
    }
  }
  return b;
}

double TriMesh::bbox_diagonal() const {
  if (verts.empty()) return 0.0;
  auto b = bounds();
  double s = 0.0;
  for (int d = 0; d < 3; d++)
    s += (b[1][d] - b[0][d]) * (b[1][d] - b[0][d]);
  return std::sqrt(s);
}

std::string MeshReport::summary_closure() const {
  std::ostringstream os;
  switch (closure) {
  case Closure::balanced:
    os << "closed and consistently oriented";
    break;
  case Closure::even:
    os << "closed but inconsistently oriented (" << num_unbalanced_edges << " edges)";
    break;
  case Closure::open:
    os << "NOT closed (" << num_odd_edges << " open edges)";
    break;
  }
  if (num_nonmanifold_edges > 0)
    os << ", " << num_nonmanifold_edges << " non-manifold edges";
  return os.str();
}

std::string MeshReport::summary() const {
  std::ostringstream os;
  os << num_tris << " triangles, " << num_verts << " vertices, " << summary_closure();
  if (num_degenerate_removed > 0)
    os << ", " << num_degenerate_removed << " degenerate triangles removed";
  os << ", enclosed volume " << std::abs(signed_volume);
  return os.str();
}

// =================== STL ===================
namespace {

std::string trim(const std::string &s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

bool is_binary_stl(const std::string &filename, std::uintmax_t file_size) {
  if (file_size < 84) return false;
  std::ifstream f(filename, std::ios::binary);
  char header[80];
  uint32_t ntri = 0;
  f.read(header, 80);
  f.read(reinterpret_cast<char *>(&ntri), 4);
  // the size test is decisive: some binary files begin with "solid" too
  return file_size == 84 + 50 * static_cast<std::uintmax_t>(ntri);
}

TriMesh read_binary_stl(const std::string &filename) {
  std::ifstream f(filename, std::ios::binary);
  char header[80];
  uint32_t ntri = 0;
  f.read(header, 80);
  f.read(reinterpret_cast<char *>(&ntri), 4);
  TriMesh mesh;
  mesh.verts.reserve(3 * static_cast<size_t>(ntri));
  mesh.tris.reserve(ntri);
  std::vector<char> buf(50 * static_cast<size_t>(ntri));
  f.read(buf.data(), buf.size());
  if (!f) throw std::runtime_error("Truncated binary STL file: " + filename);
  for (uint32_t t = 0; t < ntri; t++) {
    const char *rec = buf.data() + 50 * static_cast<size_t>(t) + 12; // skip normal
    for (int v = 0; v < 3; v++) {
      float p[3];
      std::memcpy(p, rec + 12 * v, 12);
      mesh.verts.push_back({p[0], p[1], p[2]});
    }
    const auto i0 = static_cast<int32_t>(3 * t);
    mesh.tris.push_back({i0, i0 + 1, i0 + 2});
  }
  return mesh;
}

TriMesh read_ascii_stl(const std::string &filename, const std::string &solid_name,
                       bool *matched) {
  std::ifstream f(filename);
  if (!f) throw std::runtime_error("Could not open STL file: " + filename);
  TriMesh all, selected;
  bool any_match = false;
  std::vector<Vec3> loop;
  std::string line, word;
  auto emit_loop = [&](TriMesh &m) {
    // fan-triangulate, which also covers the (rare) non-triangular facet
    for (size_t n = 2; n < loop.size(); n++) {
      const auto i0 = static_cast<int32_t>(m.verts.size());
      m.verts.push_back(loop[0]);
      m.verts.push_back(loop[n - 1]);
      m.verts.push_back(loop[n]);
      m.tris.push_back({i0, i0 + 1, i0 + 2});
    }
  };
  bool in_selected = false;
  while (std::getline(f, line)) {
    std::istringstream ls(line);
    if (!(ls >> word)) continue;
    std::transform(word.begin(), word.end(), word.begin(), ::tolower);
    if (word == "solid") {
      std::string rest;
      std::getline(ls, rest);
      in_selected = !solid_name.empty() && trim(rest) == solid_name;
      any_match |= in_selected;
    } else if (word == "outer") {
      loop.clear();
    } else if (word == "vertex") {
      Vec3 p;
      if (!(ls >> p[0] >> p[1] >> p[2]))
        throw std::runtime_error("Malformed vertex in STL file " + filename + ": " +
                                 line);
      loop.push_back(p);
    } else if (word == "endloop") {
      emit_loop(all);
      if (in_selected) emit_loop(selected);
      loop.clear();
    }
  }
  if (matched) *matched = any_match;
  return any_match ? selected : all;
}

} // namespace

TriMesh read_stl(const std::string &filename, const std::string &solid_name,
                 bool *matched) {
  std::ifstream probe(filename, std::ios::binary | std::ios::ate);
  if (!probe) throw std::runtime_error("Could not open STL file: " + filename);
  const auto size = static_cast<std::uintmax_t>(probe.tellg());
  probe.close();
  if (is_binary_stl(filename, size)) {
    if (matched) *matched = false;
    return read_binary_stl(filename);
  }
  return read_ascii_stl(filename, solid_name, matched);
}

void write_stl(const std::string &filename, const TriMesh &mesh,
               const std::string &header) {
  std::ofstream f(filename, std::ios::binary);
  if (!f) throw std::runtime_error("Could not open file for writing: " + filename);
  char hdr[80] = {0};
  std::strncpy(hdr, header.c_str(), 79);
  f.write(hdr, 80);
  const auto ntri = static_cast<uint32_t>(mesh.tris.size());
  f.write(reinterpret_cast<const char *>(&ntri), 4);
  for (const auto &t : mesh.tris) {
    const auto &a = mesh.verts[t[0]], &b = mesh.verts[t[1]], &c = mesh.verts[t[2]];
    Vec3 n{(b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
           (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
           (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])};
    const double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    float rec[12];
    for (int d = 0; d < 3; d++) {
      rec[d] = static_cast<float>(nn > 0 ? n[d] / nn : 0.0);
      rec[3 + d] = static_cast<float>(a[d]);
      rec[6 + d] = static_cast<float>(b[d]);
      rec[9 + d] = static_cast<float>(c[d]);
    }
    f.write(reinterpret_cast<const char *>(rec), 48);
    const uint16_t attr = 0;
    f.write(reinterpret_cast<const char *>(&attr), 2);
  }
}

// =================== processing ===================
namespace {
struct KeyHash {
  size_t operator()(const std::array<int64_t, 3> &k) const {
    uint64_t h = 1469598103934665603ull;
    for (auto v : k) {
      h ^= static_cast<uint64_t>(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    }
    return h;
  }
};
} // namespace

int64_t weld(TriMesh &mesh, double tol) {
  std::vector<int32_t> remap(mesh.verts.size());
  std::vector<Vec3> out;
  out.reserve(mesh.verts.size());
  if (tol <= 0.0) {
    // bitwise identical vertices only
    std::unordered_map<std::array<int64_t, 3>, int32_t, KeyHash> seen;
    for (size_t n = 0; n < mesh.verts.size(); n++) {
      std::array<int64_t, 3> key;
      for (int d = 0; d < 3; d++) {
        double v = mesh.verts[n][d] == 0.0 ? 0.0 : mesh.verts[n][d]; // fold -0 into 0
        std::memcpy(&key[d], &v, sizeof(double));
      }
      auto it = seen.find(key);
      if (it == seen.end()) {
        it = seen.emplace(key, static_cast<int32_t>(out.size())).first;
        out.push_back(mesh.verts[n]);
      }
      remap[n] = it->second;
    }
  } else {
    // hash onto a grid of spacing tol; a match can only be in the 27 neighboring cells
    std::unordered_map<std::array<int64_t, 3>, std::vector<int32_t>, KeyHash> grid;
    const double inv = 1.0 / tol, tolsq = tol * tol;
    for (size_t n = 0; n < mesh.verts.size(); n++) {
      const auto &p = mesh.verts[n];
      std::array<int64_t, 3> c;
      for (int d = 0; d < 3; d++)
        c[d] = static_cast<int64_t>(std::floor(p[d] * inv));
      int32_t found = -1;
      for (int dk = -1; dk <= 1 && found < 0; dk++) {
        for (int dj = -1; dj <= 1 && found < 0; dj++) {
          for (int di = -1; di <= 1 && found < 0; di++) {
            auto it = grid.find({c[0] + di, c[1] + dj, c[2] + dk});
            if (it == grid.end()) continue;
            for (auto id : it->second) {
              const auto &q = out[id];
              const double dsq = (p[0] - q[0]) * (p[0] - q[0]) +
                                 (p[1] - q[1]) * (p[1] - q[1]) +
                                 (p[2] - q[2]) * (p[2] - q[2]);
              if (dsq <= tolsq) {
                found = id;
                break;
              }
            }
          }
        }
      }
      if (found < 0) {
        found = static_cast<int32_t>(out.size());
        out.push_back(p);
        grid[c].push_back(found);
      }
      remap[n] = found;
    }
  }
  int64_t dropped = 0;
  std::vector<Tri> tris;
  tris.reserve(mesh.tris.size());
  for (const auto &t : mesh.tris) {
    Tri r{remap[t[0]], remap[t[1]], remap[t[2]]};
    if (r[0] == r[1] || r[1] == r[2] || r[0] == r[2]) {
      dropped++;
      continue;
    }
    tris.push_back(r);
  }
  mesh.verts.swap(out);
  mesh.tris.swap(tris);
  return dropped;
}

MeshReport analyze(const TriMesh &mesh) {
  MeshReport rep;
  rep.num_tris = static_cast<int64_t>(mesh.tris.size());
  rep.num_verts = static_cast<int64_t>(mesh.verts.size());
  // key (lo, hi) -> {# traversals lo->hi, # traversals hi->lo}
  std::unordered_map<uint64_t, std::array<int32_t, 2>> edges;
  edges.reserve(3 * mesh.tris.size() / 2 + 1);
  double vol = 0.0;
  for (const auto &t : mesh.tris) {
    for (int e = 0; e < 3; e++) {
      const auto a = static_cast<uint32_t>(t[e]);
      const auto b = static_cast<uint32_t>(t[(e + 1) % 3]);
      const bool fwd = a < b;
      const uint64_t key = (static_cast<uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
      edges[key][fwd ? 0 : 1]++;
    }
    const auto &p = mesh.verts[t[0]], &q = mesh.verts[t[1]], &r = mesh.verts[t[2]];
    vol += p[0] * (q[1] * r[2] - q[2] * r[1]) + p[1] * (q[2] * r[0] - q[0] * r[2]) +
           p[2] * (q[0] * r[1] - q[1] * r[0]);
  }
  rep.signed_volume = vol / 6.0;
  for (const auto &e : edges) {
    const int total = e.second[0] + e.second[1];
    if (total % 2) rep.num_odd_edges++;
    if (e.second[0] != e.second[1]) rep.num_unbalanced_edges++;
    if (total > 2) rep.num_nonmanifold_edges++;
  }
  if (rep.num_unbalanced_edges == 0 && rep.num_tris > 0)
    rep.closure = Closure::balanced;
  else if (rep.num_odd_edges == 0 && rep.num_tris > 0)
    rep.closure = Closure::even;
  else
    rep.closure = Closure::open;
  return rep;
}

void flip(TriMesh &mesh) {
  for (auto &t : mesh.tris)
    std::swap(t[1], t[2]);
}

bool Transform::is_identity() const {
  return scale == 1.0 && translate[0] == 0.0 && translate[1] == 0.0 &&
         translate[2] == 0.0 && rotate_angle_deg == 0.0;
}

void apply(TriMesh &mesh, const Transform &t) {
  if (t.is_identity()) return;
  // Rodrigues rotation matrix
  double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  if (t.rotate_angle_deg != 0.0) {
    const auto &a = t.rotate_axis;
    const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (n == 0.0) throw std::runtime_error("CAD rotation axis has zero length");
    const double x = a[0] / n, y = a[1] / n, z = a[2] / n;
    const double th = t.rotate_angle_deg * M_PI / 180.0;
    const double c = std::cos(th), s = std::sin(th), C = 1.0 - c;
    R[0][0] = c + x * x * C;
    R[0][1] = x * y * C - z * s;
    R[0][2] = x * z * C + y * s;
    R[1][0] = y * x * C + z * s;
    R[1][1] = c + y * y * C;
    R[1][2] = y * z * C - x * s;
    R[2][0] = z * x * C - y * s;
    R[2][1] = z * y * C + x * s;
    R[2][2] = c + z * z * C;
  }
  for (auto &v : mesh.verts) {
    Vec3 r;
    for (int i = 0; i < 3; i++)
      r[i] =
          t.scale * (R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2]) + t.translate[i];
    v = r;
  }
  // a reflection (negative scale) reverses orientation; keep outward normals outward
  if (t.scale < 0.0) flip(mesh);
}

void apply_frame(TriMesh &mesh, const std::array<Vec3, 3> &rows, const Vec3 &origin) {
  for (auto &v : mesh.verts) {
    const Vec3 d{v[0] - origin[0], v[1] - origin[1], v[2] - origin[2]};
    for (int i = 0; i < 3; i++)
      v[i] = rows[i][0] * d[0] + rows[i][1] * d[1] + rows[i][2] * d[2];
  }
}

} // namespace riot_cad
