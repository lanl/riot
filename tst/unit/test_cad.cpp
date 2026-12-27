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

// Unit tests for the triangulated-surface CAD regions (src/riot_pgen/cad/).
//
// Shapes with known exact geometry (cube, sphere, torus, thin plate) are built as
// triangle meshes, and point classification is compared against the exact shape. Points
// closer to the surface than the tessellation error are skipped for curved shapes; for
// polyhedra (cube, plate) the mesh is exact and every point must agree. Many test
// lattices are deliberately aligned with mesh vertices and edges, which is where naive
// ray casting double counts or misses crossings.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "riot_pgen/cad/mesh_solid.hpp"
#include "riot_pgen/cad/tri_mesh.hpp"

using namespace riot_cad;
using Catch::Approx;

namespace {

// axis-aligned box as 12 triangles, outward oriented
TriMesh make_box(Vec3 lo, Vec3 hi) {
  TriMesh m;
  for (int k = 0; k < 2; k++)
    for (int j = 0; j < 2; j++)
      for (int i = 0; i < 2; i++)
        m.verts.push_back({i ? hi[0] : lo[0], j ? hi[1] : lo[1], k ? hi[2] : lo[2]});
  // vertex index = i + 2j + 4k
  const int faces[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4},
                           {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
  for (auto &f : faces) {
    m.tris.push_back({f[0], f[1], f[2]});
    m.tris.push_back({f[0], f[2], f[3]});
  }
  return m;
}

// UV sphere, outward oriented, poles shared
TriMesh make_sphere(Vec3 c, double r, int nlat, int nlon) {
  TriMesh m;
  m.verts.push_back({c[0], c[1], c[2] + r});
  for (int a = 1; a < nlat; a++) {
    const double th = M_PI * a / nlat;
    for (int b = 0; b < nlon; b++) {
      const double ph = 2.0 * M_PI * b / nlon;
      m.verts.push_back({c[0] + r * std::sin(th) * std::cos(ph),
                         c[1] + r * std::sin(th) * std::sin(ph),
                         c[2] + r * std::cos(th)});
    }
  }
  m.verts.push_back({c[0], c[1], c[2] - r});
  const int south = static_cast<int>(m.verts.size()) - 1;
  auto ring = [&](int a, int b) { return 1 + (a - 1) * nlon + (b % nlon); };
  for (int b = 0; b < nlon; b++)
    m.tris.push_back({0, ring(1, b), ring(1, b + 1)});
  for (int a = 1; a < nlat - 1; a++) {
    for (int b = 0; b < nlon; b++) {
      m.tris.push_back({ring(a, b), ring(a + 1, b), ring(a + 1, b + 1)});
      m.tris.push_back({ring(a, b), ring(a + 1, b + 1), ring(a, b + 1)});
    }
  }
  for (int b = 0; b < nlon; b++)
    m.tris.push_back({south, ring(nlat - 1, b + 1), ring(nlat - 1, b)});
  return m;
}

// torus about z with major radius R, minor radius r
TriMesh make_torus(double R, double r, int nu, int nv) {
  TriMesh m;
  for (int a = 0; a < nu; a++) {
    const double u = 2.0 * M_PI * a / nu;
    for (int b = 0; b < nv; b++) {
      const double v = 2.0 * M_PI * b / nv;
      m.verts.push_back({(R + r * std::cos(v)) * std::cos(u),
                         (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
    }
  }
  auto id = [&](int a, int b) { return (a % nu) * nv + (b % nv); };
  for (int a = 0; a < nu; a++) {
    for (int b = 0; b < nv; b++) {
      m.tris.push_back({id(a, b), id(a + 1, b), id(a + 1, b + 1)});
      m.tris.push_back({id(a, b), id(a + 1, b + 1), id(a, b + 1)});
    }
  }
  return m;
}

// lattice of n^3 points spanning [lo, hi] inclusive
std::vector<double> lattice(Vec3 lo, Vec3 hi, int n) {
  std::vector<double> x;
  for (int k = 0; k < n; k++)
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        x.push_back(lo[0] + (hi[0] - lo[0]) * i / (n - 1));
        x.push_back(lo[1] + (hi[1] - lo[1]) * j / (n - 1));
        x.push_back(lo[2] + (hi[2] - lo[2]) * k / (n - 1));
      }
  return x;
}

std::vector<char> classify(const MeshSolid &s, const std::vector<double> &x) {
  std::vector<char> in(x.size() / 3);
  s.classify(x.data(), in.size(), in.data());
  return in;
}

template <typename F>
int count_mismatch(const std::vector<double> &x, const std::vector<char> &in, F &&exact,
                   double skip_band = 0.0) {
  int bad = 0;
  for (std::size_t n = 0; n < in.size(); n++) {
    const double *p = &x[3 * n];
    const double sd = exact(p[0], p[1], p[2]); // signed distance, < 0 inside
    if (std::abs(sd) <= skip_band) continue;
    if (static_cast<bool>(in[n]) != (sd < 0.0)) bad++;
  }
  return bad;
}

std::string tmpfile(const std::string &name) { return "riot_test_cad_" + name; }

} // namespace

TEST_CASE("CAD box: exact classification on lattices aligned with vertices and edges",
          "[cad]") {
  MeshSolid box(make_box({-1, -1, -1}, {1, 1, 1}));
  REQUIRE(box.report().closure == Closure::balanced);
  REQUIRE(box.rule() == Rule::nonzero);
  REQUIRE(box.report().signed_volume == Approx(8.0));
  // spacing 0.25 puts lattice lines exactly through the box's edges, vertices, and the
  // diagonals of its faces (where the two triangles of a face meet)
  auto x = lattice({-1.5, -1.5, -1.5}, {1.5, 1.5, 1.5}, 13);
  auto in = classify(box, x);
  auto exact = [](double a, double b, double c) {
    return std::max({std::abs(a), std::abs(b), std::abs(c)}) - 1.0;
  };
  // points exactly on the surface may go either way; everything else must be exact
  REQUIRE(count_mismatch(x, in, exact, 1.e-12) == 0);
}

TEST_CASE("CAD sphere: matches the exact sphere away from the tessellation error",
          "[cad]") {
  const double r = 0.8;
  auto mesh = make_sphere({0.1, -0.05, 0.02}, r, 64, 128);
  MeshSolid s(mesh);
  REQUIRE(s.report().closure == Closure::balanced);
  // the volume of the inscribed polyhedron converges to the sphere's
  REQUIRE(s.report().signed_volume == Approx(4.0 / 3.0 * M_PI * r * r * r).epsilon(2e-3));
  const double chord = r * (1.0 - std::cos(M_PI / 64)); // max tessellation error
  auto exact = [&](double a, double b, double c) {
    return std::sqrt((a - 0.1) * (a - 0.1) + (b + 0.05) * (b + 0.05) +
                     (c - 0.02) * (c - 0.02)) -
           r;
  };
  auto x = lattice({-1, -1, -1}, {1, 1, 1}, 61);
  REQUIRE(count_mismatch(x, classify(s, x), exact, 1.01 * chord) == 0);

  // random points, which share no rows: every point gets its own line
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  std::vector<double> xr(3 * 20000);
  for (auto &v : xr)
    v = U(gen);
  REQUIRE(count_mismatch(xr, classify(s, xr), exact, 1.01 * chord) == 0);
}

TEST_CASE("CAD sphere: lines through every vertex are counted consistently", "[cad]") {
  // lines passing exactly through mesh vertices are the classic failure of ray casting
  auto mesh = make_sphere({0, 0, 0}, 1.0, 16, 32);
  MeshSolid s(mesh);
  std::vector<double> x;
  for (const auto &v : mesh.verts) {
    // two points on the x-line through this vertex: one in the middle, one outside
    for (double px : {0.0, 0.999 * v[0]}) {
      x.insert(x.end(), {px, v[1], v[2]});
    }
  }
  auto in = classify(s, x);
  const double chord = 1.0 - std::cos(M_PI / 16);
  auto exact = [](double a, double b, double c) {
    return std::sqrt(a * a + b * b + c * c) - 1.0;
  };
  REQUIRE(count_mismatch(x, in, exact, chord) == 0);
}

TEST_CASE("CAD torus: non-convex, genus-one solid", "[cad]") {
  const double R = 0.6, r = 0.25;
  MeshSolid s(make_torus(R, r, 96, 48));
  REQUIRE(s.report().closure == Closure::balanced);
  const double chord =
      (R + r) * (1.0 - std::cos(M_PI / 96)) + r * (1 - std::cos(M_PI / 48));
  auto exact = [&](double a, double b, double c) {
    const double q = std::sqrt(a * a + b * b) - R;
    return std::sqrt(q * q + c * c) - r;
  };
  auto x = lattice({-1, -1, -0.5}, {1, 1, 0.5}, 51);
  auto in = classify(s, x);
  REQUIRE(count_mismatch(x, in, exact, 1.01 * chord) == 0);
  // the hole is outside
  REQUIRE_FALSE(s.contains({0, 0, 0}));
  REQUIRE(s.contains({R, 0, 0}));
}

TEST_CASE("CAD thin plate: features much thinner than the sample spacing", "[cad]") {
  // a plate 1e-4 thick sampled at spacing 0.05: the old corner-refinement mesh could
  // miss it entirely; direct classification sees exactly the points inside it
  const double t = 1.e-4;
  MeshSolid s(make_box({-0.5, -0.5, 0.1}, {0.5, 0.5, 0.1 + t}));
  std::vector<double> x;
  for (int j = -12; j <= 12; j++)
    for (int i = -12; i <= 12; i++)
      x.insert(x.end(), {0.05 * i + 0.001, 0.05 * j + 0.001, 0.1 + 0.5 * t});
  auto in = classify(s, x);
  for (std::size_t n = 0; n < in.size(); n++) {
    const bool expect = std::abs(x[3 * n]) < 0.5 && std::abs(x[3 * n + 1]) < 0.5;
    REQUIRE(static_cast<bool>(in[n]) == expect);
  }
  REQUIRE_FALSE(s.contains({0.001, 0.001, 0.1 + 2 * t}));
}

TEST_CASE("CAD overlapping solids form a union", "[cad]") {
  auto m = make_box({0, 0, 0}, {2, 1, 1});
  m.append(make_box({1, 0.5, 0.5}, {3, 2, 2}));
  MeshSolid s(m);
  REQUIRE(s.report().closure == Closure::balanced);
  REQUIRE(s.rule() == Rule::nonzero);
  // in the overlap a parity test would say "outside"
  REQUIRE(s.contains({1.5, 0.75, 0.75}));
  REQUIRE(s.contains({0.5, 0.25, 0.25}));
  REQUIRE(s.contains({2.5, 1.5, 1.5}));
  REQUIRE_FALSE(s.contains({0.5, 1.5, 1.5}));
  MeshSolid xor_solid(m, Rule::parity);
  REQUIRE_FALSE(xor_solid.contains({1.5, 0.75, 0.75}));
}

TEST_CASE("CAD hollow solid: an inward-facing inner shell is a cavity", "[cad]") {
  auto m = make_sphere({0, 0, 0}, 1.0, 32, 64);
  auto inner = make_sphere({0, 0, 0}, 0.5, 32, 64);
  flip(inner);
  m.append(inner);
  MeshSolid s(m);
  REQUIRE(s.contains({0.75, 0, 0.01}));
  REQUIRE_FALSE(s.contains({0.1, 0.02, 0.03}));
  REQUIRE_FALSE(s.contains({1.2, 0, 0}));
}

TEST_CASE("CAD inverted orientation is corrected", "[cad]") {
  auto m = make_sphere({0, 0, 0}, 1.0, 24, 48);
  flip(m);
  MeshSolid s(m);
  REQUIRE(s.report().signed_volume > 0.0);
  REQUIRE(s.contains({0.1, 0.2, 0.3}));
  REQUIRE_FALSE(s.contains({0.1, 0.2, 1.3}));
}

TEST_CASE("CAD open surface: vote and winding number tolerate holes", "[cad]") {
  auto m = make_sphere({0, 0, 0}, 1.0, 32, 64);
  // punch a hole near the north pole
  m.tris.erase(m.tris.begin(), m.tris.begin() + 64 + 20);
  MeshSolid s(m);
  REQUIRE(s.report().closure == Closure::open);
  REQUIRE(s.rule() == Rule::vote);
  auto exact = [](double a, double b, double c) {
    return std::sqrt(a * a + b * b + c * c) - 1.0;
  };
  // keep away from the hole (z > 0.8) and from the surface
  std::vector<double> x;
  auto all = lattice({-1.2, -1.2, -1.2}, {1.2, 1.2, 0.6}, 31);
  for (std::size_t n = 0; n < all.size() / 3; n++) {
    const double *p = &all[3 * n];
    if (std::abs(exact(p[0], p[1], p[2])) > 0.05) x.insert(x.end(), p, p + 3);
  }
  REQUIRE(count_mismatch(x, classify(s, x), exact) == 0);
  MeshSolid w(m, Rule::winding);
  REQUIRE(count_mismatch(x, classify(w, x), exact) == 0);
  // the winding number itself, whose far-field approximation is good to a few percent
  MeshSolid closed(make_sphere({0, 0, 0}, 1.0, 32, 64), Rule::winding);
  REQUIRE(closed.winding_number({0.1, 0.2, 0.3}) == Approx(1.0).margin(0.03));
  REQUIRE(closed.winding_number({1.5, 0.2, 0.3}) == Approx(0.0).margin(0.03));
}

TEST_CASE("CAD STL round trip, welding, and solid selection", "[cad]") {
  // binary
  auto box = make_box({0, 0, 0}, {1, 2, 3});
  const auto bin = tmpfile("box.stl");
  write_stl(bin, box);
  auto rb = read_stl(bin);
  REQUIRE(rb.tris.size() == 12);
  REQUIRE(rb.verts.size() == 36); // unwelded
  weld(rb, 0.0);
  REQUIRE(rb.verts.size() == 8);
  REQUIRE(analyze(rb).closure == Closure::balanced);
  REQUIRE(analyze(rb).signed_volume == Approx(6.0));
  std::remove(bin.c_str());

  // ASCII with two named solids; select one by name
  const auto asc = tmpfile("two.stl");
  {
    std::ofstream f(asc);
    auto write_solid = [&](const std::string &name, const TriMesh &m) {
      f << "solid " << name << "\n";
      for (const auto &t : m.tris) {
        f << "  facet normal 0 0 0\n    outer loop\n";
        for (int k = 0; k < 3; k++)
          f << "      vertex " << m.verts[t[k]][0] << " " << m.verts[t[k]][1] << " "
            << m.verts[t[k]][2] << "\n";
        f << "    endloop\n  endfacet\n";
      }
      f << "endsolid " << name << "\n";
    };
    write_solid("left", make_box({0, 0, 0}, {1, 1, 1}));
    write_solid("right", make_box({2, 0, 0}, {3, 1, 1}));
  }
  bool matched = false;
  auto right = read_stl(asc, "right", &matched);
  REQUIRE(matched);
  weld(right, 0.0);
  MeshSolid sr(right);
  REQUIRE(sr.contains({2.5, 0.5, 0.5}));
  REQUIRE_FALSE(sr.contains({0.5, 0.5, 0.5}));
  auto both = read_stl(asc, "nonexistent", &matched);
  REQUIRE_FALSE(matched);
  REQUIRE(both.tris.size() == 24);
  std::remove(asc.c_str());

  // tolerance welding closes small gaps between nearly coincident vertices
  auto gap = make_box({0, 0, 0}, {1, 1, 1});
  TriMesh split;
  for (const auto &t : gap.tris) {
    const auto i0 = static_cast<int32_t>(split.verts.size());
    for (int k = 0; k < 3; k++) {
      auto v = gap.verts[t[k]];
      v[0] += 1.e-9 * (split.verts.size() % 3); // jitter the copies
      split.verts.push_back(v);
    }
    split.tris.push_back({i0, i0 + 1, i0 + 2});
  }
  auto bitwise = split;
  weld(bitwise, 0.0);
  REQUIRE(analyze(bitwise).closure == Closure::open);
  weld(split, 1.e-6);
  REQUIRE(split.verts.size() == 8);
  REQUIRE(analyze(split).closure == Closure::balanced);
}

TEST_CASE("CAD transforms", "[cad]") {
  auto m = make_box({0, 0, 0}, {1, 1, 1});
  Transform t;
  t.scale = 0.1;
  t.translate = {5, 0, 0};
  t.rotate_axis = {0, 0, 1};
  t.rotate_angle_deg = 90.0;
  apply(m, t);
  // unit cube scaled to 0.1, rotated 90 deg about z (x -> y, y -> -x), shifted in x
  MeshSolid s(m);
  REQUIRE(s.contains({4.95, 0.05, 0.05}));
  REQUIRE_FALSE(s.contains({5.05, 0.05, 0.05}));
  REQUIRE(s.report().signed_volume == Approx(1.e-3));
  // a reflection keeps the solid right side out
  auto r = make_box({0, 0, 0}, {1, 1, 1});
  Transform mirror;
  mirror.scale = -1.0;
  apply(r, mirror);
  REQUIRE(analyze(r).signed_volume == Approx(1.0));
}

TEST_CASE("CAD batches mixing rows and isolated points agree with single queries",
          "[cad]") {
  MeshSolid s(make_torus(0.6, 0.25, 48, 24));
  auto x = lattice({-1, -1, -0.4}, {1, 1, 0.4}, 21);
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  for (int n = 0; n < 500; n++)
    x.insert(x.end(), {U(gen), U(gen), 0.4 * U(gen)});
  auto in = classify(s, x);
  for (std::size_t n = 0; n < in.size(); n++) {
    REQUIRE(static_cast<bool>(in[n]) ==
            s.contains({x[3 * n], x[3 * n + 1], x[3 * n + 2]}));
  }
}

TEST_CASE("CAD solid images can be copied and used in place", "[cad]") {
  // how a node's ranks share one copy: the image holds no pointers, so a copy of its
  // bytes anywhere (here a plain buffer, in riot an MPI shared-memory window) works
  for (const Rule rule : {Rule::nonzero, Rule::vote}) {
    MeshSolid original(make_torus(0.6, 0.25, 48, 24), rule);
    auto copy = std::make_shared<std::vector<std::max_align_t>>(
        original.image_bytes() / sizeof(std::max_align_t) + 1);
    std::memcpy(copy->data(), original.image(), original.image_bytes());
    MeshSolid view(copy->data(), copy);
    REQUIRE(view.num_triangles() == original.num_triangles());
    REQUIRE(view.rule() == original.rule());
    auto x = lattice({-1, -1, -0.4}, {1, 1, 0.4}, 25);
    REQUIRE(classify(view, x) == classify(original, x));
  }
  // the winding-number data is only stored for rules that use it
  MeshSolid lean(make_torus(0.6, 0.25, 48, 24), Rule::nonzero);
  MeshSolid full(make_torus(0.6, 0.25, 48, 24), Rule::winding);
  REQUIRE(lean.image_bytes() < full.image_bytes());
}

TEST_CASE("CAD solids culled to a sampling plane or line give the same answers",
          "[cad]") {
  // reduced-dimension runs only sample a plane (2D) or a line (1D); a solid told so keeps
  // only the triangles crossing it
  const auto torus = make_torus(0.6, 0.25, 96, 48);
  MeshSolid full(torus);

  SECTION("a plane") {
    SamplingRestriction plane;
    plane.fixed = {false, true, false}; // y = 0.1
    plane.value = {0.0, 0.1, 0.0};
    MeshSolid cut(torus, Rule::automatic, plane);
    REQUIRE(cut.culled());
    REQUIRE(cut.num_triangles() < full.num_triangles() / 10);
    REQUIRE(cut.image_bytes() < full.image_bytes() / 10);
    REQUIRE(cut.report().num_tris == full.report().num_tris); // report: whole surface
    std::vector<double> x;
    for (int k = 0; k <= 40; k++)
      for (int i = 0; i <= 80; i++)
        x.insert(x.end(), {-1.0 + 0.025 * i, 0.1, -0.4 + 0.02 * k});
    REQUIRE(classify(cut, x) == classify(full, x));
    REQUIRE_THROWS_AS(cut.contains({0.6, 0.0, 0.0}), std::invalid_argument);
  }

  SECTION("a line") {
    SamplingRestriction line;
    line.fixed = {false, true, true}; // y = z = 0
    MeshSolid cut(torus, Rule::automatic, line);
    REQUIRE(cut.culled());
    REQUIRE(cut.num_triangles() < 100);
    std::vector<double> x;
    for (int i = 0; i <= 200; i++)
      x.insert(x.end(), {-1.0 + 0.01 * i, 0.0, 0.0});
    REQUIRE(classify(cut, x) == classify(full, x));
  }

  SECTION("a plane that misses the solid") {
    SamplingRestriction plane;
    plane.fixed = {false, false, true};
    plane.value = {0.0, 0.0, 5.0};
    MeshSolid cut(torus, Rule::automatic, plane);
    REQUIRE_FALSE(cut.contains({0.6, 0.0, 5.0}));
  }

  SECTION("surfaces with holes keep every triangle") {
    auto open = torus;
    open.tris.pop_back();
    SamplingRestriction plane;
    plane.fixed = {false, true, false};
    MeshSolid cut(open, Rule::automatic, plane);
    REQUIRE(cut.rule() == Rule::vote);
    REQUIRE_FALSE(cut.culled());
    REQUIRE(cut.num_triangles() == open.tris.size());
  }
}
