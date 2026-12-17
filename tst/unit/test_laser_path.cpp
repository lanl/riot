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

// Unit tests for the path length returned by Laser::ParticlePusher::step_to_boundary
// (src/laser/laser.hpp).
//
// step_to_boundary advances a laser ray toward the boundary of the cell it is in and
// returns {path, speed}. In a sufficiently strong gradient it may instead take a bounded
// interior substep. The caller (src/laser/laser.cpp) uses the path in two places:
//
//   * the optical depth of the cell,        tau = kappa * path,
//   * the cell energy density diagnostic,   (E / (speed * dt)) * path / volume.
//
// Both only make sense if `path` is the geodesic distance the ray travelled in the cell,
// and `path / speed` is the time it spent there.
//
// Invariants checked here, all of which follow from the definitions in the code:
//
//   * DISTANCE: for a ray moving along x with a uniform density gradient (so the speed
//     changes but the direction does not), the path equals the distance between the
//     entry point and the face it exits through. This also holds when the ray is
//     accelerated or decelerated by the gradient, because velocity Verlet is exact for a
//     constant acceleration and the Verlet step travels the mean of its end speeds times
//     its duration.
//   * TRANSIT TIME: with no force, path / speed equals the time elapsed on the ray.
//   * COMPOSITION: the path of a cell crossed in two successive calls adds up to the
//     distance covered, i.e. a cell cannot "lose" length depending on where it is split.
//
// ParticlePusher only touches the cell through `ndim`, `xb`, `min_size`, `max_node_ne`,
// `ne`, and `grad_ne`, so a mock cell is enough: no mesh or Kokkos device kernel is
// needed. The coordinate system is fixed when Parthenon is configured; these tests are
// written for Cartesian coordinates.

#include <array>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <parthenon/package.hpp>

#include "laser/laser.hpp"

using Catch::Approx;
using parthenon::Real;

namespace {

// Minimal stand-in for Laser::CellInfo: one cell [xlo, xhi] in x with a constant
// electron-density gradient dn/dx = gx. Only the members used by ParticlePusher exist.
struct MockCell {
  int ndim;
  std::array<Real, 6> xb;
  std::array<Real, 3> gradient;
  Real density0;
  bool interpolate_density;

  MockCell(const Real xlo, const Real xhi, const Real gradient, const Real density0 = 0.0)
      : ndim(1), xb{xlo, xhi, -1.0, 1.0, -1.0, 1.0}, gradient{gradient, 0.0, 0.0},
        density0(density0), interpolate_density(density0 != 0.0) {}

  MockCell(const int ndim, const std::array<Real, 6> &bounds,
           const std::array<Real, 3> &gradient)
      : ndim(ndim), xb(bounds), gradient(gradient), density0(0.0),
        interpolate_density(false) {}

  // the smallest width along the directions that the problem has
  Real min_size() const {
    Real size = xb[1] - xb[0];
    if (ndim > 1) size = std::min(size, xb[3] - xb[2]);
    if (ndim > 2) size = std::min(size, xb[5] - xb[4]);
    return size;
  }

  // the largest density at a corner of the cell, which for a density that is linear
  // in each direction is its largest anywhere in it
  Real max_node_ne() const {
    Real nmax = ne(xb[0], xb[2], xb[4]);
    for (int kk = 0; kk <= (ndim > 2); kk++)
      for (int jj = 0; jj <= (ndim > 1); jj++)
        for (int ii = 0; ii <= 1; ii++)
          nmax = std::max(nmax, ne(xb[ii], xb[2 + jj], xb[4 + kk]));
    return nmax;
  }

  Real ne(const Real x, const Real y, const Real z) const {
    return density0 +
           interpolate_density * (gradient[0] * (x - xb[0]) + gradient[1] * (y - xb[2]) +
                                  gradient[2] * (z - xb[4]));
  }

  std::array<Real, 3> grad_ne(const Real, const Real, const Real) const {
    return gradient;
  }
};

constexpr Real kLambda = 5.3e-5;       // cm, 530 nm
constexpr Real kLight = 2.99792458e10; // cm/s
constexpr Real kCell = 1.0e-2;         // cm

// Gradient of n_e that changes (speed)^2 of a ray by `dv2_over_c2` * c^2 across a cell of
// width kCell. In the code, the ray acceleration is a = -(c^2 / 2) grad(n_e) / n_crit
// (accel_coeff * n_crit == c^2 / 2), so a * kCell == (c^2 / 2) * dv2_over_c2 gives
// v1^2 = v0^2 - dv2_over_c2 c^2 for a ray crossing the cell along x.
Real gradient_for(const Real dv2_over_c2) {
  return dv2_over_c2 * Laser::ne_crit(kLambda) / kCell;
}
Laser::LaserParticle make_ray(const Real x, const Real v) {
  Laser::LaserParticle lp;
  lp.t = 0.0;
  lp.x = {x, 0.0, 0.0};
  lp.v = {v, 0.0, 0.0};
  lp.energy = 1.0;
  lp.lambda = kLambda;
  return lp;
}

} // namespace

TEST_CASE("Radial intersections pass through the cylindrical axis", "[ray][geometry]") {
  const Real inward = RayTrace::radial_in(1.0, -0.5, 0.25, 0.25);
  const Real through_axis = RayTrace::radial_out(1.0, -0.5, 0.25, 1.0);
  CHECK(inward == Approx(0.25));
  CHECK(through_axis == Approx(1.5));

  const Real misses_inner_face = RayTrace::radial_in(1.0, -0.5, 1.0, 0.25);
  CHECK(misses_inner_face == std::numeric_limits<Real>::max());
}

TEST_CASE("Snell interface update preserves the tangential wave vector",
          "[laser][snell]") {
  const Real old_index = 1.0;
  const Real new_index = 0.8;
  const Real sin_incident = 0.4;
  const Real cos_incident = std::sqrt(1.0 - sin_incident * sin_incident);
  std::array<Real, 3> velocity{pc::c * cos_incident, pc::c * sin_incident, 0.0};
  const std::array<Real, 3> normal{1.0, 0.0, 0.0};

  REQUIRE(Laser::ApplySnellsLaw(velocity, normal, old_index, new_index));
  CHECK(velocity[1] / pc::c == Approx(old_index * sin_incident));
  CHECK(std::sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1]) / pc::c ==
        Approx(new_index));
  CHECK(velocity[0] > 0.0);
}

TEST_CASE("Snell interface update is reversible", "[laser][snell]") {
  const std::array<Real, 3> forward_normal{1.0, 0.0, 0.0};
  const std::array<Real, 3> reverse_normal{-1.0, 0.0, 0.0};
  std::array<Real, 3> velocity{pc::c * std::sqrt(0.75), 0.5 * pc::c, 0.0};
  const auto initial = velocity;

  REQUIRE(Laser::ApplySnellsLaw(velocity, forward_normal, 1.0, 0.8));
  for (Real &component : velocity)
    component = -component;
  REQUIRE(Laser::ApplySnellsLaw(velocity, reverse_normal, 0.8, 1.0));
  for (int d = 0; d < 3; ++d)
    CHECK(velocity[d] == Approx(-initial[d]));
}

TEST_CASE("Snell interface update reflects above the critical angle", "[laser][snell]") {
  const Real inverse_sqrt_two = 1.0 / std::sqrt(2.0);
  std::array<Real, 3> velocity{pc::c * inverse_sqrt_two, pc::c * inverse_sqrt_two, 0.0};
  const std::array<Real, 3> normal{1.0, 0.0, 0.0};

  CHECK_FALSE(Laser::ApplySnellsLaw(velocity, normal, 1.0, 0.5));
  CHECK(velocity[0] / pc::c == Approx(-inverse_sqrt_two));
  CHECK(velocity[1] / pc::c == Approx(inverse_sqrt_two));
}

TEST_CASE("ParticlePusher crosses the cylindrical axis", "[laser][pusher][geometry]") {
  if (!parthenon::IsCoord<parthenon::UniformCylindrical>())
    SKIP("This test requires cylindrical coordinates");

  MockCell cell(0.0, kCell, 0.0);
  auto ray = make_ray(0.5 * kCell, -1.0);
  Laser::ParticlePusher pusher(ray, cell);
  const auto [path, speed] = pusher.step_to_boundary(1.0e300);
  CHECK(path == Approx(1.5 * kCell).epsilon(1.0e-12));
  CHECK(speed == Approx(1.0));
  CHECK(ray.x[0] == Approx(-kCell).epsilon(1.0e-12));
}

TEST_CASE("ParticlePusher bounds an unconverged cylindrical turnaround",
          "[laser][pusher][geometry]") {
  if (!parthenon::IsCoord<parthenon::UniformCylindrical>())
    SKIP("This test requires cylindrical coordinates");

  constexpr Real rlo = 7.1765625e-3;
  constexpr Real rhi = 8.970703125e-3;
  const Real dr = rhi - rlo;
  MockCell cell(rlo, rhi, gradient_for(-4.0) * kCell / dr);
  auto ray = make_ray(8.182e-3, -2.5e9);

  const Real t0 = ray.t;
  Laser::ParticlePusher pusher(ray, cell);
  const auto [path, speed] = pusher.step_to_boundary(1.0e300);

  CHECK(ray.t > t0);
  CHECK(path > 0.0);
  CHECK(speed > 0.0);
  CHECK(std::abs(ray.x[0]) >= rlo - dr);
  CHECK(std::abs(ray.x[0]) <= rhi + dr);
}

TEST_CASE("ParticlePusher limits acceleration transverse to the first face",
          "[laser][pusher][geometry]") {
  if (!parthenon::IsCoord<parthenon::UniformCylindrical>())
    SKIP("This test requires cylindrical coordinates");

  constexpr Real rlo = 0.0246694;
  constexpr Real rhi = 0.0251180;
  constexpr Real zlo = -0.0394711;
  constexpr Real zhi = -0.0390226;
  constexpr Real az = -1.42706e25;
  const Real grad_z = -2.0 * az * Laser::ne_crit(kLambda) / (kLight * kLight);
  MockCell cell(2, {rlo, rhi, zlo, zhi, -1.0, 1.0}, {0.0, 0.0, grad_z});
  auto ray = make_ray(0.0246830, 2.97e10);
  ray.x[2] = zlo;
  ray.v[2] = 2.97e10;

  Laser::ParticlePusher pusher(ray, cell);
  const auto [path, speed] = pusher.step_to_boundary(1.0e300);
  const Real radius = std::sqrt(ray.x[0] * ray.x[0] + ray.x[1] * ray.x[1]);

  CHECK(ray.t > 0.0);
  CHECK(path > 0.0);
  CHECK(speed > 0.0);
  CHECK(radius >= rlo);
  CHECK(radius <= rhi);
  CHECK(ray.x[2] >= zlo);
  CHECK(ray.x[2] <= zhi);
}

TEST_CASE("ParticlePusher path length is the distance travelled, no force",
          "[laser][pusher]") {
  if (!parthenon::IsCoord<parthenon::UniformCartesian>())
    SKIP("These tests use a Cartesian mock cell");
  for (const Real v : {0.3 * kLight, kLight, 1.0}) {
    MockCell cell(0.0, kCell, 0.0);
    auto lp = make_ray(0.0, v);
    Laser::ParticlePusher pusher(lp, cell);
    const auto [path, speed] = pusher.step_to_boundary(1.0e300);
    // The ray went from x = 0 to the face at x = kCell.
    CHECK(path == Approx(kCell).epsilon(1.0e-12));
    CHECK(speed == Approx(v).epsilon(1.0e-12));
    // With a constant speed the time on the ray is the length over the speed.
    CHECK(path / speed == Approx(lp.t).epsilon(1.0e-12));
  }
}

TEST_CASE("ParticlePusher path length is the distance travelled, with a force",
          "[laser][pusher]") {
  if (!parthenon::IsCoord<parthenon::UniformCartesian>())
    SKIP("These tests use a Cartesian mock cell");
  // Ray entering a cell with n_e rising (decelerates) and falling (accelerates), and
  // leaving through either face.
  struct Case {
    Real dv2; // change of v^2 over the cell in units of c^2 (sign of acceleration)
    Real v0;  // entry speed in units of c
    bool rightward;
  };
  const Case cases[] = {
      {+0.30, 0.80, true},  // decelerating, +x
      {+0.05, 0.50, true},  // weakly decelerating
      {-0.30, 0.80, true},  // accelerating
      {-0.60, 0.30, true},  // strongly accelerating
      {+0.30, 0.80, false}, // decelerating, -x
      {-0.30, 0.80, false}, // accelerating, -x
  };
  for (const auto &c : cases) {
    DYNAMIC_SECTION("dv2 = " << c.dv2 << " v0 = " << c.v0
                             << (c.rightward ? " +x" : " -x")) {
      // grad(n_e) as seen along the direction of travel has the sign set by dv2.
      const Real g = (c.rightward ? 1.0 : -1.0) * gradient_for(c.dv2);
      MockCell cell(0.0, kCell, g);
      const Real x0 = c.rightward ? 0.0 : kCell;
      const Real v0 = (c.rightward ? 1.0 : -1.0) * c.v0 * kLight;
      auto lp = make_ray(x0, v0);
      Real path = 0.0;
      Real speed = 0.0;
      int steps = 0;
      do {
        Laser::ParticlePusher pusher(lp, cell);
        const auto result = pusher.step_to_boundary(1.0e300);
        path += result.first;
        speed = result.second;
        steps++;
      } while (steps < 1000 && (c.rightward ? lp.x[0] < kCell * (1.0 - 1.0e-12)
                                            : lp.x[0] > kCell * 1.0e-12));
      REQUIRE(steps < 1000);
      CHECK(path == Approx(kCell).epsilon(1.0e-8));
      // the mean of the entry and exit speeds lies between them
      const Real vexit = std::abs(lp.v[0]);
      CHECK(speed > std::min(c.v0 * kLight, vexit) * (1.0 - 1.0e-12));
      CHECK(speed < std::max(c.v0 * kLight, vexit) * (1.0 + 1.0e-12));
    }
  }
}

TEST_CASE("ParticlePusher path lengths of adjacent cells add up", "[laser][pusher]") {
  if (!parthenon::IsCoord<parthenon::UniformCartesian>())
    SKIP("These tests use a Cartesian mock cell");
  // Cross a region of width 2 * kCell as two cells with the same gradient. The summed
  // path must be 2 * kCell regardless of the split.
  const Real g = gradient_for(0.1);
  Real total = 0.0;
  auto lp = make_ray(0.0, 0.7 * kLight);
  for (int cell = 0; cell < 2; cell++) {
    MockCell mock(cell * kCell, (cell + 1) * kCell, g);
    Laser::ParticlePusher pusher(lp, mock);
    total += pusher.step_to_boundary(1.0e300).first;
  }
  CHECK(total == Approx(2.0 * kCell).epsilon(1.0e-9));
}

TEST_CASE("ParticlePusher disables refraction in cold cells", "[laser][pusher]") {
  if (!parthenon::IsCoord<parthenon::UniformCartesian>())
    SKIP("These tests use a Cartesian mock cell");

  MockCell cell(0.0, kCell, gradient_for(0.6));
  auto ray = make_ray(0.0, 0.5 * kLight);
  const Real initial_velocity = ray.v[0];
  Laser::ParticlePusher pusher(ray, cell, false);
  const auto [path, speed] = pusher.step_to_boundary(1.0e300);

  CHECK(ray.x[0] == Approx(kCell).epsilon(1.0e-12));
  CHECK(ray.v[0] == Approx(initial_velocity).epsilon(1.0e-12));
  CHECK(path == Approx(kCell).epsilon(1.0e-12));
  CHECK(speed == Approx(initial_velocity).epsilon(1.0e-12));
}

TEST_CASE("ParticlePusher detects the critical surface before turning",
          "[laser][pusher][critical]") {
  if (!parthenon::IsCoord<parthenon::UniformCartesian>())
    SKIP("These tests use a Cartesian mock cell");

  const Real ncrit = Laser::ne_crit(kLambda);
  MockCell cell(0.0, kCell, 2.0 * ncrit / kCell, 0.01 * ncrit);
  auto ray = make_ray(0.0, kLight * std::sqrt(0.99));
  Real path = 0.0;
  Real speed = 0.0;
  bool reached_critical = false;
  for (int step = 0; step < 100 && !reached_critical; step++) {
    Laser::ParticlePusher pusher(ray, cell);
    const auto result = pusher.step_to_boundary(1.0e300);
    path += result.first;
    speed = result.second;
    reached_critical = pusher.reached_critical_surface();
  }

  CHECK(reached_critical);
  CHECK(cell.ne(ray.x[0], ray.x[1], ray.x[2]) == Approx(ncrit).epsilon(2.0e-10));
  CHECK(ray.x[0] == Approx(0.495 * kCell).epsilon(2.0e-10));
  CHECK(path == Approx(ray.x[0]).epsilon(2.0e-10));
  CHECK(speed > 0.0);
  Laser::ParticlePusher downstream(ray, cell);
  CHECK(downstream.move_to_higher_density_cell());
  CHECK(ray.x[0] == Approx(kCell).epsilon(2.0e-10));
  CHECK(ray.v[0] > 0.0);
}

TEST_CASE("ParticlePusher preserves oblique subcritical turning",
          "[laser][pusher][critical]") {
  if (!parthenon::IsCoord<parthenon::UniformCartesian>())
    SKIP("These tests use a Cartesian mock cell");

  const Real ncrit = Laser::ne_crit(kLambda);
  MockCell cell(0.0, kCell, 2.0 * ncrit / kCell, 0.01 * ncrit);
  auto ray = make_ray(0.0, 0.2 * kLight);
  ray.v[1] = kLight * std::sqrt(0.95);
  bool reached_critical = false;
  for (int step = 0; step < 100 && ray.x[0] >= 0.0 && ray.x[0] <= kCell; step++) {
    Laser::ParticlePusher pusher(ray, cell);
    pusher.step_to_boundary(1.0e300);
    reached_critical = reached_critical || pusher.reached_critical_surface();
  }

  CHECK_FALSE(reached_critical);
  CHECK(ray.v[0] < 0.0);
  CHECK(ray.x[0] <= 0.0);
}
