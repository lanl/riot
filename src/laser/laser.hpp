//========================================================================================
// (C) (or copyright) 2024-2026. Triad National Security, LLC. All rights reserved.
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
#ifndef LASER_LASER_HPP_
#define LASER_LASER_HPP_

#include <limits>
#include <memory>

#include <parthenon/package.hpp>
using namespace parthenon::package::prelude;
#include <parthenon/driver.hpp>
using namespace parthenon::driver::prelude;
using pc = parthenon::constants::PhysicalConstants<parthenon::constants::CGS>;

#include "laser_props.hpp"
#include "riot_utils/ray_trace.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace Laser {

KOKKOS_FORCEINLINE_FUNCTION
Real ne_crit(const Real lambda) {
  return M_PI * pc::me * pc::c * pc::c / (lambda * lambda * pc::qe * pc::qe);
}

// Refract a ray across a planar interface. The normal points from the old medium into
// the new one. The velocity magnitude is c times the optical index. On total internal
// reflection the velocity is reflected in the old medium and false is returned.
KOKKOS_INLINE_FUNCTION
bool ApplySnellsLaw(std::array<Real, 3> &velocity, const std::array<Real, 3> &normal,
                    const Real old_index, const Real new_index) {
  Real speed2 = 0.0;
  Real normal_velocity = 0.0;
  for (int d = 0; d < 3; ++d) {
    speed2 += velocity[d] * velocity[d];
    normal_velocity += velocity[d] * normal[d];
  }
  if (!(speed2 > 0.0) || !(old_index >= 0.0) || !(new_index >= 0.0)) return false;

  const Real inverse_speed = 1.0 / std::sqrt(speed2);
  normal_velocity *= inverse_speed;
  std::array<Real, 3> tangential;
  Real transmitted_tangential2 = 0.0;
  for (int d = 0; d < 3; ++d) {
    tangential[d] =
        old_index * (velocity[d] * inverse_speed - normal_velocity * normal[d]);
    transmitted_tangential2 += tangential[d] * tangential[d];
  }

  const Real transmitted_normal2 = new_index * new_index - transmitted_tangential2;
  // A ray at the critical angle does not enter the new cell. Treat a roundoff-sized
  // transmitted normal component as reflection as well; otherwise a nearly tangential
  // ray can take an unbounded number of cell-face nudges along the interface.
  const Real grazing_tolerance =
      1.e-12 * std::max(old_index * old_index, new_index * new_index);
  if (transmitted_normal2 <= grazing_tolerance) {
    for (int d = 0; d < 3; ++d) {
      const Real direction =
          velocity[d] * inverse_speed - 2.0 * normal_velocity * normal[d];
      velocity[d] = pc::c * old_index * direction;
    }
    return false;
  }

  const Real transmitted_normal = std::sqrt(transmitted_normal2);
  for (int d = 0; d < 3; ++d)
    velocity[d] = pc::c * (tangential[d] + transmitted_normal * normal[d]);
  return true;
}

KOKKOS_INLINE_FUNCTION
Real ImplicitAbsorbedEnergy(const Real incident_energy, const Real tau0,
                            const Real electron_temperature,
                            const Real electron_heat_capacity, const Real cell_volume) {
  if (incident_energy <= 0.0 || tau0 <= 0.0) return 0.0;

  // The fraction absorbed along an optical depth tau0 at a fixed temperature, and the
  // fraction transmitted. Below series_max the series of 1 - exp(-tau0) through the
  // fourth order is exact to rounding (its relative error is below tau0^4 / 120, 1e-14 at
  // 1e-3), which saves the exponential, and it does not lose the digits that
  // 1 - exp(-tau0) does when tau0 is small.
  constexpr Real series_max = 1.e-3;
  Real explicit_fraction, transmission0;
  if (tau0 < series_max) {
    explicit_fraction =
        tau0 * (1.0 - 0.5 * tau0 * (1.0 - tau0 / 3.0 * (1.0 - 0.25 * tau0)));
    transmission0 = 1.0 - explicit_fraction;
  } else {
    transmission0 = std::exp(-tau0);
    explicit_fraction = 1.0 - transmission0;
  }
  if (electron_temperature <= 0.0 || electron_heat_capacity <= 0.0 || cell_volume <= 0.0)
    return incident_energy * explicit_fraction;

  const Real temperature_rise = incident_energy / (electron_heat_capacity * cell_volume);
  const Real relative_temperature_rise = temperature_rise / electron_temperature;
  if (relative_temperature_rise <= 1.e-12) return incident_energy * explicit_fraction;

  // For a small rise r in the temperature, expand the transmission to first order in r f,
  // where f is the absorbed fraction. The optical depth is tau0 (1 + r f)^(-3/2), so
  //   exp(-tau) = exp(-tau0) (1 + 3/2 r f tau0 + O((r f)^2)),
  // and f = 1 - exp(-tau) gives
  //   f = (1 - exp(-tau0)) / (1 + 3/2 r tau0 exp(-tau0)),
  // with no iteration. Its relative error is below 2e-9 for r <= 1e-4 for any tau0 (it
  // grows as r^2), and a larger rise goes through the iteration below.
  constexpr Real closed_form_max_rise = 1.e-4;
  if (relative_temperature_rise <= closed_form_max_rise) {
    return incident_energy * explicit_fraction /
           (1.0 + 1.5 * relative_temperature_rise * tau0 * transmission0);
  }

  Real lower = 0.0;
  Real upper = explicit_fraction;
  Real fraction = upper;
  for (int iteration = 0; iteration < 16; ++iteration) {
    const Real temperature_ratio = 1.0 + relative_temperature_rise * fraction;
    const Real tau = tau0 / (temperature_ratio * std::sqrt(temperature_ratio));
    const Real transmission = std::exp(-tau);
    const Real residual = fraction - 1.0 + transmission;
    if (std::abs(residual) <= 1.e-12 * (1.0 + fraction))
      return incident_energy * fraction;
    if (residual > 0.0) {
      upper = fraction;
    } else {
      lower = fraction;
    }

    const Real derivative =
        1.0 + transmission * 1.5 * tau * relative_temperature_rise / temperature_ratio;
    const Real newton_fraction = fraction - residual / derivative;
    fraction = (newton_fraction > lower && newton_fraction < upper)
                   ? newton_fraction
                   : 0.5 * (lower + upper);
  }
  return incident_energy * fraction;
}

constexpr Real fuzzy_check_nudge = 0.0;

struct PhaseArray {
  KOKKOS_FUNCTION
  PhaseArray() : t(0.0), x({0.0, 0.0, 0.0}), v({0.0, 0.0, 0.0}) {}
  KOKKOS_FUNCTION
  PhaseArray(const Real t, const Real x1, const Real x2, const Real x3, const Real x4,
             const Real x5, const Real x6)
      : t(t), x({x1, x2, x3}), v({x4, x5, x6}) {}

  KOKKOS_INLINE_FUNCTION
  Real vmag() { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

  Real t;
  std::array<Real, 3> x, v;
};

struct LaserParticle : public PhaseArray {
  KOKKOS_FUNCTION
  LaserParticle() = default;

  KOKKOS_INLINE_FUNCTION
  LaserParticle &operator=(const PhaseArray &p) {
    PhaseArray::operator=(p);
    return *this;
  }

  Real energy;
  Real lambda;
};

template <typename T>
struct CellInfo {
  using TE = parthenon::TopologicalElement;
  using ne_t = cell_variables::cell_averaged::bulk::electron_number_density;
  using nen_t = node_variables::electron_number_density;
  KOKKOS_FUNCTION
  CellInfo(T &vin, const int cb, const Real x, const Real y, const Real z, const int cdj,
           const int cdk)
      : v(vin), b(cb), dj(cdj), dk(cdk), ndim(1 + cdj + cdk) {
    // assume Dxf is constant
    auto &coords = v.GetCoordinates(b);
    auto get_index = [&](const Real x0, const Real xlo, const Real dx) {
      return static_cast<int>((x0 - xlo) / dx);
    };

    if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
      i = get_index(x, coords.template Xf<X1DIR>(0), coords.template Dxf<X1DIR>(0));
      j = ndim > 1
              ? get_index(y, coords.template Xf<X2DIR>(0), coords.template Dxf<X2DIR>(0))
              : 0;
      k = ndim > 2
              ? get_index(z, coords.template Xf<X3DIR>(0), coords.template Dxf<X3DIR>(0))
              : 0;
    } else if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      auto r = std::sqrt(x * x + y * y);
      i = get_index(r, coords.template Xf<X1DIR>(0), coords.template Dxf<X1DIR>(0));
      j = get_index(z, coords.template Xf<X2DIR>(0), coords.template Dxf<X2DIR>(0));
      k = 0;
    } else {
      PARTHENON_FAIL("Unsupported coordinate system for the laser package.");
    }

    xb = {coords.template Xf<X1DIR>(i), coords.template Xf<X1DIR>(i + 1),
          coords.template Xf<X2DIR>(j), coords.template Xf<X2DIR>(j + 1),
          coords.template Xf<X3DIR>(k), coords.template Xf<X3DIR>(k + 1)};

    dxf = {xb[1] - xb[0], xb[3] - xb[2], xb[5] - xb[4]};
    min_dx = std::min(std::min(dxf[0], dxf[1]), dxf[2]);
    inv_dx = 1.0 / dx<X1DIR>();
    inv_dy = 1.0 / dx<X2DIR>();
    inv_dz = 1.0 / dx<X3DIR>();
    vol = coords.CellVolume(k, j, i);
  }

  template <int dir>
  KOKKOS_FORCEINLINE_FUNCTION Real xlo() const {
    return xb[2 * (dir - 1)];
  }

  template <int dir>
  KOKKOS_FORCEINLINE_FUNCTION Real xhi() const {
    return xb[2 * (dir - 1) + 1];
  }

  template <int dir>
  KOKKOS_FORCEINLINE_FUNCTION Real dx() const {
    return dxf[dir - 1];
  }

  KOKKOS_FORCEINLINE_FUNCTION
  Real min_size() const { return min_dx; }

  KOKKOS_FORCEINLINE_FUNCTION
  Real volume() const { return vol; }

  KOKKOS_FORCEINLINE_FUNCTION
  Real ne_node(const int kk, const int jj, const int ii) const {
    return v(b, TE::NN, nen_t(), k + kk * dk, j + jj * dj, i + ii);
  }

  KOKKOS_FORCEINLINE_FUNCTION
  Real ne() const { return v(b, ne_t(), k, j, i); }

  // The largest nodal density of the cell. The interpolated density is a weighted
  // average of the nodal ones, with weights that are not negative and sum to one, so
  // nowhere in the cell does it exceed this.
  KOKKOS_INLINE_FUNCTION
  Real max_node_ne() const {
    Real nmax = ne_node(0, 0, 0);
    for (int kk = 0; kk <= (ndim > 2); kk++)
      for (int jj = 0; jj <= (ndim > 1); jj++)
        for (int ii = 0; ii <= 1; ii++)
          nmax = std::max(nmax, ne_node(kk, jj, ii));
    return nmax;
  }

  KOKKOS_INLINE_FUNCTION
  Real ne(const Real x, const Real y, const Real z) const {
    const auto xc = cart_to_coord(x, y, z);
    Real wxb = (xc[0] - xlo<X1DIR>()) * inv_dx;
    wxb = std::max(0.0, std::min(wxb, 1.0));
    Real wyb = (ndim > 1) * (xc[1] - xlo<X2DIR>()) * inv_dy;
    wyb = std::max(0.0, std::min(wyb, 1.0));
    Real wzb = (ndim > 2) * (xc[2] - xlo<X3DIR>()) * inv_dz;
    wzb = std::max(0.0, std::min(wzb, 1.0));

    Real val = 0.0;
    for (int kk = 0; kk <= (ndim > 2); kk++) {
      const Real wz = (1 - kk) * (1.0 - wzb) + kk * wzb;
      for (int jj = 0; jj <= (ndim > 1); jj++) {
        const Real wy = (1 - jj) * (1.0 - wyb) + jj * wyb;
        for (int ii = 0; ii <= 1; ii++) {
          const Real wx = (1 - ii) * (1.0 - wxb) + ii * wxb;
          val += wz * wy * wx * ne_node(kk, jj, ii);
        }
      }
    }

    return val;
  }

  // The gradient with respect to the mesh coordinates, for a problem of N dimensions, at
  // the position with the weights wxb, wyb and wzb of the upper node along each
  // direction. The weights of the two nodes along a direction and their derivatives are
  // tabulated, and the gradient along a direction uses the derivatives of the weights
  // along it and the weights themselves along the others. Every node is read once for all
  // of them. N is a template parameter so that the loops, which are short, unroll.
  template <int N>
  KOKKOS_INLINE_FUNCTION std::array<Real, 3> grad_ne_nodes(const Real wxb, const Real wyb,
                                                           const Real wzb) const {
    const Real w[3][2] = {{1.0 - wxb, wxb}, {1.0 - wyb, wyb}, {1.0 - wzb, wzb}};
    const Real dw[3][2] = {{-inv_dx, inv_dx}, {-inv_dy, inv_dy}, {-inv_dz, inv_dz}};
    std::array<Real, 3> gne{0.0, 0.0, 0.0};
    for (int kk = 0; kk <= (N > 2); kk++) {
      for (int jj = 0; jj <= (N > 1); jj++) {
        for (int ii = 0; ii <= 1; ii++) {
          const int node_index[3] = {ii, jj, kk};
          const Real node = ne_node(kk, jj, ii);
          for (int d = 0; d < N; d++) {
            // the product runs from the last direction to the first
            Real weight = 1.0;
            for (int e = N - 1; e >= 0; e--)
              weight *= (e == d ? dw[e][node_index[e]] : w[e][node_index[e]]);
            gne[d] += weight * node;
          }
        }
      }
    }
    return gne;
  }

  KOKKOS_INLINE_FUNCTION
  std::array<Real, 3> grad_ne(const Real x, const Real y, const Real z) const {
    const auto xc = cart_to_coord(x, y, z);
    Real wxb = (xc[0] - xlo<X1DIR>()) * inv_dx;
    Real wyb = (ndim > 1) * (xc[1] - xlo<X2DIR>()) * inv_dy;
    Real wzb = (ndim > 2) * (xc[2] - xlo<X3DIR>()) * inv_dz;
    std::array<Real, 3> gne = ndim == 1   ? grad_ne_nodes<1>(wxb, wyb, wzb)
                              : ndim == 2 ? grad_ne_nodes<2>(wxb, wyb, wzb)
                                          : grad_ne_nodes<3>(wxb, wyb, wzb);

    if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      // we have {dn/dr, dn/dz, and dn/phi} from above, but we want
      // {dn/dx, dn/dy, dn/dz}, so transform
      gne[2] = gne[1];
      const Real inv_r = xc[0] > 0.0 ? 1.0 / xc[0] : 0.0;
      const Real gnr = gne[0];
      gne[0] = gnr * x * inv_r;
      gne[1] = gnr * y * inv_r;
    }
    return gne;
  }

  KOKKOS_INLINE_FUNCTION
  static std::array<Real, 3> cart_to_coord(const Real x, const Real y, const Real z) {
    if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      return {std::sqrt(x * x + y * y), z, 0.0};
    }
    return {x, y, z};
  }

  int b, i, j, k;
  std::array<Real, 6> xb;
  std::array<Real, 3> dxf;
  Real min_dx, inv_dx, inv_dy, inv_dz, vol;
  const int dj, dk, ndim;
  T &v;
};

template <typename T>
class ParticlePusher {
 public:
  KOKKOS_FUNCTION
  ParticlePusher(LaserParticle &lpin, T &ci, const bool enable_refraction = true)
      : lp(lpin), c(ci), enable_refraction(enable_refraction) {
    using pc = parthenon::constants::PhysicalConstants<parthenon::constants::CGS>;
    accel_coeff = lp.lambda * lp.lambda * pc::qe * pc::qe / (2.0 * M_PI * pc::me);
  }

  KOKKOS_INLINE_FUNCTION
  std::pair<Real, Real> step_to_boundary(const Real tstop) {
    if (!enable_refraction) {
      const Real speed = lp.vmag();
      const Real h = std::min(get_rk1_h(lp), tstop - lp.t);
      PARTHENON_REQUIRE(
          std::isfinite(h) && h >= 0.0,
          "Ballistic laser particle produced an invalid face-crossing time.");
      lp.t += h;
      for (int d = 0; d < 3; ++d)
        lp.x[d] += h * lp.v[d];
      return {h * speed, speed};
    }

    // use velocity verlet to integrate the particle to the next boundary
    Real dtmax = tstop - lp.t;
    // get initial accleration and velocity magnitude
    auto accel = c.grad_ne(lp.x[0], lp.x[1], lp.x[2]);
    for (int i = 0; i < 3; i++)
      accel[i] = enable_refraction ? -accel_coeff * accel[i] : 0.0;
    auto vmag0 = lp.vmag();

    // compute step size to put particle close to boundary
    auto [h, converged] = get_converged_h(lp, accel, 5);
    const Real h_accel = get_acceleration_limited_h(accel);
    if (!converged || h > h_accel) {
      h = get_safe_h(lp, h, h_accel);
      converged = false;
    }
    if (h > dtmax) {
      h = dtmax;
      converged = false;
    }
    const Real h_critical = critical_surface_time(accel, h);
    if (h_critical <= h) {
      h = h_critical;
      critical_event = true;
      converged = false;
    }
    lp.t += h;
    for (int i = 0; i < 3; i++) {
      // kick
      lp.v[i] += 0.5 * h * accel[i];
      // drift
      lp.x[i] += h * lp.v[i];
    }
    // get new acceleration
    accel = c.grad_ne(lp.x[0], lp.x[1], lp.x[2]);
    for (int i = 0; i < 3; i++) {
      accel[i] = enable_refraction ? -accel_coeff * accel[i] : 0.0;
      // kick
      lp.v[i] += 0.5 * h * accel[i];
    }
    auto vmag1 = lp.vmag();
    auto speed = 0.5 * (vmag0 + vmag1);
    Real path = h * speed;

    // A converged Verlet step should be close enough to the face that a first-order
    // correction safely finishes the crossing. An unconverged step may already have
    // passed a face, in which case the computed correction can be negative.
    if (converged) {
      constexpr Real backward_correction_tol = 1.e-3;
      const Real h_rk1 = get_rk1_h(lp);
      if (std::isfinite(h_rk1) && h_rk1 >= -backward_correction_tol * h && h_rk1 <= h) {
        path += rk1(lp, accel, vmag1, h_rk1);
      }
    }

    PARTHENON_REQUIRE(std::isfinite(path) && path >= 0.0,
                      "Laser particle produced an invalid path length.");

    return {path, speed};
  }

  KOKKOS_INLINE_FUNCTION
  bool reached_critical_surface() const { return critical_event; }

  KOKKOS_INLINE_FUNCTION
  bool move_to_higher_density_cell() {
    auto direction = c.grad_ne(lp.x[0], lp.x[1], lp.x[2]);
    Real magnitude2 = 0.0;
    for (int d = 0; d < 3; d++)
      magnitude2 += direction[d] * direction[d];
    if (!(magnitude2 > 0.0 && std::isfinite(magnitude2))) return false;

    const Real inv_magnitude = 1.0 / std::sqrt(magnitude2);
    for (int d = 0; d < 3; d++)
      lp.v[d] = direction[d] * inv_magnitude;
    return move_to_next_cell();
  }

  KOKKOS_INLINE_FUNCTION
  bool move_to_next_cell() {
    const Real h = get_rk1_h(lp);
    if (!(h > 0.0 && std::isfinite(h))) return false;
    for (int d = 0; d < 3; d++)
      lp.x[d] += h * lp.v[d];
    return true;
  }

 private:
  LaserParticle &lp;
  T &c;
  Real accel_coeff;
  const bool enable_refraction;
  bool critical_event = false;

  template <typename Array_t>
  KOKKOS_INLINE_FUNCTION Real density_during_drift(const Array_t &accel,
                                                   const Real h) const {
    std::array<Real, 3> trial;
    for (int d = 0; d < 3; d++)
      trial[d] = lp.x[d] + h * lp.v[d] + 0.5 * h * h * accel[d];
    return c.ne(trial[0], trial[1], trial[2]);
  }

  template <typename Array_t>
  KOKKOS_INLINE_FUNCTION Real critical_surface_time(const Array_t &accel,
                                                    const Real h) const {
    constexpr Real critical_margin = 1.e-10;
    constexpr int root_iterations = 32;
    const Real target = (1.0 - critical_margin) * ne_crit(lp.lambda);
    // A cell that does not reach the target anywhere has no critical surface in it
    if constexpr (requires { c.max_node_ne(); }) {
      if (c.max_node_ne() < target) return std::numeric_limits<Real>::max();
    }
    if (c.ne(lp.x[0], lp.x[1], lp.x[2]) >= target) return 0.0;

    Real search_end = h;
    Real v_dot_a = 0.0;
    Real a2 = 0.0;
    for (int d = 0; d < 3; d++) {
      v_dot_a += lp.v[d] * accel[d];
      a2 += accel[d] * accel[d];
    }
    if (v_dot_a < 0.0 && a2 > 0.0) {
      const Real turn_time = -v_dot_a / a2;
      if (turn_time < search_end) search_end = turn_time;
    }
    if (density_during_drift(accel, search_end) < target)
      return std::numeric_limits<Real>::max();

    Real hlo = 0.0;
    Real hhi = search_end;
    for (int iter = 0; iter < root_iterations; iter++) {
      const Real hmid = 0.5 * (hlo + hhi);
      if (density_during_drift(accel, hmid) < target)
        hlo = hmid;
      else
        hhi = hmid;
    }
    return hhi;
  }

  template <typename Array_t>
  KOKKOS_INLINE_FUNCTION Real get_acceleration_limited_h(const Array_t &accel) const {
    Real min_dx = c.xb[1] - c.xb[0];
    if (c.ndim > 1) min_dx = std::min(min_dx, c.xb[3] - c.xb[2]);
    if (c.ndim > 2) min_dx = std::min(min_dx, c.xb[5] - c.xb[4]);

    const Real amag =
        std::sqrt(accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]);
    return amag > 0.0 ? std::sqrt(0.25 * min_dx / amag)
                      : std::numeric_limits<Real>::max();
  }

  KOKKOS_INLINE_FUNCTION Real get_safe_h(LaserParticle &p, const Real h_guess,
                                         const Real h_accel) const {
    const Real h_ballistic = get_rk1_h(p);
    Real h = std::min(0.25 * h_ballistic, h_accel);
    if (!(std::isfinite(h) && h > 0.0)) h = 0.25 * h_guess;
    PARTHENON_REQUIRE(std::isfinite(h) && h > 0.0,
                      "Unable to find a positive laser particle substep.");
    return h;
  }

  KOKKOS_INLINE_FUNCTION
  Real radial_face_time(const LaserParticle &p, const Real vx, const Real vy) const {
    const Real aq = vx * vx + vy * vy;
    if (aq == 0.0) return std::numeric_limits<Real>::max();
    const Real bq = p.x[0] * vx + p.x[1] * vy;
    const Real r2 = p.x[0] * p.x[0] + p.x[1] * p.x[1];
    if (c.xb[0] > 0.0 && bq < 0.0) {
      const Real h = RayTrace::radial_in(aq, bq, r2, c.xb[0]);
      if (h < std::numeric_limits<Real>::max()) return h;
    }
    return RayTrace::radial_out(aq, bq, r2, c.xb[1]);
  }

  KOKKOS_INLINE_FUNCTION
  Real get_rk1_h(LaserParticle &p) const {
    Real hmin = std::numeric_limits<Real>::max();
    if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
      for (int i = 0; i < c.ndim; i++) {
        Real h = (c.xb[2 * i + (p.v[i] > 0)] - p.x[i]) / p.v[i];
        h = (p.v[i] == 0.0 ? std::numeric_limits<Real>::max() : h);
        hmin = std::min(h, hmin);
      }
    } else if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      hmin = std::min(radial_face_time(p, p.v[0], p.v[1]), hmin);
      Real h = (c.xb[2 + (p.v[2] > 0)] - p.x[2]) / p.v[2];
      h = p.v[2] == 0.0 ? std::numeric_limits<Real>::max() : h;
      hmin = std::min(h, hmin);
    } else {
      PARTHENON_FAIL("Unsupported coordinate system in lasers.");
    }
    return hmin;
  }

  // The time to the face along the straight line, as get_rk1_h gives it, and the relative
  // change of that time when the velocity is changed by half the acceleration over it:
  //   slope = 1/2 h0 (grad f . a) / (grad f . v),
  // where f = 0 is the face that the line reaches first and the gradient is taken where
  // it does. To first order, the time to the face along a path that accelerates is then
  // h0 / (1 + slope).
  template <typename Array_t>
  KOKKOS_INLINE_FUNCTION Real get_rk1_h_and_slope(LaserParticle &p, const Array_t &accel,
                                                  Real &slope) const {
    constexpr Real big = std::numeric_limits<Real>::max();
    Real hmin = big;
    slope = 0.0;
    if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
      for (int i = 0; i < c.ndim; i++) {
        Real h = (c.xb[2 * i + (p.v[i] > 0)] - p.x[i]) / p.v[i];
        h = (p.v[i] == 0.0 ? big : h);
        if (h < hmin) {
          hmin = h;
          slope = 0.5 * h * accel[i] / p.v[i];
        }
      }
    } else if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      const Real hr = radial_face_time(p, p.v[0], p.v[1]);
      Real hz = (c.xb[2 + (p.v[2] > 0)] - p.x[2]) / p.v[2];
      hz = p.v[2] == 0.0 ? big : hz;
      if (hr < hz) {
        hmin = hr;
        // the face is a cylinder, whose normal is the position at which it is reached
        const Real xe = p.x[0] + hr * p.v[0];
        const Real ye = p.x[1] + hr * p.v[1];
        const Real gv = xe * p.v[0] + ye * p.v[1];
        slope = gv != 0.0 ? 0.5 * hr * (xe * accel[0] + ye * accel[1]) / gv : 0.0;
      } else {
        hmin = hz;
        slope = hz < big ? 0.5 * hz * accel[2] / p.v[2] : 0.0;
      }
    } else {
      PARTHENON_FAIL("Unsupported coordinate system in lasers.");
    }
    return hmin;
  }

  template <typename Array_t>
  KOKKOS_INLINE_FUNCTION std::pair<Real, bool>
  get_converged_h(LaserParticle &p, Array_t &accel, const int max_iter) {
    // This is a relative tolerance parameter on step size convergence.
    // Results don't seem sensitive to this as long as it's "small" but
    // this function gets expensive when it gets too small.  1.e-3 seems
    // like a reasonable compromise in practice and I doubt we'll ever
    // need to think about this number again.
    constexpr Real h_tol = 1.e-3;
    // This tolerance allows us to skip the iteration altogether when
    // the acceleration is "small".  This corresponds to a 1% change in
    // velocity over the step, which again seems a reasonable compromise
    // and like above we'll likely never need to revisit this number.
    constexpr Real a_tol = 1.e-2;
    Real hnew = std::numeric_limits<Real>::max();
    Real dh = std::numeric_limits<Real>::max();
    int iter = 0;
    // simple estimate of step size
    Real slope;
    const Real h0 = get_rk1_h_and_slope(p, accel, slope);
    Real hk = h0;
    // only iterate if no velocity component will change appreciably
    Real max_a = 0.0;
    if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      const Real ar = std::sqrt(accel[0] * accel[0] + accel[1] * accel[1]);
      const Real vr = std::sqrt(p.v[0] * p.v[0] + p.v[1] * p.v[1]);
      max_a = ar > 0.0
                  ? (vr > 0.0 ? std::abs(hk * ar / vr) : std::numeric_limits<Real>::max())
                  : 0.0;
      if (c.ndim > 1 && accel[2] != 0.0) {
        const Real az_change = p.v[2] != 0.0 ? std::abs(hk * accel[2] / p.v[2])
                                             : std::numeric_limits<Real>::max();
        max_a = std::max(max_a, az_change);
      }
    } else {
      for (int i = 0; i < c.ndim; i++) {
        if (accel[i] == 0.0) continue;
        const Real component_change = p.v[i] != 0.0 ? std::abs(hk * accel[i] / p.v[i])
                                                    : std::numeric_limits<Real>::max();
        max_a = std::max(max_a, component_change);
      }
    }
    if (max_a < a_tol) return {hk, true};
    // Start the iteration from the first-order estimate of where it ends, which is mostly
    // close enough for one pass of it to agree with its input. Where the acceleration
    // changes the time by too much for that to be a good estimate, start from the
    // straight line.
    if (std::abs(slope) < 0.5) hk = h0 / (1.0 + slope);
    // now iterate using a simple fixed point
    // hnew = dx / (v + 0.5 hold a)
    do {
      hnew = std::numeric_limits<Real>::max();
      if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
        for (int i = 0; i < c.ndim; i++) {
          const Real vs = p.v[i] + 0.5 * hk * accel[i];
          Real h = (c.xb[2 * i + (vs > 0)] - p.x[i]) / vs;
          h = (vs == 0.0 ? std::numeric_limits<Real>::max() : h);
          hnew = std::min(h, hnew);
        }
      } else if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
        const Real vsx = p.v[0] + 0.5 * hk * accel[0];
        const Real vsy = p.v[1] + 0.5 * hk * accel[1];
        hnew = std::min(hnew, radial_face_time(p, vsx, vsy));
        const Real vsz = p.v[2] + 0.5 * hk * accel[2];
        Real h = (c.xb[2 + (vsz > 0)] - p.x[2]) / vsz;
        hnew = std::min(hnew, (vsz == 0 ? std::numeric_limits<Real>::max() : h));
      } else {
        PARTHENON_FAIL("Unsupported coordinate system in lasers.");
      }
      dh = std::abs(hnew - hk) / hk;
      hk = hnew;
      iter++;
    } while (iter < max_iter && dh > h_tol);
    return {hnew, dh <= h_tol};
  }

  template <typename Array_t>
  KOKKOS_INLINE_FUNCTION Real rk1(LaserParticle &p, Array_t &accel, const Real vmag,
                                  const Real h) {
    Real path_length = vmag * h;
    p.t += h;
    for (int i = 0; i < 3; i++) {
      p.x[i] += h * p.v[i];
      p.v[i] += h * accel[i];
    }
    return path_length;
  }
};

template <typename VAR>
KOKKOS_INLINE_FUNCTION Real cell_to_node_4thorder(const VAR &field, const int k,
                                                  const int j, const int i, const int dk,
                                                  const int dj) {
  // BEWARE: this is an unlimited 4th-order interpolant, which can behave badly
  static constexpr std::array<Real, 4> wgts{343.0 / 1728.0, -49.0 / 1728.0, 7.0 / 1728.0,
                                            -1.0 / 1728.0};
  static constexpr std::array<int, 4> off_map{1, 0, 0, 1};
  Real node_val = 0.0;
  for (int kk = -2; kk < 2; kk++) {
    const int koff = off_map[kk + 2];
    for (int jj = -2; jj < 2; jj++) {
      const int joff = off_map[jj + 2];
      for (int ii = -2; ii < 2; ii++) {
        const int off = koff + joff + off_map[ii + 2];
        node_val += wgts[off] * field(k + kk * dk, j + jj * dj, i + ii);
      }
    }
  }
  return std::max(node_val, 0.0);
}

template <typename VAR>
KOKKOS_INLINE_FUNCTION Real cell_to_node_2ndorder(const VAR &field, const int k,
                                                  const int j, const int i, const int dk,
                                                  const int dj) {
  Real node_val = 0.0;
  int cnt = 0;
  for (int kk = -1 * dk; kk <= 0; kk++) {
    for (int jj = -1 * dj; jj <= 0; jj++) {
      for (int ii = -1; ii <= 0; ii++) {
        node_val += field(k + kk, j + jj, i + ii);
        cnt++;
      }
    }
  }
  return node_val / cnt;
}

template <int order>
TaskStatus SetElectronsImpl(MeshData<Real> *md) {
  using pc = parthenon::constants::PhysicalConstants<parthenon::constants::CGS>;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  using TE = parthenon::TopologicalElement;
  using ne_t = ccbulk::electron_number_density;
  using node_ne_t = node_variables::electron_number_density;

  auto pm = md->GetMeshPointer();
  auto resolved_pkgs = pm->resolved_packages.get();
  static auto desc =
      parthenon::MakePackDescriptor<ne_t, node_ne_t, ccmat::rho>(resolved_pkgs);
  auto v = riot::GetPack(desc, md);

  int dj = pm->ndim > 1 ? 1 : 0;
  int dk = pm->ndim > 2 ? 1 : 0;

  // The source and destination have different memory layouts: cell-centered arrays
  // have one fewer element in each active direction than node-centered arrays. Use
  // logical-coordinate indexing so each view applies its own topology and strides.
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::NN);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto dkl = dk;
        const auto djl = dj;

        auto nodal_ne = RiotLoop::make_var_view(idx_range, v, TE::NN, node_ne_t());
        auto cell_ne = RiotLoop::make_var_view(idx_range, v, TE::CC, ne_t());
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          if constexpr (order == 2) {
            nodal_ne(k, j, i) = cell_to_node_2ndorder(cell_ne, k, j, i, dkl, djl);
          } else if constexpr (order == 4) {
            nodal_ne(k, j, i) = cell_to_node_4thorder(cell_ne, k, j, i, dkl, djl);
          }
        });
      });

  return TaskStatus::complete;
}

std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin);
TaskCollection LaserUpdateTasks(Mesh *pmesh, const Real t0, const Real dt);
TaskCollection LaserDepositionTasks(Mesh *pm, const Real dt);
TaskStatus InitializeLaserSweep(MeshData<Real> *md, MeshData<Real> *md_dudt,
                                const Real t0, const Real dt);
TaskStatus Update(MeshData<Real> *md, MeshData<Real> *md_dudt, const Real t0,
                  const Real dt); //, AllReduce<int> &num_active);
TaskStatus SetElectrons(MeshData<Real> *md);
TaskStatus SetElectronHeatCapacity(MeshData<Real> *md);
TaskStatus UpdateMatEnergy(MeshData<Real> *md, const Real dt);
bool CheckDt(Mesh *pm, Real *dt);
void RescaleSources(Mesh *pm, const Real t0, const Real dt_trial, const Real dt_used);
Real EstimateTimestepMesh(MeshData<Real> *md);

} // namespace Laser

#endif // LASER_LASER_HPP_
