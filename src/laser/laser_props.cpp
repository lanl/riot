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

#include "laser_props.hpp"

#include <algorithm>

namespace Laser {

//
// LaserEnergy members
//
LaserEnergy::LaserEnergy(const std::vector<Real> &input_time,
                         const std::vector<Real> &input_power)
    : initialized(true), time(input_time.size()), power(input_power.size()),
      cumulative_energy(input_time.size(), 0.0) {
  PARTHENON_REQUIRE(input_time.size() == input_power.size(),
                    "Laser time and power must be the same size.");
  PARTHENON_REQUIRE(input_time.size() > 1,
                    "Laser time and power must have at least two values.");

  for (int i = 0; i < input_time.size(); ++i) {
    time[i] = input_time[i] * 1.0e-9;
    power[i] = input_power[i] * 1.0e7;
    if (i > 0) {
      PARTHENON_REQUIRE(time[i] > time[i - 1],
                        "Laser times must be strictly increasing.");
      cumulative_energy[i] = cumulative_energy[i - 1] +
                             0.5 * (time[i] - time[i - 1]) * (power[i - 1] + power[i]);
    }
  }
}

Real LaserEnergy::CumulativeEnergy(const Real t) const {
  if (t <= time.front()) return 0.0;
  if (t >= time.back()) return cumulative_energy.back();

  const auto upper = std::upper_bound(time.begin(), time.end(), t);
  const int i = std::distance(time.begin(), upper) - 1;
  const Real interval = time[i + 1] - time[i];
  const Real elapsed = t - time[i];
  const Real power_slope = (power[i + 1] - power[i]) / interval;
  return cumulative_energy[i] + power[i] * elapsed +
         0.5 * power_slope * elapsed * elapsed;
}

Real LaserEnergy::GetEnergy(const Real tlo, const Real thi) const {
  PARTHENON_REQUIRE(thi >= tlo, "Laser energy interval must have nonnegative length.");
  return CumulativeEnergy(thi) - CumulativeEnergy(tlo);
}

Real SourceRescaleFactor(const std::vector<LaserEnergy> &lasers, const Real t0,
                         const Real dt_trial, const Real dt_used) {
  PARTHENON_REQUIRE(dt_trial > 0.0 && dt_used > 0.0,
                    "Laser timesteps must be positive when rescaling sources.");
  Real trial_energy = 0.0;
  Real used_energy = 0.0;
  for (const auto &laser : lasers) {
    trial_energy += laser.GetEnergy(t0, t0 + dt_trial);
    used_energy += laser.GetEnergy(t0, t0 + dt_used);
  }
  if (trial_energy <= 0.0) return 1.0;
  return used_energy / trial_energy * dt_trial / dt_used;
}

//
// LaserProfile
//
LaserProfile::LaserProfile(ParameterInput *pin, const std::string &name) {
  auto dist = pin->GetString(name, "distribution");
  smajor = pin->GetReal(name, "power_semi_major_axis");
  sminor = pin->GetReal(name, "power_semi_minor_axis");
  if (dist == "flat") {
    profile = ProfileType::flat;
    total = M_PI * smajor * sminor;
    rmax = 1.0;
  } else if (dist == "super") {
    profile = ProfileType::super_gaussian;
    gorder = pin->GetReal(name, "power_super_exp");
    total = Integrate(0.0, 5.0);
    rmax = SampleWidth(
        pin->GetOrAddReal(name, "power_sample_frac", 0.999,
                          "Minimum fraction of power included in sampled beam profile"));
  } else {
    PARTHENON_FAIL("Invalid profile type for laser " + name);
  }
}

Real LaserProfile::Integrate(const Real r0, const Real r1) {
  Real integral = 0.0;
  if (profile == ProfileType::flat) {
    Real rmax = std::min(r1, 1.0);
    Real rmin = std::min(r0, 1.0);
    integral = M_PI * (r1 * r1 - r0 * r0) * smajor * sminor;
  } else if (profile == ProfileType::super_gaussian) {
    auto integrand = [&](const Real x) { return x * super_gaussian(x); };
    integral = 2 * M_PI * smajor * sminor * quad(integrand, r0, r1);
  }
  return integral;
}

Real LaserProfile::SampleWidth(const Real frac) {
  // return the half width necessary to sample "frac" fraction of total
  if (profile == ProfileType::flat) {
    return 1.0;
  } else if (profile == ProfileType::super_gaussian) {
    Real a = 0.1;
    Real b = 5.0;
    Real fa = NormalizedIntegral(0.0, a) - frac;
    Real fb = NormalizedIntegral(0.0, b) - frac;
    PARTHENON_REQUIRE_THROWS(fa * fb < 0, "SampleWidth calculation failed\n");
    while (b - a > 1.e-5) {
      Real c = 0.5 * (a + b);
      Real fc = NormalizedIntegral(0.0, c) - frac;
      if (fa * fc <= 0.0) {
        b = c;
        fb = fc;
      } else {
        a = c;
        fa = fc;
      }
    }
    return b;
  }
  return 0.0;
}

//
// LaserGrid
//
LaserGrid::LaserGrid(ParameterInput *pin, const std::string &name) : lp(pin, name) {
  auto [ga, gb] = lp.Axes();
  auto type = pin->GetString(name, "grid_type");
  if (type == "equal_area") {
    auto nr = pin->GetInteger(name, "nr");
    auto ntarget = pin->GetInteger(name, "ntarget");
    int nth = int((1.0 * ntarget) / nr);
    // total area of ellipse defined by {grid_a, grid_b} semi axes
    Real total_area = M_PI * ga * gb;
    // target area of each sample
    Real area0 = total_area / ntarget;
    Real rscale = lp.Scale();
    Real dr = rscale / nr;
    for (int ir = 0; ir < nr; ir++) {
      Real r = (ir + 0.5) * dr;
      Real r0 = ir * dr;
      Real r1 = r0 + dr;
      Real ring_area = M_PI * (r1 * r1 - r0 * r0) * ga * gb / (rscale * rscale);
      // int nth = ring_area / total_area * ntarget;
      Real dth = 2.0 * M_PI / nth;
      for (int it = 0; it < nth; it++) {
        rgrid.push_back(r);
        thgrid.push_back((it + 0.5) * dth);
        wgt.push_back(lp.NormalizedIntegral(r0, r1) / nth);
      }
    }
  } else {
    PARTHENON_FAIL("Invalid grid_type specified for laser " + name);
  }
  // make sure weights sum to one so all the power in the beam is captured
  Real wgt_sum = 0.0;
  for (auto &w : wgt)
    wgt_sum += w;
  for (auto &w : wgt)
    w /= wgt_sum;
}

} // namespace Laser
