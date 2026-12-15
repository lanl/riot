//========================================================================================
// (C) (or copyright) 2026-2026. Triad National Security, LLC. All rights reserved.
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

#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "laser/laser.hpp"
#include "laser/laser_props.hpp"

using Catch::Approx;
using parthenon::Real;

namespace {

Laser::LaserEnergy MakeLaserEnergy(std::vector<Real> power) {
  std::vector<Real> time{0.0, 1.0, 2.0};
  return Laser::LaserEnergy(time, power);
}

} // namespace

TEST_CASE("Laser source rescaling preserves integrated pulse energy") {
  const Real time = 0.0;
  const Real dt_trial = 2.0e-9;
  const Real dt_used = 0.25e-9;

  std::vector<Laser::LaserEnergy> lasers;
  lasers.emplace_back(MakeLaserEnergy({0.0, 1.0, 2.0}));

  Real trial_energy = 0.0;
  Real used_energy = 0.0;
  for (const auto &laser : lasers) {
    trial_energy += laser.GetEnergy(time, time + dt_trial);
    used_energy += laser.GetEnergy(time, time + dt_used);
  }

  const Real scale = Laser::SourceRescaleFactor(lasers, time, dt_trial, dt_used);
  const Real applied_energy = scale * trial_energy / dt_trial * dt_used;
  REQUIRE(scale == Approx(0.125));
  REQUIRE(applied_energy == Approx(used_energy));
}

TEST_CASE("Laser source rescaling is unity without timestep reduction") {
  std::vector<Laser::LaserEnergy> lasers;
  lasers.emplace_back(MakeLaserEnergy({1.0, 1.0, 1.0}));
  const Real scale = Laser::SourceRescaleFactor(lasers, 0.0, 0.5e-9, 0.5e-9);
  REQUIRE(scale == Approx(1.0));
}

TEST_CASE("Laser energy interpolation accounts for a nonzero start time") {
  std::vector<Real> shifted_time{2.0, 3.0, 4.0};
  std::vector<Real> shifted_power{1.0, 1.0, 1.0};
  Laser::LaserEnergy shifted(shifted_time, shifted_power);

  std::vector<Real> zero_time{0.0, 1.0, 2.0};
  std::vector<Real> zero_power{1.0, 1.0, 1.0};
  Laser::LaserEnergy zero(zero_time, zero_power);

  const Real shifted_energy = shifted.GetEnergy(2.25e-9, 2.75e-9);
  const Real zero_energy = zero.GetEnergy(0.25e-9, 0.75e-9);
  REQUIRE(shifted_energy == Approx(zero_energy));
}

TEST_CASE("Laser energy exactly integrates a short interval on a linear ramp") {
  std::vector<Real> time{0.0, 1.0};
  std::vector<Real> power{0.0, 1.0e12};
  Laser::LaserEnergy laser(time, power);

  const Real duration = 1.0e-14;
  const Real expected_energy = 0.5 * 1.0e28 * duration * duration;
  REQUIRE(laser.GetEnergy(0.0, duration) == Approx(expected_energy));
}

TEST_CASE("Laser energy integrates across power table knots") {
  std::vector<Real> time{0.0, 1.0, 3.0};
  std::vector<Real> power{1.0, 3.0, 2.0};
  Laser::LaserEnergy laser(time, power);

  REQUIRE(laser.GetEnergy(-1.0e-9, 4.0e-9) == Approx(0.07));
  REQUIRE(laser.GetEnergy(0.5e-9, 2.0e-9) == Approx(0.04));
  REQUIRE(laser.GetEnergy(-1.0e-9, 0.0) == Approx(0.0));
  REQUIRE(laser.GetEnergy(3.0e-9, 4.0e-9) == Approx(0.0).margin(1.0e-15));
}

TEST_CASE("Implicit laser absorption accounts for local electron heating") {
  const Real incident_energy = 10.0;
  const Real tau0 = 1.0;
  const Real electron_temperature = 2.0;
  const Real electron_heat_capacity = 1.0;
  const Real cell_volume = 1.0;

  const Real absorbed = Laser::ImplicitAbsorbedEnergy(
      incident_energy, tau0, electron_temperature, electron_heat_capacity, cell_volume);
  const Real final_temperature =
      electron_temperature + absorbed / (electron_heat_capacity * cell_volume);
  const Real expected =
      incident_energy *
      (1.0 - std::exp(-tau0 * std::pow(electron_temperature / final_temperature, 1.5)));

  CHECK(absorbed == Approx(expected).epsilon(1.0e-10));
  CHECK(absorbed < incident_energy * (1.0 - std::exp(-tau0)));
}

TEST_CASE("Implicit laser absorption approaches frozen-temperature absorption") {
  const Real incident_energy = 3.0;
  const Real tau0 = 0.4;
  const Real absorbed =
      Laser::ImplicitAbsorbedEnergy(incident_energy, tau0, 100.0, 1.0e20, 1.0);

  CHECK(absorbed == Approx(incident_energy * (1.0 - std::exp(-tau0))));
}

TEST_CASE("Implicit laser absorption solves its equation for a small temperature rise") {
  // The absorbed energy has to satisfy
  //   absorbed = E (1 - exp(-tau0 (T / (T + absorbed / (C V)))^(3/2))).
  // A small rise is solved in closed form, so check the residual across the range of
  // optical depths and rises.
  const Real incident_energy = 7.0;
  const Real electron_temperature = 3.0;
  const Real cell_volume = 1.0;
  for (const Real tau0 : {1.0e-12, 1.0e-8, 1.0e-3, 0.1, 1.0, 3.0, 10.0, 40.0}) {
    for (const Real rise : {1.0e-10, 1.0e-6, 1.0e-5, 1.0e-4, 1.1e-4, 1.0e-3}) {
      // rise = E / (C V T)
      const Real heat_capacity = incident_energy / (rise * electron_temperature);
      const Real absorbed = Laser::ImplicitAbsorbedEnergy(
          incident_energy, tau0, electron_temperature, heat_capacity, cell_volume);
      const Real final_temperature =
          electron_temperature + absorbed / (heat_capacity * cell_volume);
      // expm1 keeps the accuracy for a small optical depth
      const Real residual =
          -incident_energy *
          std::expm1(-tau0 * std::pow(electron_temperature / final_temperature, 1.5));
      INFO("tau0 = " << tau0 << ", rise = " << rise);
      CHECK(absorbed == Approx(residual).epsilon(1.0e-8));
    }
  }
}

TEST_CASE("Implicit laser absorption at a frozen temperature is accurate for any optical "
          "depth") {
  const Real incident_energy = 5.0;
  // the optical depths on both sides of the point at which the series takes over
  for (const Real tau0 : {1.0e-12, 1.0e-9, 1.0e-6, 1.0e-4, 5.0e-4, 9.99e-4, 1.0e-3,
                          1.001e-3, 2.0e-3, 1.0e-2, 0.5}) {
    const Real absorbed =
        Laser::ImplicitAbsorbedEnergy(incident_energy, tau0, 100.0, 1.0e30, 1.0);
    INFO("tau0 = " << tau0);
    CHECK(absorbed == Approx(-incident_energy * std::expm1(-tau0)).epsilon(1.0e-12));
  }
}
