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

// Unit tests for the electron transport coefficients in
// src/generalized_ohm/transport_coefficients.hpp: the plasma parameters against the NRL
// Plasma Formulary, the Davies et al. (2021) resistivity fits against values from
// gol_anisotropy.py and their limits, and the diffusivity scale against the Spitzer
// model of the generalized Ohm's law package.

#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <parthenon/package.hpp>

#include "generalized_ohm/resistivity_model.hpp"
#include "generalized_ohm/transport_coefficients.hpp"

using Catch::Approx;
using parthenon::Real;
namespace tc = GeneralizedOhm::Transport;

namespace {
constexpr Real kelvin_per_ev = 11604.5;
} // namespace

TEST_CASE("Transport: plasma parameters match the NRL formulary", "[transport]") {
  // chi = c / (sqrt(4 pi) e)
  CHECK(tc::chi == Approx(1.762e19).epsilon(1.0e-3));

  // tau_e = 3.44e5 T_eV^3/2 / (n_e lnLambda) s for Z = 1
  const Real ne = 1.0e21;
  const Real clog = 10.0;
  for (const Real tev : {10.0, 1.0e3}) {
    const Real tau = tc::ElectronCollisionTime(ne, tev * kelvin_per_ev, 1.0, clog);
    CHECK(tau == Approx(3.44e5 * std::pow(tev, 1.5) / (ne * clog)).epsilon(0.01));
  }
  // At fixed n_e, tau_e ~ 1 / Z
  const Real tau1 = tc::ElectronCollisionTime(ne, 1.0e7, 1.0, clog);
  CHECK(tc::ElectronCollisionTime(ne, 1.0e7, 4.0, clog) == Approx(0.25 * tau1));

  // omega_ce = 1.76e7 B_G rad/s, with the Riot field B = B_G / sqrt(4 pi)
  const Real bgauss = 1.0e4;
  CHECK(tc::HallParameter(bgauss / tc::sqrt_4pi, 1.0) ==
        Approx(1.76e7 * bgauss).epsilon(0.01));
}

TEST_CASE("Transport: diffusivity scale is the inverse Spitzer diffusivity",
          "[transport]") {
  for (const Real zbar : {1.0, 3.0, 20.0}) {
    for (const Real tele : {1.0e5, 1.0e7}) {
      const Real ne = 1.0e22;
      const Real clog = 7.0;
      const Real tau = tc::ElectronCollisionTime(ne, tele, zbar, clog);
      const Real d = tc::DiffusivityScale(ne, tau);
      CHECK(d * GeneralizedOhm::SpitzerInverseDiffusivity(tele, zbar, clog) ==
            Approx(1.0).epsilon(1.0e-12));
    }
  }
}

TEST_CASE("Transport: unit vector factor", "[transport]") {
  CHECK(tc::UnitVectorFactor(0.0, 1.0) == Approx(1.0));
  const Real b = 1.0e3;
  CHECK(b * tc::UnitVectorFactor(b * b, 1.0e-3) == Approx(1.0).epsilon(1.0e-12));
  CHECK(b * tc::UnitVectorFactor(b * b, b) == Approx(1.0 / std::sqrt(2.0)));
}

TEST_CASE("Transport: Davies resistivity matches gol_anisotropy.py", "[transport]") {
  // (Z, alpha_par, x, alpha_perp, alpha_wedge), from gol_anisotropy.py
  struct Ref {
    Real z, par, x, perp, wedge;
  };
  const std::vector<Ref> refs{
      {1.0, 0.506660088801, 0.1, 0.510208135663, 0.019459644172},
      {1.0, 0.506660088801, 1.0, 0.581966754002, 0.103181066801},
      {1.0, 0.506660088801, 10.0, 0.794345865922, 0.125331954948},
      {1.0, 0.506660088801, 100.0, 0.938889925543, 0.0616414967395},
      {2.0, 0.428622222617, 1.0, 0.541815301527, 0.125790258086},
      {4.0, 0.374508934178, 10.0, 0.780041866847, 0.144531009298},
      {10.0, 0.332294282489, 0.1, 0.352494838536, 0.053169683957},
      {100.0, 0.298508767867, 1.0, 0.496314384241, 0.157452733663},
      {100.0, 0.298508767867, 100.0, 0.93677223323, 0.0680076210168},
  };
  for (const auto &r : refs) {
    const auto alpha = tc::DaviesResistivity(r.z, r.x);
    INFO("Z = " << r.z << ", x = " << r.x);
    CHECK(alpha.par == Approx(r.par).epsilon(1.0e-10));
    CHECK(alpha.perp == Approx(r.perp).epsilon(1.0e-10));
    CHECK(alpha.wedge == Approx(r.wedge).epsilon(1.0e-10));
  }
}

TEST_CASE("Transport: Davies resistivity limits and bounds", "[transport]") {
  for (const Real z : {1.0, 1.5, 2.0, 5.0, 13.0, 79.0, 1.0e3}) {
    INFO("Z = " << z);
    // Unmagnetized: isotropic
    const auto alpha0 = tc::DaviesResistivity(z, 0.0);
    CHECK(alpha0.perp == Approx(alpha0.par).epsilon(1.0e-12));
    CHECK(alpha0.wedge == 0.0);
    // Strongly magnetized: alpha_perp -> 1 and alpha_wedge -> 0
    const auto alpha_inf = tc::DaviesResistivity(z, 1.0e8);
    CHECK(alpha_inf.perp == Approx(1.0).epsilon(1.0e-3));
    CHECK(alpha_inf.wedge < 1.0e-3);
    // alpha_par decreases from 0.51 (Z = 1) towards 3 pi / 32 (Lorentz gas)
    CHECK(alpha0.par <= 0.507);
    CHECK(alpha0.par >= 3.0 * M_PI / 32.0 - 2.0e-3);
    // On a grid in x: alpha_par <= alpha_perp <= 1, alpha_perp non-decreasing, and
    // 0 <= alpha_wedge <= 0.33 alpha_perp
    Real last = alpha0.perp;
    for (Real lx = -3.0; lx <= 4.0; lx += 0.01) {
      const auto alpha = tc::DaviesResistivity(z, std::pow(10.0, lx));
      CHECK(alpha.perp >= alpha.par);
      CHECK(alpha.perp <= 1.0);
      CHECK(alpha.perp >= last - 1.0e-12);
      CHECK(alpha.wedge >= 0.0);
      CHECK(alpha.wedge <= 0.33 * alpha.perp);
      last = alpha.perp;
    }
  }
}
