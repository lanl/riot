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
#ifndef RESISTIVITY_RESISTIVITY_MODEL_HPP_
#define RESISTIVITY_RESISTIVITY_MODEL_HPP_
// This file was made in part with generative AI.

#include <cmath>

#include <basic_types.hpp>
#include <kokkos_abstraction.hpp>

#include "ionization/ionization.hpp"

namespace GeneralizedOhm {
using parthenon::Real;

//! Magnetic diffusivity D_eta = eta0 (rho / rho0)^-alpha, clamped to [eta_min, eta_max].
//! alpha = 0 is a constant diffusivity.
struct PowerLaw {
  Real eta0, rho0, alpha, eta_min, eta_max;

  KOKKOS_INLINE_FUNCTION Real operator()(const Real rho) const {
    const Real eta = eta0 * std::pow(rho / rho0, -alpha);
    return std::min(std::max(eta, eta_min), eta_max);
  }
};

//! Inverse of the Spitzer magnetic diffusivity perpendicular to B (s/cm^2), from the
//! electron temperature (K), charge state and Coulomb logarithm:
//!   1 / D_eta = 4 pi n_e e^2 tau_e / (c^2 m_e),
//!   tau_e = 3 sqrt(m_e) (k T_e)^3/2 / (4 sqrt(2 pi) n_i Z^2 e^4 lnLambda).
//! With n_e = Z n_i, this is D_eta = (c^2 / 4 pi) eta for the transverse Spitzer
//! resistivity eta = 1.03e-2 Z lnLambda T_eV^-3/2 Ohm cm of the NRL Plasma Formulary
//! (Transport Coefficients). With eta converted from Ohm cm to s (/ 8.988e11),
//! D_eta [cm^2/s] = 7.96e7 eta [Ohm cm]. The inverse is returned since the material
//! values are mixed as conductivities, which differ from it by the constant c^2 / 4 pi.
//! lnLambda is the electron-ion Coulomb logarithm chosen by ionization/coulomb_logarithm
//! (Ionization::EvaluateCoulombLogarithm, Brysk 1974 by default), the same one the
//! Spitzer-Harm electron conduction uses.
KOKKOS_INLINE_FUNCTION Real SpitzerInverseDiffusivity(const Real tele, const Real zbar,
                                                      const Real clog) {
  using namespace Ionization::CouplingModelConstants;
  constexpr Real c2_ov_4pi = 2.99792458e10 * 2.99792458e10 / (4.0 * pi);
  constexpr Real four_sqrt_2pi_ov_3 = 3.3421710328152657;
  constexpr Real coeff = c2_ov_4pi * four_sqrt_2pi_ov_3 * sqrtme * qe2;
  const Real kt = kberg * tele;
  return kt * std::sqrt(kt) / (coeff * zbar * clog);
}

//! Magnetic diffusivity scale / inv_diff from the volume fraction weighted sum inv_diff
//! of the material inverse Spitzer diffusivities, clamped to [eta_min, eta_max]
struct Spitzer {
  Real scale, eta_min, eta_max;

  KOKKOS_INLINE_FUNCTION Real operator()(const Real inv_diff) const {
    return std::min(std::max(scale / inv_diff, eta_min), eta_max);
  }
};

} // namespace GeneralizedOhm

#endif // RESISTIVITY_RESISTIVITY_MODEL_HPP_
