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
//
// Electron transport coefficients of a magnetized plasma for the generalized Ohm's law,
// in CGS with B in Riot's Heaviside-Lorentz units (B^2 / 2 the magnetic energy, so
// B = B_G / sqrt(4 pi) for the Gaussian field B_G). Temperatures are in K.
//
// A gyrotropic tensor T acts on a vector a as
//   T . a = T_par a_par + T_perp a_perp + T_wedge bhat x a,
// and its coefficients are functions of the Hall parameter x_e = omega_ce tau_e and Z.
// They are given here in Braginskii's dimensionless form; the resistive ones scale the
// magnetic diffusivity DiffusivityScale = (c^2 / 4 pi) m_e / (n_e e^2 tau_e).

#ifndef GENERALIZED_OHM_TRANSPORT_COEFFICIENTS_HPP_
#define GENERALIZED_OHM_TRANSPORT_COEFFICIENTS_HPP_

#include <algorithm>
#include <cmath>

#include <basic_types.hpp>
#include <kokkos_abstraction.hpp>

#include "ionization/ionization.hpp"

namespace GeneralizedOhm {
namespace Transport {
using parthenon::Real;

//! The constant chi = c / (sqrt(4 pi) e) of the generalized Ohm's law in Riot units, with
//! the electron drift relative to the ions w = -chi J / n_e and omega_ce = |B| / (chi
//! m_e)
constexpr Real clight = 2.99792458e10;
constexpr Real sqrt_4pi = 3.5449077018110318;
constexpr Real chi = clight / (sqrt_4pi * Ionization::CouplingModelConstants::qe);

//! Braginskii electron collision time (s), from the electron density (cm^-3), electron
//! temperature (K), charge state and Coulomb logarithm, with n_i Z^2 = n_e Z:
//!   tau_e = 3 sqrt(m_e) (k T_e)^3/2 / (4 sqrt(2 pi) n_e Z e^4 lnLambda).
KOKKOS_INLINE_FUNCTION Real ElectronCollisionTime(const Real ne, const Real tele,
                                                  const Real zbar, const Real clog) {
  using namespace Ionization::CouplingModelConstants;
  constexpr Real four_sqrt_2pi_ov_3 = 3.3421710328152657;
  const Real kt = kberg * tele;
  return sqrtme * kt * std::sqrt(kt) / (four_sqrt_2pi_ov_3 * ne * zbar * qe4 * clog);
}

//! Hall parameter x_e = omega_ce tau_e of the field magnitude bmag (Riot units)
KOKKOS_INLINE_FUNCTION Real HallParameter(const Real bmag, const Real tau_e) {
  return bmag * tau_e / (chi * Ionization::CouplingModelConstants::me);
}

//! The magnetic diffusivity (cm^2/s) that the dimensionless resistivities scale,
//! (c^2 / 4 pi) m_e / (n_e e^2 tau_e). It is the inverse of SpitzerInverseDiffusivity.
KOKKOS_INLINE_FUNCTION Real DiffusivityScale(const Real ne, const Real tau_e) {
  using namespace Ionization::CouplingModelConstants;
  constexpr Real c2_ov_4pi = clight * clight / (4.0 * pi);
  return c2_ov_4pi * me / (ne * qe2 * tau_e);
}

//! Factor that maps B to bhat with a smooth floor, bhat = B / sqrt(B^2 + bfloor^2). It is
//! finite at B = 0, where every coefficient that it multiplies is isotropic.
KOKKOS_INLINE_FUNCTION Real UnitVectorFactor(const Real bsq, const Real bfloor) {
  return 1.0 / std::sqrt(bsq + bfloor * bfloor);
}

//! Parallel, perpendicular and cross-field (wedge) coefficients of a gyrotropic tensor
struct Gyrotropic {
  Real par, perp, wedge;
};

//----------------------------------------------------------------------------------------
//! \brief Dimensionless resistivity alpha of Z >= 1 at Hall parameter x >= 0, the
//!        recommended (modified Ji-Held) fits of Davies, Wen, Ji & Held, Phys. Plasmas
//!        28, 012305 (2021), Eqs. (A1)-(A12). alpha_perp rises monotonically from
//!        alpha_par to 1 and |alpha_wedge| <= 0.33 alpha_perp. The fit dips below
//!        alpha_par by up to 2e-5 at x << 1, so alpha_perp is held at alpha_par or above,
//!        which keeps D_perp - D_par >= 0 (the split of the tensor diffusivity into an
//!        isotropic part and a positive correction).
KOKKOS_INLINE_FUNCTION Gyrotropic DaviesResistivity(const Real z, const Real x) {
  const Real z13 = std::cbrt(z);
  const Real z23 = z13 * z13;
  const Real z43 = z * z13;
  const Real z53 = z * z23;
  const Real z73 = z * z43;
  const Real z83 = z * z53;
  const Real x13 = std::cbrt(x);
  const Real x23 = x13 * x13;
  const Real x43 = x * x13;
  const Real x53 = x * x23;
  const Real x73 = x * x43;
  const Real x83 = x * x53;

  Gyrotropic alpha;
  alpha.par = 1.0 - z / (1.42 * z - 0.065 * z23 + 0.352 * z13 + 0.32);

  const Real a0 = 0.331 * z53 - 1.24 * z43 + 2.54 * z + 0.40;
  const Real a1 = 1.46 * z53 / (1.0 - alpha.par);
  const Real a2 = z43 * (-0.114 * z13 + 0.013);
  const Real perp = 1.0 - (1.46 * z53 * x + a0 * (1.0 - alpha.par)) /
                              (z53 * x53 + a2 * x43 + a1 * x + a0);
  alpha.perp = std::max(perp, alpha.par);

  const Real b0 = 0.0759 * z83 + 0.897 * z * z + 2.06 * z + 1.06;
  const Real b1 = z * (2.18 * z53 + 5.31 * z + 3.73);
  const Real b2 = z53 * (7.41 * z + 1.11 * z23 - 1.17);
  const Real b3 = z * z * (3.89 * z23 - 4.51 * z13 + 6.76);
  const Real b4 = z73 * (2.26 * z13 + 0.281);
  const Real b5 = 1.18 * z53 - 1.03 * z43 + 3.6 * z + 1.32;
  alpha.wedge = x * z53 * (2.53 * z * x + b0 / b5) /
                (z83 * x83 + b4 * x73 + b3 * x * x + b2 * x53 + b1 * x + b0);
  return alpha;
}

} // namespace Transport
} // namespace GeneralizedOhm

#endif // GENERALIZED_OHM_TRANSPORT_COEFFICIENTS_HPP_
