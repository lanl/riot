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
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see licenses/bsd_athenapp.txt file for details
//========================================================================================

#ifndef HYDRO_RIEMANN_HPP_
#define HYDRO_RIEMANN_HPP_
// This file was made in part with generative AI.

namespace Hydro {

enum RiemannSolver { hllc, hllcf, chllc, lhllc, hll, hlld, strong };

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_fleischmann
//! \brief
template <int DIR>
KOKKOS_FORCEINLINE_FUNCTION Real lr_to_flux_fleischmann(
    Real rhol, Real rhor, Real v1l, Real v1r, Real v2l, Real v2r, Real v3l, Real v3r,
    const Real ul, const Real ur, const Real Pl, const Real Pr, const Real cl,
    const Real cr, Real &f_v1, Real &f_v2, Real &f_v3, Real &f_eng, Real &v1face,
    Real &v2face, Real &v3face, Real &riemann_vel) {
  // implements the shock-stable, low-Mach corrected solver of
  // Fleischmann, Adami, & Adams, 2020, J Comp Phys, 423, 109762
  rhol = std::max(rhol, 1.e-100);
  rhor = std::max(rhor, 1.e-100);
  Real vpl = (DIR == X1DIR) * v1l + (DIR == X2DIR) * v2l + (DIR == X3DIR) * v3l;
  Real vpr = (DIR == X1DIR) * v1r + (DIR == X2DIR) * v2r + (DIR == X3DIR) * v3r;

  const Real sl = std::min(vpl - cl, vpr - cr);
  const Real sr = std::max(vpl + cl, vpr + cr);

  const Real rhocsl = rhol * (sl - vpl);
  const Real rhocsr = rhor * (sr - vpr);

  const Real Ma_l = std::abs(vpl / cl);
  const Real Ma_r = std::abs(vpr / cr);
  Real Ma_local = std::max(Ma_l, Ma_r);
  Real phi = std::sin(std::min(1.0, Ma_local / 0.1) * 0.5 * M_PI);
  Real ss = (sl >= 0) * vpl + (sr <= 0) * vpr +
            (sl * sr < 0) * (rhocsl * vpl - rhocsr * vpr + (Pr - Pl)) / (rhocsl - rhocsr);
  // both star states are used below, so keep the contact strictly inside the wave fan.
  // If the contact had to be clamped, fall back to HLLC (phi = 1) so the singular star
  // state terms cancel.
  const Real ds = (sl * sr < 0) * 1.e-8 * (sr - sl);
  const Real ss_clamped = std::min(std::max(ss, sl + ds), sr - ds);
  if (ss_clamped != ss) phi = 1.0;
  ss = ss_clamped;

  const Real rhos_rhol = (sl - vpl) / (sl - ss);
  const Real rhos_rhor = (sr - vpr) / (sr - ss);

  const Real v1fl = (DIR == X1DIR ? ss : v1l);
  const Real v1fr = (DIR == X1DIR ? ss : v1r);
  const Real v2fl = (DIR == X2DIR ? ss : v2l);
  const Real v2fr = (DIR == X2DIR ? ss : v2r);
  const Real v3fl = (DIR == X3DIR ? ss : v3l);
  const Real v3fr = (DIR == X3DIR ? ss : v3r);

  v1face = (DIR == X1DIR ? ss : (ss >= 0.0) * v1l + (ss < 0.0) * v1r);
  v2face = (DIR == X2DIR ? ss : (ss >= 0.0) * v2l + (ss < 0.0) * v2r);
  v3face = (DIR == X3DIR ? ss : (ss >= 0.0) * v3l + (ss < 0.0) * v3r);

  // now rescale sl and sr
  const Real slp = sl * phi;
  const Real srp = sr * phi;
  const Real super_l = 0.5 * (1 + (sl >= 0.0) - (sr <= 0.0));
  const Real super_r = 0.5 * (1 + (sr <= 0.0) - (sl >= 0.0));
  const Real super_beta = 2.0 * super_l * super_r;

  const Real frho = super_l * rhol * vpl + super_r * rhor * vpr +
                    super_beta * (slp * rhol * (rhos_rhol - 1.0) +
                                  std::abs(ss) * (rhos_rhol * rhol - rhos_rhor * rhor) +
                                  srp * rhor * (rhos_rhor - 1.0));
  // At low Mach frho can oppose ss, so the upwind state follows the mass flux
  riemann_vel = frho / ((frho >= 0.0) ? rhol : rhor);

  f_v1 =
      super_l * (rhol * vpl * v1l + (DIR == X1DIR) * Pl) +
      super_r * (rhor * vpr * v1r + (DIR == X1DIR) * Pr) +
      super_beta * (slp * rhol * (rhos_rhol * v1fl - v1l) +
                    std::abs(ss) * (rhos_rhol * rhol * v1fl - rhos_rhor * rhor * v1fr) +
                    srp * rhor * (rhos_rhor * v1fr - v1r));
  f_v2 =
      super_l * (rhol * vpl * v2l + (DIR == X2DIR) * Pl) +
      super_r * (rhor * vpr * v2r + (DIR == X2DIR) * Pr) +
      super_beta * (slp * rhol * (rhos_rhol * v2fl - v2l) +
                    std::abs(ss) * (rhos_rhol * rhol * v2fl - rhos_rhor * rhor * v2fr) +
                    srp * rhor * (rhos_rhor * v2fr - v2r));
  f_v3 =
      super_l * (rhol * vpl * v3l + (DIR == X3DIR) * Pl) +
      super_r * (rhor * vpr * v3r + (DIR == X3DIR) * Pr) +
      super_beta * (slp * rhol * (rhos_rhol * v3fl - v3l) +
                    std::abs(ss) * (rhos_rhol * rhol * v3fl - rhos_rhor * rhor * v3fr) +
                    srp * rhor * (rhos_rhor * v3fr - v3r));

  const Real El = ul + 0.5 * rhol * (v1l * v1l + v2l * v2l + v3l * v3l);
  const Real Esl = rhos_rhol * (El + (ss - vpl) * (rhol * ss + Pl / (sl - vpl)));
  const Real Er = ur + 0.5 * rhor * (v1r * v1r + v2r * v2r + v3r * v3r);
  const Real Esr = rhos_rhor * (Er + (ss - vpr) * (rhor * ss + Pr / (sr - vpr)));
  f_eng = super_l * vpl * (El + Pl) + super_r * vpr * (Er + Pr) +
          super_beta * (slp * (Esl - El) + std::abs(ss) * (Esl - Esr) + srp * (Esr - Er));

  return std::max(std::abs(sl), std::abs(sr));
}

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_hllc
//! \brief
template <int DIR>
KOKKOS_FORCEINLINE_FUNCTION Real lr_to_flux_hllc(
    Real rhol, Real rhor, Real v1l, Real v1r, Real v2l, Real v2r, Real v3l, Real v3r,
    const Real ul, const Real ur, const Real Pl, const Real Pr, const Real cl,
    const Real cr, Real &f_v1, Real &f_v2, Real &f_v3, Real &f_eng, Real &v1face,
    Real &v2face, Real &v3face, Real &riemann_vel) {

  rhol = std::max(rhol, 1.e-100);
  rhor = std::max(rhor, 1.e-100);
  Real vpl = (DIR == X1DIR) * v1l + (DIR == X2DIR) * v2l + (DIR == X3DIR) * v3l;
  Real vpr = (DIR == X1DIR) * v1r + (DIR == X2DIR) * v2r + (DIR == X3DIR) * v3r;

  const Real sl = std::min(vpl - cl, vpr - cr);
  const Real sr = std::max(vpl + cl, vpr + cr);

  const Real rhocsl = rhol * (sl - vpl);
  const Real rhocsr = rhor * (sr - vpr);

  Real ss = (sl >= 0) * vpl + (sr <= 0) * vpr +
            (sl * sr < 0) * (rhocsl * vpl - rhocsr * vpr + Pr - Pl) / (rhocsl - rhocsr);
  ss = std::min(std::max(ss, sl), sr);
  const Real l_flag = 1.0 * (ss >= 0);
  const Real r_flag = 1.0 - l_flag;
  const Real rho = l_flag * rhol + r_flag * rhor;
  const Real s = l_flag * sl + r_flag * sr;
  const Real v1 = l_flag * v1l + r_flag * v1r;
  const Real v2 = l_flag * v2l + r_flag * v2r;
  const Real v3 = l_flag * v3l + r_flag * v3r;
  const Real vp = l_flag * vpl + r_flag * vpr;
  const Real u = l_flag * ul + r_flag * ur;
  const Real P = l_flag * Pl + r_flag * Pr;
  v1face = (DIR == X1DIR ? ss : v1);
  v2face = (DIR == X2DIR ? ss : v2);
  v3face = (DIR == X3DIR ? ss : v3);

  const Real rhos_rho = (s - vp) / (s - ss);
  const Real frho = rho * (vp + s * (rhos_rho - 1.0));
  riemann_vel = frho / rho;

  f_v1 = rho * (vp * v1 + s * (rhos_rho * v1face - v1));
  f_v2 = rho * (vp * v2 + s * (rhos_rho * v2face - v2));
  f_v3 = rho * (vp * v3 + s * (rhos_rho * v3face - v3));
  if constexpr (DIR == X1DIR) f_v1 += P;
  if constexpr (DIR == X2DIR) f_v2 += P;
  if constexpr (DIR == X3DIR) f_v3 += P;

  const Real velocity_sq_x = Kokkos::fma(v1, v1, Real(0.0));
  const Real velocity_sq_y = Kokkos::fma(v2, v2, Real(0.0));
  const Real velocity_sq_z = Kokkos::fma(v3, v3, Real(0.0));
  const Real ske = velocity_sq_x + velocity_sq_y + velocity_sq_z;
  const Real E = u + 0.5 * rho * ske;
  const Real Es = rhos_rho * (E + (ss - vp) * (rho * ss + P / (s - vp)));
  f_eng = vp * (E + P) + s * (Es - E);

  return std::max(std::abs(sl), std::abs(sr));
}

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_lhllc_base
//! \brief
//! NOTE(@pdmullen): The below LHLLC solver is largely borrowed from Athena++, adapted for
//! multiple materials...
//! NOTE(JMM): I have used this as the base for two hllc-based solvers:
//!   chllc is carbuncle corrected hllc
//!   lhllc is low-Mach corrected and carbuncle corrected hllc
//! Relevant reference is Minoshima and Miyoshi, 2021
template <int DIR, bool enable_low_mach>
KOKKOS_FORCEINLINE_FUNCTION Real lr_to_flux_lhllc_base(
    Real rhol, Real rhor, const Real v1l, const Real v1r, const Real v2l, const Real v2r,
    const Real v3l, const Real v3r, const Real ul, const Real ur, const Real Pl,
    const Real Pr, const Real cl, const Real cr, Real &f_v1, Real &f_v2, Real &f_v3,
    Real &f_eng, Real &v1face, Real &v2face, Real &v3face, Real &riemann_vel, Real &dvn,
    Real &dvt) {

  // Extract L/R states
  rhol = std::max(rhol, 1.e-100);
  rhor = std::max(rhor, 1.e-100);
  // Set normal components
  const Real vpl = (DIR == X1DIR) * v1l + (DIR == X2DIR) * v2l + (DIR == X3DIR) * v3l;
  const Real vpr = (DIR == X1DIR) * v1r + (DIR == X2DIR) * v2r + (DIR == X3DIR) * v3r;

  const Real sl = std::min(vpl - cl, vpr - cr);
  const Real sr = std::max(vpl + cl, vpr + cr);

  const Real el = ul / rhol;
  const Real er = ur / rhor;
  const Real vsql = SQR(v1l) + SQR(v2l) + SQR(v3l);
  const Real vsqr = SQR(v1r) + SQR(v2r) + SQR(v3r);

  // Shock detector
  const Real cmax = std::max(cl, cr);
  const Real rt6th =
      std::min(1.0, (cmax - std::min(dvn, 0.0)) / (cmax - std::min(dvt, 0.0)));
  Real th = SQR(rt6th * rt6th * rt6th);

  // Determine the contact wave speed and the pressure at the contact surface
  const Real rhocsl = rhol * (sl - vpl);
  const Real rhocsr = rhor * (sr - vpr);
  const Real irhocslr = 1.0 / (rhocsl - rhocsr);
  const Real am = std::min(
      std::max(irhocslr * (rhocsl * vpl - rhocsr * vpr + th * (Pr - Pl)), sl), sr);
  // JMM: this low-Mach correction causes odd-even decoupling breaks symmetry
  Real phi = 1.0;
  if constexpr (enable_low_mach) {
    static constexpr Real SAFETY = 1e-4;
    const Real chi =
        std::max(SAFETY, std::min(1.0, std::sqrt(std::max(vsql, vsqr)) / cmax));
    phi = chi * (2.0 - chi);
  }
  const Real cp =
      irhocslr * (rhocsl * Pr - rhocsr * Pl - phi * rhocsr * rhocsl * (vpr - vpl));

  // Assign face velocities
  const Real ss = (sl >= 0.0) * vpl + (sr <= 0.0) * vpr + (sl * sr < 0.0) * am;
  const Real l_flag = 1.0 * (ss >= 0);
  const Real r_flag = 1.0 - l_flag;
  const Real v1 = l_flag * v1l + r_flag * v1r;
  const Real v2 = l_flag * v2l + r_flag * v2r;
  const Real v3 = l_flag * v3l + r_flag * v3r;
  v1face = v1;
  v2face = v2;
  v3face = v3;
  if constexpr (DIR == X1DIR) v1face = ss;
  if constexpr (DIR == X2DIR) v2face = ss;
  if constexpr (DIR == X3DIR) v3face = ss;

  // Compute L/R fluxes
  const Real bp = (sr > 0.0) * sr + (sr <= 0.0) * 1.0e-20;
  const Real bm = (sl < 0.0) * sl + (sl >= 0.0) * -1.0e-20;
  const Real flIDN = rhol * (vpl - bm);
  const Real frIDN = rhor * (vpr - bp);
  const Real flIEN = (el + 0.5 * vsql) * flIDN + Pl * vpl;
  const Real frIEN = (er + 0.5 * vsqr) * frIDN + Pr * vpr;
  Real flIVX = flIDN * v1l;
  Real flIVY = flIDN * v2l;
  Real flIVZ = flIDN * v3l;
  Real frIVX = frIDN * v1r;
  Real frIVY = frIDN * v2r;
  Real frIVZ = frIDN * v3r;
  if constexpr (DIR == X1DIR) flIVX += Pl;
  if constexpr (DIR == X2DIR) flIVY += Pl;
  if constexpr (DIR == X3DIR) flIVZ += Pl;
  if constexpr (DIR == X1DIR) frIVX += Pr;
  if constexpr (DIR == X2DIR) frIVY += Pr;
  if constexpr (DIR == X3DIR) frIVZ += Pr;

  // Compute HLLC flux weights
  const bool am_pos = (am >= 0.0);
  const Real wl = am_pos ? am / (am - bm) : 0.0;
  const Real wr = am_pos ? 0.0 : -am / (bp - am);
  const Real sm = am_pos ? -bm / (am - bm) : bp / (bp - am);

  // Compute the HLLC momentum and total energy fluxes
  f_v1 = wl * flIVX + wr * frIVX;
  f_v2 = wl * flIVY + wr * frIVY;
  f_v3 = wl * flIVZ + wr * frIVZ;
  f_eng = wl * flIEN + wr * frIEN + sm * cp * am;
  if constexpr (DIR == X1DIR) f_v1 += sm * cp;
  if constexpr (DIR == X2DIR) f_v2 += sm * cp;
  if constexpr (DIR == X3DIR) f_v3 += sm * cp;

  // Compute the HLLC bulk mass flux to assign the Riemann velocity
  const Real frho = wl * flIDN + wr * frIDN;
  const Real rho = l_flag * rhol + r_flag * rhor;
  riemann_vel = frho / rho;

  return std::max(std::abs(sl), std::abs(sr));
}

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_lhllc
//! \brief
template <int DIR>
KOKKOS_FORCEINLINE_FUNCTION Real lr_to_flux_lhllc(
    Real rhol, Real rhor, const Real v1l, const Real v1r, const Real v2l, const Real v2r,
    const Real v3l, const Real v3r, const Real ul, const Real ur, const Real Pl,
    const Real Pr, const Real cl, const Real cr, Real &f_v1, Real &f_v2, Real &f_v3,
    Real &f_eng, Real &v1face, Real &v2face, Real &v3face, Real &riemann_vel, Real &dvn,
    Real &dvt) {
  return lr_to_flux_lhllc_base<DIR, true>(rhol, rhor, v1l, v1r, v2l, v2r, v3l, v3r, ul,
                                          ur, Pl, Pr, cl, cr, f_v1, f_v2, f_v3, f_eng,
                                          v1face, v2face, v3face, riemann_vel, dvn, dvt);
}
//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_chllc
//! \brief
template <int DIR>
KOKKOS_FORCEINLINE_FUNCTION Real lr_to_flux_chllc(
    Real rhol, Real rhor, const Real v1l, const Real v1r, const Real v2l, const Real v2r,
    const Real v3l, const Real v3r, const Real ul, const Real ur, const Real Pl,
    const Real Pr, const Real cl, const Real cr, Real &f_v1, Real &f_v2, Real &f_v3,
    Real &f_eng, Real &v1face, Real &v2face, Real &v3face, Real &riemann_vel, Real &dvn,
    Real &dvt) {
  return lr_to_flux_lhllc_base<DIR, false>(rhol, rhor, v1l, v1r, v2l, v2r, v3l, v3r, ul,
                                           ur, Pl, Pr, cl, cr, f_v1, f_v2, f_v3, f_eng,
                                           v1face, v2face, v3face, riemann_vel, dvn, dvt);
}

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_hll
//! \brief
template <int DIR>
KOKKOS_FORCEINLINE_FUNCTION Real
lr_to_flux_hll(Real rhol, Real rhor, Real v1l, Real v1r, Real v2l, Real v2r, Real v3l,
               Real v3r, const Real ul, const Real ur, const Real Pl, const Real Pr,
               const Real cl, const Real cr, Real &f_v1, Real &f_v2, Real &f_v3,
               Real &f_eng, Real &v1face, Real &v2face, Real &v3face, Real &riemann_vel) {

  rhol = std::max(rhol, 1.e-100);
  rhor = std::max(rhor, 1.e-100);
  const Real vpl = (DIR == X1DIR) * v1l + (DIR == X2DIR) * v2l + (DIR == X3DIR) * v3l;
  const Real vpr = (DIR == X1DIR) * v1r + (DIR == X2DIR) * v2r + (DIR == X3DIR) * v3r;

  const Real sl = std::min(vpl - cl, vpr - cr);
  const Real sr = std::max(vpl + cl, vpr + cr);

  const Real rhocsl = rhol * (sl - vpl);
  const Real rhocsr = rhor * (sr - vpr);

  const Real frho_num = sl * rhocsr - sr * rhocsl;
  const Real rho_upwind = (frho_num >= 0.0) * rhol + (frho_num < 0.0) * rhor;

  const Real hll_flag = (sl < 0.0 && sr > 0.0);
  const Real isrsl = hll_flag ? 1.0 / (sr - sl) : 0.0;

  Real ss =
      (sl >= 0.0) * vpl + (sr <= 0.0) * vpr + hll_flag * frho_num * isrsl / rho_upwind;
  ss = std::min(std::max(ss, sl), sr);

  const Real l_flag = 1.0 * (ss >= 0.0);
  const Real r_flag = 1.0 - l_flag;
  const Real rho = l_flag * rhol + r_flag * rhor;
  const Real s = hll_flag * (l_flag * sl + r_flag * sr);
  const Real v1 = l_flag * v1l + r_flag * v1r;
  const Real v2 = l_flag * v2l + r_flag * v2r;
  const Real v3 = l_flag * v3l + r_flag * v3r;
  const Real vp = l_flag * vpl + r_flag * vpr;
  const Real u = l_flag * ul + r_flag * ur;
  const Real P = l_flag * Pl + r_flag * Pr;
  v1face = (DIR == X1DIR ? ss : v1);
  v2face = (DIR == X2DIR ? ss : v2);
  v3face = (DIR == X3DIR ? ss : v3);

  // frho = rho * ss;
  // riemann_vel = frho / rho
  riemann_vel = ss;

  const Real m1h = (rhocsr * v1r - rhocsl * v1l + (DIR == X1DIR) * (Pl - Pr)) * isrsl;
  const Real m2h = (rhocsr * v2r - rhocsl * v2l + (DIR == X2DIR) * (Pl - Pr)) * isrsl;
  const Real m3h = (rhocsr * v3r - rhocsl * v3l + (DIR == X3DIR) * (Pl - Pr)) * isrsl;
  f_v1 = rho * vp * v1 + s * (m1h - rho * v1);
  f_v2 = rho * vp * v2 + s * (m2h - rho * v2);
  f_v3 = rho * vp * v3 + s * (m3h - rho * v3);
  if constexpr (DIR == X1DIR) f_v1 += P;
  if constexpr (DIR == X2DIR) f_v2 += P;
  if constexpr (DIR == X3DIR) f_v3 += P;

  const Real El = ul + 0.5 * rhol * (SQR(v1l) + SQR(v2l) + SQR(v3l));
  const Real Er = ur + 0.5 * rhor * (SQR(v1r) + SQR(v2r) + SQR(v3r));
  const Real E = u + 0.5 * rho * (SQR(v1) + SQR(v2) + SQR(v3));
  const Real Eh = (sr * Er - sl * El + vpl * (El + Pl) - vpr * (Er + Pr)) * isrsl;
  f_eng = vp * (E + P) + s * (Eh - E);

  return std::max(std::abs(sl), std::abs(sr));
}

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_hlld
//! \brief HLLD Riemann solver for ideal MHD (Miyoshi & Kusano 2005, JCP 208, 315),
//!        ported from Athena++ (hlld.cpp) to a general EOS. Magnetic fields are in
//!        Heaviside-Lorentz units (p_B = B^2/2). Inputs are the L/R primitive states in
//!        the global (x1,x2,x3) basis, the internal energy densities ul/ur, the bulk
//!        sound speeds cl/cr (a^2 = bmod/rho), and the face-normal field bn. In addition
//!        to the hydro fluxes, returns the two transverse EMFs on this face,
//!          emf0 = -F(B_ta) = E_tb,   emf1 = +F(B_tb) = E_ta,
//!        with ta = (n+1)%3 and tb = (n+2)%3, and vrho = 2 F_rho / (rho_l + rho_r), which
//!        sets the upwind weight of the Gardiner & Stone corner EMF.
template <int DIR>
KOKKOS_FORCEINLINE_FUNCTION Real lr_to_flux_hlld(
    Real rhol, Real rhor, const Real v1l, const Real v1r, const Real v2l, const Real v2r,
    const Real v3l, const Real v3r, const Real ul, const Real ur, const Real Pl,
    const Real Pr, const Real cl, const Real cr, const Real bn, const Real b1l,
    const Real b1r, const Real b2l, const Real b2r, const Real b3l, const Real b3r,
    Real &f_v1, Real &f_v2, Real &f_v3, Real &f_eng, Real &v1face, Real &v2face,
    Real &v3face, Real &riemann_vel, Real &emf0, Real &emf1, Real &vrho) {
  constexpr Real SMALL_NUMBER = 1.0e-8;
  constexpr Real TINY = 1.0e-100;
  constexpr int n = DIR - 1;
  constexpr int ta = (n + 1) % 3;
  constexpr int tb = (n + 2) % 3;
  // Select component c of a vector given as three scalars
  auto comp = [](const int c, const Real x1, const Real x2, const Real x3) {
    return (c == 0) * x1 + (c == 1) * x2 + (c == 2) * x3;
  };

  rhol = std::max(rhol, TINY);
  rhor = std::max(rhor, TINY);

  // Rotated L/R states: normal (x), transverse a (y), transverse b (z)
  const Real vxl = comp(n, v1l, v2l, v3l);
  const Real vyl = comp(ta, v1l, v2l, v3l);
  const Real vzl = comp(tb, v1l, v2l, v3l);
  const Real vxr = comp(n, v1r, v2r, v3r);
  const Real vyr = comp(ta, v1r, v2r, v3r);
  const Real vzr = comp(tb, v1r, v2r, v3r);
  const Real byl = comp(ta, b1l, b2l, b3l);
  const Real bzl = comp(tb, b1l, b2l, b3l);
  const Real byr = comp(ta, b1r, b2r, b3r);
  const Real bzr = comp(tb, b1r, b2r, b3r);

  const Real bxsq = bn * bn;
  const Real pbl = 0.5 * (bxsq + (SQR(byl) + SQR(bzl)));
  const Real pbr = 0.5 * (bxsq + (SQR(byr) + SQR(bzr)));
  const Real kel = 0.5 * rhol * (SQR(vxl) + (SQR(vyl) + SQR(vzl)));
  const Real ker = 0.5 * rhor * (SQR(vxr) + (SQR(vyr) + SQR(vzr)));

  // Conserved L/R states (d, mx, my, mz, e, by, bz)
  const Real dl = rhol, mxl = rhol * vxl, myl = rhol * vyl, mzl = rhol * vzl;
  const Real el = ul + kel + pbl;
  const Real dr = rhor, mxr = rhor * vxr, myr = rhor * vyr, mzr = rhor * vzr;
  const Real er = ur + ker + pbr;

  // Fast magnetosonic speeds for a general EOS (a^2 = bmod/rho)
  auto fast_speed = [&](const Real rho, const Real a, const Real by, const Real bz) {
    const Real asq = a * a;
    const Real ct2 = (SQR(by) + SQR(bz)) / rho;
    const Real qsq = asq + bxsq / rho + ct2;
    const Real disc = std::max(SQR(qsq) - 4.0 * asq * bxsq / rho, 0.0);
    return std::sqrt(0.5 * (qsq + std::sqrt(disc)));
  };
  const Real cfl = fast_speed(rhol, cl, byl, bzl);
  const Real cfr = fast_speed(rhor, cr, byr, bzr);

  // Outer wave speeds, eqn (67)
  const Real spd0 = std::min(vxl - cfl, vxr - cfr);
  const Real spd4 = std::max(vxl + cfl, vxr + cfr);

  // L/R fluxes
  const Real ptl = Pl + pbl;
  const Real ptr = Pr + pbr;
  const Real fl_d = mxl;
  const Real fl_mx = mxl * vxl + ptl - bxsq;
  const Real fl_my = myl * vxl - bn * byl;
  const Real fl_mz = mzl * vxl - bn * bzl;
  const Real fl_e = vxl * (el + ptl - bxsq) - bn * (vyl * byl + vzl * bzl);
  const Real fl_by = byl * vxl - bn * vyl;
  const Real fl_bz = bzl * vxl - bn * vzl;

  const Real fr_d = mxr;
  const Real fr_mx = mxr * vxr + ptr - bxsq;
  const Real fr_my = myr * vxr - bn * byr;
  const Real fr_mz = mzr * vxr - bn * bzr;
  const Real fr_e = vxr * (er + ptr - bxsq) - bn * (vyr * byr + vzr * bzr);
  const Real fr_by = byr * vxr - bn * vyr;
  const Real fr_bz = bzr * vxr - bn * vzr;

  // Middle wave speed, eqn (38)
  const Real sdl = spd0 - vxl;
  const Real sdr = spd4 - vxr;
  const Real spd2 = (sdr * mxr - sdl * mxl + (ptl - ptr)) / (sdr * dr - sdl * dl);

  // S_i - S_M, floored away from zero preserving sign (sdml < 0 < sdmr)
  const Real sdml = std::min(spd0 - spd2, -TINY);
  const Real sdmr = std::max(spd4 - spd2, TINY);
  const Real sdml_inv = 1.0 / sdml;
  const Real sdmr_inv = 1.0 / sdmr;

  // eqn (43)
  const Real dlst = dl * sdl * sdml_inv;
  const Real drst = dr * sdr * sdmr_inv;
  const Real dlst_inv = 1.0 / dlst;
  const Real drst_inv = 1.0 / drst;
  const Real sqrtdl = std::sqrt(dlst);
  const Real sqrtdr = std::sqrt(drst);

  // Alfven wave speeds, eqn (51)
  const Real spd1 = spd2 - std::abs(bn) / sqrtdl;
  const Real spd3 = spd2 + std::abs(bn) / sqrtdr;

  // Star-state total pressure, eqn (41)
  const Real ptstl = ptl + dl * sdl * (spd2 - vxl);
  const Real ptstr = ptr + dr * sdr * (spd2 - vxr);
  const Real ptst = 0.5 * (ptstr + ptstl);
  const Real small_pt = SMALL_NUMBER * std::abs(ptst);

  // ul*, eqns (39), (44)-(48)
  Real mylst, mzlst, bylst, bzlst;
  if (std::abs(dl * sdl * sdml - bxsq) < small_pt) {
    // Degenerate case
    mylst = dlst * vyl;
    mzlst = dlst * vzl;
    bylst = byl;
    bzlst = bzl;
  } else {
    const Real denom_inv = 1.0 / (dl * sdl * sdml - bxsq);
    Real tmp = bn * (sdl - sdml) * denom_inv;
    mylst = dlst * (vyl - byl * tmp);
    mzlst = dlst * (vzl - bzl * tmp);
    tmp = (dl * SQR(sdl) - bxsq) * denom_inv;
    bylst = byl * tmp;
    bzlst = bzl * tmp;
  }
  const Real mxlst = dlst * spd2;
  const Real vbstl = (mxlst * bn + (mylst * bylst + mzlst * bzlst)) * dlst_inv;
  const Real elst = (sdl * el - ptl * vxl + ptst * spd2 +
                     bn * (vxl * bn + (vyl * byl + vzl * bzl) - vbstl)) *
                    sdml_inv;

  // ur*, eqns (39), (44)-(48)
  Real myrst, mzrst, byrst, bzrst;
  if (std::abs(dr * sdr * sdmr - bxsq) < small_pt) {
    // Degenerate case
    myrst = drst * vyr;
    mzrst = drst * vzr;
    byrst = byr;
    bzrst = bzr;
  } else {
    const Real denom_inv = 1.0 / (dr * sdr * sdmr - bxsq);
    Real tmp = bn * (sdr - sdmr) * denom_inv;
    myrst = drst * (vyr - byr * tmp);
    mzrst = drst * (vzr - bzr * tmp);
    tmp = (dr * SQR(sdr) - bxsq) * denom_inv;
    byrst = byr * tmp;
    bzrst = bzr * tmp;
  }
  const Real mxrst = drst * spd2;
  const Real vbstr = (mxrst * bn + (myrst * byrst + mzrst * bzrst)) * drst_inv;
  const Real erst = (sdr * er - ptr * vxr + ptst * spd2 +
                     bn * (vxr * bn + (vyr * byr + vzr * bzr) - vbstr)) *
                    sdmr_inv;

  // ul** and ur**, eqns (59)-(63); identical to the *-states if bn is near zero
  Real mydst = 0.0, mzdst = 0.0, bydst = 0.0, bzdst = 0.0, eldst = elst, erdst = erst;
  Real vydst = 0.0, vzdst = 0.0;
  const bool bn_zero = (0.5 * bxsq < small_pt);
  if (!bn_zero) {
    const Real invsumd = 1.0 / (sqrtdl + sqrtdr);
    const Real bxsig = (bn > 0.0 ? 1.0 : -1.0);
    vydst = invsumd * (sqrtdl * (mylst * dlst_inv) + sqrtdr * (myrst * drst_inv) +
                       bxsig * (byrst - bylst));
    vzdst = invsumd * (sqrtdl * (mzlst * dlst_inv) + sqrtdr * (mzrst * drst_inv) +
                       bxsig * (bzrst - bzlst));
    bydst =
        invsumd * (sqrtdl * byrst + sqrtdr * bylst +
                   bxsig * sqrtdl * sqrtdr * ((myrst * drst_inv) - (mylst * dlst_inv)));
    bzdst =
        invsumd * (sqrtdl * bzrst + sqrtdr * bzlst +
                   bxsig * sqrtdl * sqrtdr * ((mzrst * drst_inv) - (mzlst * dlst_inv)));
    const Real tmp = spd2 * bn + (vydst * bydst + vzdst * bzdst);
    eldst = elst - sqrtdl * bxsig * (vbstl - tmp);
    erdst = erst + sqrtdr * bxsig * (vbstr - tmp);
  }

  // Select the flux (and the fan state velocity) for the region containing x/t = 0
  Real f_d, f_mx, f_my, f_mz, f_e, f_by, f_bz, vxf, vyf, vzf;
  if (spd0 >= 0.0) {
    // F_L
    f_d = fl_d, f_mx = fl_mx, f_my = fl_my, f_mz = fl_mz, f_e = fl_e;
    f_by = fl_by, f_bz = fl_bz;
    vxf = vxl, vyf = vyl, vzf = vzl;
  } else if (spd4 <= 0.0) {
    // F_R
    f_d = fr_d, f_mx = fr_mx, f_my = fr_my, f_mz = fr_mz, f_e = fr_e;
    f_by = fr_by, f_bz = fr_bz;
    vxf = vxr, vyf = vyr, vzf = vzr;
  } else if (spd1 >= 0.0 || (bn_zero && spd2 >= 0.0)) {
    // F_L* = F_L + S_L (U_L* - U_L)
    f_d = fl_d + spd0 * (dlst - dl);
    f_mx = fl_mx + spd0 * (mxlst - mxl);
    f_my = fl_my + spd0 * (mylst - myl);
    f_mz = fl_mz + spd0 * (mzlst - mzl);
    f_e = fl_e + spd0 * (elst - el);
    f_by = fl_by + spd0 * (bylst - byl);
    f_bz = fl_bz + spd0 * (bzlst - bzl);
    vxf = spd2, vyf = mylst * dlst_inv, vzf = mzlst * dlst_inv;
  } else if (spd2 >= 0.0) {
    // F_L** = F_L* + S_L* (U_L** - U_L*)
    f_d = fl_d + spd0 * (dlst - dl);
    f_mx = fl_mx + spd0 * (mxlst - mxl);
    f_my = fl_my + spd0 * (mylst - myl) + spd1 * (dlst * vydst - mylst);
    f_mz = fl_mz + spd0 * (mzlst - mzl) + spd1 * (dlst * vzdst - mzlst);
    f_e = fl_e + spd0 * (elst - el) + spd1 * (eldst - elst);
    f_by = fl_by + spd0 * (bylst - byl) + spd1 * (bydst - bylst);
    f_bz = fl_bz + spd0 * (bzlst - bzl) + spd1 * (bzdst - bzlst);
    vxf = spd2, vyf = vydst, vzf = vzdst;
  } else if (spd3 > 0.0 && !bn_zero) {
    // F_R** = F_R* + S_R* (U_R** - U_R*)
    f_d = fr_d + spd4 * (drst - dr);
    f_mx = fr_mx + spd4 * (mxrst - mxr);
    f_my = fr_my + spd4 * (myrst - myr) + spd3 * (drst * vydst - myrst);
    f_mz = fr_mz + spd4 * (mzrst - mzr) + spd3 * (drst * vzdst - mzrst);
    f_e = fr_e + spd4 * (erst - er) + spd3 * (erdst - erst);
    f_by = fr_by + spd4 * (byrst - byr) + spd3 * (bydst - byrst);
    f_bz = fr_bz + spd4 * (bzrst - bzr) + spd3 * (bzdst - bzrst);
    vxf = spd2, vyf = vydst, vzf = vzdst;
  } else {
    // F_R* = F_R + S_R (U_R* - U_R)
    f_d = fr_d + spd4 * (drst - dr);
    f_mx = fr_mx + spd4 * (mxrst - mxr);
    f_my = fr_my + spd4 * (myrst - myr);
    f_mz = fr_mz + spd4 * (mzrst - mzr);
    f_e = fr_e + spd4 * (erst - er);
    f_by = fr_by + spd4 * (byrst - byr);
    f_bz = fr_bz + spd4 * (bzrst - bzr);
    vxf = spd2, vyf = myrst * drst_inv, vzf = mzrst * drst_inv;
  }

  // Rotate back to the global basis
  auto unrotate = [&](const int c, const Real x, const Real y, const Real z) {
    return (c == n) * x + (c == ta) * y + (c == tb) * z;
  };
  f_v1 = unrotate(0, f_mx, f_my, f_mz);
  f_v2 = unrotate(1, f_mx, f_my, f_mz);
  f_v3 = unrotate(2, f_mx, f_my, f_mz);
  f_eng = f_e;
  v1face = unrotate(0, vxf, vyf, vzf);
  v2face = unrotate(1, vxf, vyf, vzf);
  v3face = unrotate(2, vxf, vyf, vzf);

  // Material mass fluxes are riemann_vel * (upwind partial density), upwinded on the
  // sign of riemann_vel. Choose riemann_vel so they sum to F_rho.
  riemann_vel = f_d / ((f_d >= 0.0) ? rhol : rhor);

  emf0 = -f_by;
  emf1 = f_bz;
  vrho = 2.0 * f_d / (rhol + rhor);

  return std::max(std::abs(spd0), std::abs(spd4));
}

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::lr_to_flux_strength
//! \brief
template <int DIR>
KOKKOS_INLINE_FUNCTION Real lr_to_flux_strength(
    Real rhol, Real rhor, const Real v1l, const Real v1r, const Real v2l, const Real v2r,
    const Real v3l, const Real v3r, const Real ul, const Real ur, const Real Pl,
    const Real Pr, const Real cl, const Real cr, const Real gmodl, const Real gmodr,
    const Real sxxl, const Real sxxr, const Real sxyl, const Real sxyr, const Real sxzl,
    const Real sxzr, const Real syyl, const Real syyr, const Real syzl, const Real syzr,
    Real &f_v1, Real &f_v2, Real &f_v3, Real &f_eng, Real &v1face, Real &v2face,
    Real &v3face, Real &riemann_vel) {
  // get szz assuming s is trace free
  const Real szzl = -sxxl - syyl;
  const Real szzr = -sxxr - syyr;

  // set normal components
  Real vpl, vpr, sddl, sddr;
  if constexpr (DIR == X1DIR) {
    vpl = v1l;
    vpr = v1r;
    sddl = sxxl;
    sddr = sxxr;
  }
  if constexpr (DIR == X2DIR) {
    vpl = v2l;
    vpr = v2r;
    sddl = syyl;
    sddr = syyr;
  }
  if constexpr (DIR == X3DIR) {
    vpl = v3l;
    vpr = v3r;
    sddl = szzl;
    sddr = szzr;
  }

  rhol = std::max(rhol, 1.e-100);
  rhor = std::max(rhor, 1.e-100);
  // const Real gl = std::sqrt(4.0/3.0*gmodl/rhol);
  // const Real gr = std::sqrt(4.0/3.0*gmodr/rhor);
  // Real gmax = std::max(gl,gr);
  // speed of transverse modes.  set to above when there's no support for shear stress
  // TODO(JCD): what happens when gmodl or gmodr > 0 but not both???
  // const Real tl = (gmodl > 0) ? std::sqrt(gmodl / rhol) : cl;
  // const Real tr = (gmodr > 0) ? std::sqrt(gmodr / rhor) : cr;
  // longitudinal signal speed
  const Real sl = std::min(vpl - cl, vpr - cr);
  const Real sr = std::max(vpl + cl, vpr + cr);
  // transverse signal speed
  // TODO(JCD): are these reasonable estimates?
  // const Real tsl = vpl - tl;
  // const Real tsr = vpr + tr;

  Real rhocsl = rhol * (sl - vpl);
  Real rhocsr = rhor * (sr - vpr);
  const Real irhocslr = 1.0 / (rhocsl - rhocsr);
  Real ss =
      (sl >= 0) * vpl + (sr <= 0) * vpr +
      (sl * sr < 0) * (rhocsl * vpl - rhocsr * vpr + Pr - sddr - Pl + sddl) * irhocslr;
  ss = std::min(std::max(ss, sl), sr);

  // flag to determine if we're inside the longitudinal waves
  const Real is_subsonic = 1.0 * (sl * sr < 0);
  // flag to determine if we should modify star states for strength
  const bool is_strong = (gmodl + gmodr > 0) * is_subsonic;

  const Real l_flag = 1.0 * (ss >= 0);
  const Real r_flag = 1.0 - l_flag;
  const Real rho = l_flag * rhol + r_flag * rhor;
  const Real s = l_flag * sl + r_flag * sr;
  const Real rcs = l_flag * rhocsl + r_flag * rhocsr;
  const Real v1 = l_flag * v1l + r_flag * v1r;
  const Real v2 = l_flag * v2l + r_flag * v2r;
  const Real v3 = l_flag * v3l + r_flag * v3r;
  const Real vp = l_flag * vpl + r_flag * vpr;
  const Real u = l_flag * ul + r_flag * ur;
  const Real P = l_flag * Pl + r_flag * Pr;
  const Real sxx = l_flag * sxxl + r_flag * sxxr;
  const Real sxy = l_flag * sxyl + r_flag * sxyr;
  const Real sxz = l_flag * sxzl + r_flag * sxzr;
  const Real syy = l_flag * syyl + r_flag * syyr;
  const Real syz = l_flag * syzl + r_flag * syzr;
  const Real szz = l_flag * szzl + r_flag * szzr;

  // In the supersonic case, vp == ss, so rhos/rho = 1
  const Real rhos_rho = (s - vp) / (s - ss);
  const Real frho = rho * (vp + s * (rhos_rho - 1.0));
  riemann_vel = frho / rho;

  const Real E = u + 0.5 * rho * (v1 * v1 + v2 * v2 + v3 * v3);
  const Real ircs = 1.0 / rcs;
  Real sf1, sf2, sf3, sf1s, sf2s, sf3s;
  if constexpr (DIR == X1DIR) {
    sf1 = sxx - P;
    sf2 = sxy;
    sf3 = sxz;
    sf1s = (rhocsl * (sxxr - Pr) - rhocsr * (sxxl - Pl) + rhocsl * rhocsr * (v1r - v1l)) *
           irhocslr;
    sf2s = is_strong * (rhocsl * sxyr - rhocsr * sxyl + rhocsl * rhocsr * (v2r - v2l)) *
           irhocslr;
    sf3s = is_strong * (rhocsl * sxzr - rhocsr * sxzl + rhocsl * rhocsr * (v3r - v3l)) *
           irhocslr;
    v1face = ss;
    v2face = v2 + is_strong * (sxy - sf2s) * ircs;
    v3face = v3 + is_strong * (sxz - sf3s) * ircs;
  }
  if constexpr (DIR == X2DIR) {
    sf1 = sxy;
    sf2 = syy - P;
    sf3 = syz;
    sf1s = is_strong * (rhocsl * sxyr - rhocsr * sxyl + rhocsl * rhocsr * (v1r - v1l)) *
           irhocslr;
    sf2s = (rhocsl * (syyr - Pr) - rhocsr * (syyl - Pl) + rhocsl * rhocsr * (v2r - v2l)) *
           irhocslr;
    sf3s = is_strong * (rhocsl * syzr - rhocsr * syzl + rhocsl * rhocsr * (v3r - v3l)) *
           irhocslr;
    v1face = v1 + is_strong * (sxy - sf1s) * ircs;
    v2face = ss;
    v3face = v3 + is_strong * (syz - sf3s) * ircs;
  }
  if constexpr (DIR == X3DIR) {
    sf1 = sxz;
    sf2 = syz;
    sf3 = szz - P;
    sf1s = is_strong * (rhocsl * sxzr - rhocsr * sxzl + rhocsl * rhocsr * (v1r - v1l)) *
           irhocslr;
    sf2s = is_strong * (rhocsl * syzr - rhocsr * syzl + rhocsl * rhocsr * (v2r - v2l)) *
           irhocslr;
    sf3s = (rhocsl * (szzr - Pr) - rhocsr * (szzl - Pl) + rhocsl * rhocsr * (v3r - v3l)) *
           irhocslr;
    v1face = v1 + is_strong * (sxz - sf1s) * ircs;
    v2face = v2 + is_strong * (syz - sf2s) * ircs;
    v3face = ss;
  }
  const Real se = sf1 * v1 + sf2 * v2 + sf3 * v3;
  const Real ses = sf1s * v1face + sf2s * v2face + sf3s * v3face;
  const Real Es = rhos_rho * (E + is_subsonic * rho * (se - ses) * ircs);

  f_v1 = rho * (vp * v1 + s * (rhos_rho * v1face - v1)) - sf1;
  f_v2 = rho * (vp * v2 + s * (rhos_rho * v2face - v2)) - sf2;
  f_v3 = rho * (vp * v3 + s * (rhos_rho * v3face - v3)) - sf3;
  f_eng = vp * E - se + s * (Es - E);

  return std::max(std::abs(sl), std::abs(sr));
}

} // namespace Hydro

#endif // HYDRO_RIEMANN_HPP_
