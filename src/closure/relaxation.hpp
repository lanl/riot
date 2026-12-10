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
#ifndef CLOSURE_RELAXATION_HPP_
#define CLOSURE_RELAXATION_HPP_
// This file was made in part with generative AI.

#include <algorithm>
#include <array>
#include <limits>

#include <Kokkos_Core.hpp>
#include <parthenon/package.hpp>
#include <singularity-utils/root-finding-1d/root_finding.hpp>

#include "closure/closure.hpp"
#include "materials/materials.hpp"

namespace Closure {
using namespace parthenon::package::prelude;

// relaxation mode: relaxes each interior cell toward p* and T* over a stage
TaskStatus Relax(MeshData<Real> *md, const Real dt, const Stage stage);

namespace relaxation_impl {
using RiotLimits::MAX_MATERIALS;

enum class SolveResult { converged, bisected, failed };
enum class VolumeResult { root, full, failed };

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::WorkPath
//! \brief The pressure p and strain residual h = p - pi of a material at volume fraction
//! a on its work path at pressure pi, with the path modulus Kh = K + (pi - p) Gamma and
//! c = 1 + Gamma (1 - a*/a).  False if any of them is not finite.
template <typename EOS_t, typename Lambda_t>
KOKKOS_INLINE_FUNCTION bool WorkPath(const EOS_t &eos, Lambda_t &&lambda,
                                     const Real rhobar, const Real a_star,
                                     const Real e_star, const Real a, const Real pi,
                                     Real &p, Real &h, Real &Kh, Real &c) {
  const Real rho = rhobar / a;
  const Real sie = e_star - pi * (a - a_star) / rhobar;
  p = eos.PressureFromDensityInternalEnergy(rho, sie, lambda);
  const Real K = eos.BulkModulusFromDensityInternalEnergy(rho, sie, lambda);
  const Real G = eos.GruneisenParamFromDensityInternalEnergy(rho, sie, lambda);
  h = p - pi;
  Kh = K + (pi - p) * G;
  c = 1.0 + G * (1.0 - a_star / a);
  return Kokkos::isfinite(h) && Kokkos::isfinite(Kh) && Kokkos::isfinite(c);
}

//----------------------------------------------------------------------------------------
//! \fn  VolumeResult Closure::relaxation_impl::VolumeCurve
//! \brief Solves h(a, pi) = 0 for a at fixed pi, starting from a.  h decreases in a when
//! Kh > 0, so the root is bracketed by doubling or halving a, then found by Newton steps,
//! which are replaced by bisection when they leave the bracket.  A material with h > 0 at
//! a = 1 would need more than the cell (full), as a gas does at pi <= 0.
template <typename EOS_t, typename Lambda_t>
KOKKOS_INLINE_FUNCTION VolumeResult VolumeCurve(const EOS_t &eos, Lambda_t &&lambda,
                                                const Real rhobar, const Real a_star,
                                                const Real e_star, const Real pi,
                                                const Real tol, const int max_iter,
                                                Real &a) {
  constexpr Real eps = std::numeric_limits<Real>::epsilon();
  Real p, h, Kh, c;
  if (!WorkPath(eos, lambda, rhobar, a_star, e_star, a, pi, p, h, Kh, c)) {
    return VolumeResult::failed;
  }
  if (Kh > 0.0 && std::abs(h) <= tol * Kh) return VolumeResult::root;

  // Bracket [lo, hi] with h(lo) >= 0 >= h(hi)
  Real lo = a, hi = a;
  const bool up = (h > 0.0);
  for (int it = 0;; it++) {
    if (it == max_iter) return VolumeResult::failed;
    if (up && hi >= 1.0) return VolumeResult::full;
    const Real a_try = up ? std::min(2.0 * hi, 1.0) : 0.5 * lo;
    if (!WorkPath(eos, lambda, rhobar, a_star, e_star, a_try, pi, p, h, Kh, c)) {
      return VolumeResult::failed;
    }
    if (up) {
      if (h > 0.0) lo = a_try;
      hi = a_try;
      if (h <= 0.0) break;
    } else {
      if (h < 0.0) hi = a_try;
      lo = a_try;
      if (h >= 0.0) break;
    }
  }

  // Safeguarded Newton, da = a h / Kh
  a = 0.5 * (lo + hi);
  for (int it = 0; it < max_iter; it++) {
    if (!WorkPath(eos, lambda, rhobar, a_star, e_star, a, pi, p, h, Kh, c)) {
      return VolumeResult::failed;
    }
    if (Kh > 0.0 && std::abs(h) <= tol * Kh) return VolumeResult::root;
    if (h > 0.0) {
      lo = a;
    } else {
      hi = a;
    }
    if (hi - lo <= eps * hi) return VolumeResult::root;
    const Real a_new = (Kh > 0.0) ? a + a * h / Kh : lo;
    a = (a_new > lo && a_new < hi) ? a_new : 0.5 * (lo + hi);
  }
  return VolumeResult::failed;
}

//----------------------------------------------------------------------------------------
//! \fn  SolveResult Closure::relaxation_impl::SolvePressureEquilibrium
//! \brief Solves the pressure equilibrium problem, the tau_p -> 0 limit, for n materials
//! with masses rhobar, volume fractions a_star (summing to one) and specific internal
//! energies e_star. Returns the volume fractions alpha (summing to one), the changes de
//! of the partial internal energies rhobar*e (summing to zero) and the pressure pi.
//! Newton's method on the arrow system, with bisection on pi as the fallback.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION SolveResult SolvePressureEquilibrium(
    const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
    const Real *rhobar, const Real *a_star, const Real *e_star, const Real tol,
    const int max_iter, Real *alpha, Real *de, Real &pi) {
  constexpr Real eps = std::numeric_limits<Real>::epsilon();
  std::array<Real, MAX_MATERIALS> p, h, Kh, c, da;

  // Advected pressures, the bracket I, and the Miller-Puckett starting pressure.  At
  // pi = p* the path modulus is K.
  Real lo = std::numeric_limits<Real>::max();
  Real hi = std::numeric_limits<Real>::lowest();
  for (int m = 0; m < n; m++) {
    alpha[m] = a_star[m];
    const Real rho = rhobar[m] / a_star[m];
    p[m] = eos[m].PressureFromDensityInternalEnergy(rho, e_star[m], lambda[m]);
    Kh[m] = eos[m].BulkModulusFromDensityInternalEnergy(rho, e_star[m], lambda[m]);
    if (!Kokkos::isfinite(p[m]) || !Kokkos::isfinite(Kh[m])) return SolveResult::failed;
    lo = std::min(lo, p[m]);
    hi = std::max(hi, p[m]);
  }
  Real num = 0.0, den = 0.0;
  bool mp_ok = true;
  for (int m = 0; m < n; m++) {
    mp_ok = mp_ok && (Kh[m] > 0.0);
    num += a_star[m] * p[m] / Kh[m];
    den += a_star[m] / Kh[m];
  }
  pi = num / den;
  if (!mp_ok || !(pi >= lo && pi <= hi)) pi = 0.5 * (lo + hi);

  // Newton on (alpha, pi)
  const Real g_tol = 4.0 * n * eps;
  bool done = false;
  for (int it = 0; it < max_iter; it++) {
    bool ok = true;
    Real res = 0.0, Khmax = 0.0, g = -1.0;
    for (int m = 0; m < n; m++) {
      ok = ok && WorkPath(eos[m], lambda[m], rhobar[m], a_star[m], e_star[m], alpha[m],
                          pi, p[m], h[m], Kh[m], c[m]);
      ok = ok && (Kh[m] > 0.0);
      res = std::max(res, std::abs(h[m]) / Kh[m]);
      Khmax = std::max(Khmax, Kh[m]);
      g += alpha[m];
    }
    if (!ok) break;
    if (res <= tol && std::abs(g) <= g_tol) {
      done = true;
      break;
    }

    // Arrow solve
    Real sh = g, sc = 0.0;
    for (int m = 0; m < n; m++) {
      sh += alpha[m] * h[m] / Kh[m];
      sc += alpha[m] * c[m] / Kh[m];
    }
    // The root is in [lo, hi].  A step past a bound, which round-off gives when the root
    // is at the bound (a trace material), is clipped to it.
    Real dpi = sh / sc;
    if (!Kokkos::isfinite(dpi)) break;
    dpi = std::min(std::max(pi + dpi, lo), hi) - pi;
    bool accept = true;
    bool stalled = std::abs(dpi) <= eps * (std::abs(pi) + Khmax);
    for (int m = 0; m < n; m++) {
      da[m] = alpha[m] / Kh[m] * (h[m] - c[m] * dpi);
      accept = accept && Kokkos::isfinite(da[m]) && (alpha[m] + da[m] > 0.0);
      stalled = stalled && (std::abs(da[m]) <= eps * alpha[m]);
    }
    if (stalled) {
      // Accept a stall whose residual is a few ulps of the EOS evaluation
      done = (std::abs(g) <= g_tol);
      for (int m = 0; m < n; m++) {
        done = done &&
               (std::abs(h[m]) <= 8.0 * eps * (std::abs(p[m]) + std::abs(pi) + Kh[m]));
      }
      break;
    }
    if (!accept) break;
    pi += dpi;
    for (int m = 0; m < n; m++) {
      alpha[m] += da[m];
    }
  }

  // Bisection on pi, with alpha_m(pi) from the volume curves.  The strain residuals are
  // then at most tol, so the outer test is |sum alpha - 1| <= tol, which the final
  // renormalization removes.
  SolveResult result = SolveResult::converged;
  if (!done) {
    result = SolveResult::bisected;
    for (int m = 0; m < n; m++) {
      alpha[m] = a_star[m];
    }
    for (int it = 0; it < max_iter && !done; it++) {
      pi = 0.5 * (lo + hi);
      Real g = -1.0;
      bool full = false;
      for (int m = 0; m < n; m++) {
        const auto vr = VolumeCurve(eos[m], lambda[m], rhobar[m], a_star[m], e_star[m],
                                    pi, tol, max_iter, alpha[m]);
        if (vr == VolumeResult::failed) return SolveResult::failed;
        if (vr == VolumeResult::full) {
          // Restart from a* at the next pressure
          alpha[m] = a_star[m];
          full = true;
        }
        g += alpha[m];
      }
      if (full) {
        lo = pi;
      } else if (std::abs(g) <= tol) {
        done = true;
      } else if (g > 0.0) {
        lo = pi;
      } else {
        hi = pi;
      }
      // The bracket has reached round-off
      if (!full && hi - lo <= eps * (std::abs(lo) + std::abs(hi))) done = true;
    }
    if (!done) return SolveResult::failed;
  }

  // Work increments that sum to zero, then a final renormalization
  Real sda = 0.0;
  for (int m = 0; m < n; m++) {
    sda += alpha[m] - a_star[m];
  }
  Real asum = 0.0;
  for (int m = 0; m < n; m++) {
    const Real dam = (alpha[m] - a_star[m]) - a_star[m] * sda;
    alpha[m] = a_star[m] + dam;
    de[m] = -pi * dam;
    asum += alpha[m];
  }
  for (int m = 0; m < n; m++) {
    alpha[m] /= asum;
    if (!(alpha[m] > 0.0)) return SolveResult::failed;
  }
  return result;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::relaxation_impl::ThermalRelaxation
//! \brief Thermal relaxation toward T* = sum C T / sum C at fixed volume fractions, for
//! the scalar rate tau_T: heat capacities C = rhobar c_v and temperatures T give the
//! changes de of the partial internal energies rhobar*e.  With w = 1 - exp(-dt/tau_T)
//! each temperature moves toward T* as T_m - w (T_m - T*), the exact rate for fixed C; w
//! = 1 is thermal equilibrium.  The pair exchanges w C_m C_n (T_n - T_m) / sum C are
//! added and subtracted, so the changes sum to zero.
KOKKOS_INLINE_FUNCTION void ThermalRelaxation(const int n, const Real *C, const Real *T,
                                              const Real w, Real *de) {
  Real csum = 0.0;
  for (int m = 0; m < n; m++) {
    csum += C[m];
    de[m] = 0.0;
  }
  const Real f = w / csum;
  for (int m = 0; m < n; m++) {
    for (int q = m + 1; q < n; q++) {
      const Real x = f * C[m] * C[q] * (T[q] - T[m]);
      de[m] += x;
      de[q] -= x;
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::relaxation_impl::ElectronShares
//! \brief The shares s_m of the electron energy u_e held by n materials.  T_e solves
//! sum_m rhobar_m e_e,m(rho_m, T_e) = u_e as Ionization::ComputeElectronTemperature does
//! (T_fail if the solve fails), and the residual of the solve is distributed by the
//! electron heat capacities rhobar_m c_v,e,m, so that sum_m s_m = u_e.  Returns T_e.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION Real ElectronShares(const int n, const EosIndexer_t &eos_e,
                                           const LambdaIndexer_t &lambda,
                                           const Real *rhobar, const Real *alpha,
                                           const Real u_e, const Real T_guess,
                                           const Real T_fail, const Real tol, Real *s) {
  using namespace RootFinding1D;
  constexpr Real Tmin = 1e-50;
  constexpr Real Tmax = 1e20;
  auto f = [&](const Real T) {
    Real usum = 0.0;
    for (int m = 0; m < n; m++) {
      usum += rhobar[m] * eos_e[m].InternalEnergyFromDensityTemperature(
                              rhobar[m] / alpha[m], T, lambda[m]);
    }
    return usum;
  };
  const Real guess =
      ((T_guess < Tmin) || (T_guess > Tmax)) ? 0.5 * (Tmin + Tmax) : T_guess;
  Real T_e = guess;
  if (regula_falsi(f, u_e, guess, Tmin, Tmax, tol, tol, T_e) == Status::FAIL)
    T_e = T_fail;

  std::array<Real, MAX_MATERIALS> c;
  Real resid = u_e, csum = 0.0;
  for (int m = 0; m < n; m++) {
    const Real rho_m = rhobar[m] / alpha[m];
    s[m] =
        rhobar[m] * eos_e[m].InternalEnergyFromDensityTemperature(rho_m, T_e, lambda[m]);
    c[m] = rhobar[m] * eos_e[m].SpecificHeatFromDensityTemperature(rho_m, T_e, lambda[m]);
    resid -= s[m];
    csum += c[m];
  }
  for (int m = 0; m < n; m++) {
    s[m] += resid * ((csum > 0.0) ? c[m] / csum : Real(1.0) / n);
  }
  return T_e;
}

} // namespace relaxation_impl
} // namespace Closure

#endif // CLOSURE_RELAXATION_HPP_
