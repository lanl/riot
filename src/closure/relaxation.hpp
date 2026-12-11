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

namespace relaxation_impl {
using RiotLimits::MAX_MATERIALS;

KOKKOS_INLINE_FUNCTION bool ValidVolumeFraction(const Real alpha) {
  return alpha > 0.0 && alpha <= 1.0;
}

enum class SolveResult { converged, bisected, failed };
enum class VolumeResult { root, full, failed };

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::WorkPath
//! \brief Evaluate the pressure residual along the conservative work path at pi.
template <typename EOS_t, typename Lambda_t>
KOKKOS_INLINE_FUNCTION bool
WorkPath(const EOS_t &eos, Lambda_t &&lambda, const Real rhobar, const Real a_star,
         const Real e_star, const Real a, const Real pi, const Real weight, Real &p,
         Real &h, Real &Kh, Real &c) {
  const Real rho = rhobar / a;
  const Real sie = e_star - pi * (a - a_star) / rhobar;
  p = eos.PressureFromDensityInternalEnergy(rho, sie, lambda);
  const Real K = eos.BulkModulusFromDensityInternalEnergy(rho, sie, lambda);
  const Real G = eos.GruneisenParamFromDensityInternalEnergy(rho, sie, lambda);
  h = p - pi;
  Kh = K + (pi - p) * G;
  c = 1.0 + G * (1.0 - a_star / a);
  if (weight < 1.0) {
    if (!(K > 0.0)) return false;
    // Eq. (3), backward Euler: w (p - pi) = (1 - w) K (a - a_star) / a.
    // Evaluate K at every iterate, holding it fixed only in the Jacobian.
    h = weight * h - (1.0 - weight) * K * ((a - a_star) / a);
    Kh = weight * Kh + (1.0 - weight) * K * (a_star / a);
    c *= weight;
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  VolumeResult Closure::relaxation_impl::VolumeCurve
//! \brief Solves h(a, pi) = 0 for a at fixed pi. Bracket the root by doubling or halving
//! a, then use Newton steps inside the bracket and bisection otherwise.
template <typename EOS_t, typename Lambda_t>
KOKKOS_INLINE_FUNCTION VolumeResult VolumeCurve(const EOS_t &eos, Lambda_t &&lambda,
                                                const Real rhobar, const Real a_star,
                                                const Real e_star, const Real pi,
                                                const Real weight, const Real tol,
                                                const int max_iter, Real &a) {
  constexpr Real eps = std::numeric_limits<Real>::epsilon();
  Real p, h, Kh, c;
  auto evaluate = [&](const Real volume) {
    return WorkPath(eos, lambda, rhobar, a_star, e_star, volume, pi, weight, p, h, Kh, c);
  };
  if (!evaluate(a)) return VolumeResult::failed;
  if (Kh > 0.0 && std::abs(h) <= tol * Kh) return VolumeResult::root;

  // Bracket [lo, hi] with h(lo) >= 0 >= h(hi)
  Real lo = a, hi = a;
  const bool up = (h > 0.0);
  for (int it = 0;; it++) {
    if (it == max_iter) return VolumeResult::failed;
    if (up && hi >= 1.0) return VolumeResult::full;
    const Real a_try = up ? std::min(2.0 * hi, 1.0) : 0.5 * lo;
    if (a_try == 0.0) return VolumeResult::failed;
    if (!evaluate(a_try)) return VolumeResult::failed;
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
    if (!evaluate(a)) return VolumeResult::failed;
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
//! \fn  SolveResult Closure::relaxation_impl::PressureRelaxation
//! \brief Solves backward-Euler pressure relaxation (weight = dt / (tau_p + dt))
//! or pressure equilibrium (weight = 1) for n materials
//! with masses rhobar, volume fractions a_star (summing to one) and specific internal
//! energies e_star. Returns the volume fractions alpha (summing to one), the changes de
//! of the partial internal energies rhobar*e (summing to zero) and the pressure pi.
//! Newton's method on the arrow system, with bisection on pi as the fallback.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION SolveResult PressureRelaxation(
    const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
    const Real *rhobar, const Real *a_star, const Real *e_star, const Real weight,
    const Real tol, const int max_iter, Real *alpha, Real *de, Real &pi) {
  constexpr Real eps = std::numeric_limits<Real>::epsilon();
  std::array<Real, MAX_MATERIALS> p, h, Kh, c, da;

  // Advected pressures, the bracket I, and the Miller-Puckett starting pressure.
  Real lo = std::numeric_limits<Real>::max();
  Real hi = std::numeric_limits<Real>::lowest();
  for (int m = 0; m < n; m++) {
    alpha[m] = a_star[m];
    const Real rho = rhobar[m] / a_star[m];
    p[m] = eos[m].PressureFromDensityInternalEnergy(rho, e_star[m], lambda[m]);
    Kh[m] = eos[m].BulkModulusFromDensityInternalEnergy(rho, e_star[m], lambda[m]);
    lo = std::min(lo, p[m]);
    hi = std::max(hi, p[m]);
  }
  Real num = 0.0, den = 0.0;
  bool mp_ok = true;
  for (int m = 0; m < n; m++) {
    if (!(Kh[m] > 0.0)) {
      mp_ok = false;
      break;
    }
    num += a_star[m] * p[m] / Kh[m];
    den += a_star[m] / Kh[m];
  }
  pi = mp_ok && den > 0.0 ? num / den : 0.5 * (lo + hi);
  if (!(pi >= lo && pi <= hi)) pi = 0.5 * (lo + hi);

  // Newton on (alpha, pi)
  const Real g_tol = 4.0 * n * eps;
  bool done = false;
  for (int it = 0; it < max_iter; it++) {
    bool ok = true;
    Real res = 0.0, Khmax = 0.0, g = -1.0;
    for (int m = 0; m < n; m++) {
      if (!WorkPath(eos[m], lambda[m], rhobar[m], a_star[m], e_star[m], alpha[m], pi,
                    weight, p[m], h[m], Kh[m], c[m]) ||
          !(Kh[m] > 0.0)) {
        ok = false;
        break;
      }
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
    if (sc == 0.0) break;
    const Real dpi = std::min(std::max(pi + sh / sc, lo), hi) - pi;
    bool accept = true;
    bool stalled = std::abs(dpi) <= eps * (std::abs(pi) + Khmax);
    for (int m = 0; m < n; m++) {
      da[m] = alpha[m] / Kh[m] * (h[m] - c[m] * dpi);
      accept = accept && (alpha[m] + da[m] > 0.0);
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
                                    pi, weight, tol, max_iter, alpha[m]);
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
//! \fn  bool Closure::relaxation_impl::ThermalRelaxation
//! \brief Apply pairwise heat exchanges at the incoming material volumes.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
ThermalRelaxation(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
                  const Real *mass, const Real *alpha, const Real *sie, const Real weight,
                  Real *thermal_sie, Real *temperature, Real *capacity, Real *de) {
  Real sum_capacity = 0.0;
  for (int m = 0; m < n; ++m) {
    const Real rho = mass[m] / alpha[m];
    temperature[m] = eos[m].TemperatureFromDensityInternalEnergy(rho, sie[m], lambda[m]);
    capacity[m] =
        mass[m] * eos[m].SpecificHeatFromDensityInternalEnergy(rho, sie[m], lambda[m]);
    if (!(capacity[m] > 0.0)) return false;
    sum_capacity += capacity[m];
    de[m] = 0.0;
  }
  const Real factor = weight / sum_capacity;
  for (int m = 0; m < n; ++m) {
    for (int q = m + 1; q < n; ++q) {
      const Real heat =
          factor * capacity[m] * capacity[q] * (temperature[q] - temperature[m]);
      de[m] += heat;
      de[q] -= heat;
    }
    thermal_sie[m] = sie[m] + de[m] / mass[m];
  }
  return true;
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
