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

// Relax advances material volumes, masses and energies. SolveOrdered selects
// starts for CoupledAttempt. StoredRoot checks the state after EOS inversion.

#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <type_traits>
#include <vector>

#include <parthenon/package.hpp>
#include <singularity-eos/eos/eos.hpp>
#include <singularity-utils/robust_utils.hpp>
#include <singularity-utils/root-finding-1d/root_finding.hpp>

#include "closure/closure.hpp"
#include "closure/fallbacks.hpp"
#include "closure/relaxation.hpp"
#include "hydro/hydro.hpp"
#include "ionization/ionization.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/pte_closure.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "resistivity/resistivity.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;
using RiotLimits::MAX_MATERIALS;

namespace Closure {

namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace ccmat = cell_variables::cell_averaged::mat;
namespace cm = cell_variables::material_averaged;
using MaterialArray = std::array<Real, MAX_MATERIALS>;

namespace relaxation_impl {

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::ValidVolumeFraction
//! \brief Check that an active volume fraction lies in (0, 1].
KOKKOS_INLINE_FUNCTION bool ValidVolumeFraction(const Real alpha) {
  return alpha > 0.0 && alpha <= 1.0;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::relaxation_impl::ElectronShares
//! \brief Solve for the common electron temperature and return it or T_fail.
//! Share the energy residual by heat capacity so the shares sum to u_e.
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

  MaterialArray c;
  Real resid = u_e, csum = 0.0;
  for (int m = 0; m < n; m++) {
    const Real rho_m = rhobar[m] / alpha[m];
    s[m] =
        rhobar[m] * eos_e[m].InternalEnergyFromDensityTemperature(rho_m, T_e, lambda[m]);
    c[m] = rhobar[m] * eos_e[m].SpecificHeatFromDensityTemperature(rho_m, T_e, lambda[m]);
    resid -= s[m];
    csum += c[m];
  }
  for (int m = 0; m < n; m++)
    s[m] += resid * ((csum > 0.0) ? c[m] / csum : Real(1.0) / n);
  return T_e;
}

namespace {
constexpr Real eps = std::numeric_limits<Real>::epsilon();

//! \brief Outcome of the pressure-work predictor for one material.
enum class VolumeResult { root, full, failed };

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::relaxation_impl::WorkBulk
//! \brief Estimate the bulk modulus for the pressure-work predictor.
//! Use the first temperature row below the cold curve. The final stability
//! check still uses the native energy inversion.
template <typename EOS, typename Lambda>
KOKKOS_INLINE_FUNCTION Real WorkBulk(const EOS &eos, Lambda &&lambda, Real rho, Real e) {
#ifdef SPINER_USE_HDF
  if (eos.template IsType<singularity::SpinerEOSDependsRhoT>()) {
    if (e <= eos.MinInternalEnergyFromDensity(rho, lambda))
      return eos.BulkModulusFromDensityTemperature(rho, eos.MinimumTemperature(), lambda);
  }
#endif
  return eos.BulkModulusFromDensityInternalEnergy(rho, e, lambda);
}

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
  const Real K = WorkBulk(eos, lambda, rho, sie);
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
    if (a_try == 0.0 || !evaluate(a_try)) return VolumeResult::failed;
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
    if (h > 0.0)
      lo = a;
    else
      hi = a;
    if (hi - lo <= eps * hi) return VolumeResult::root;
    const Real a_new = (Kh > 0.0) ? a + a * h / Kh : lo;
    a = (a_new > lo && a_new < hi) ? a_new : 0.5 * (lo + hi);
  }
  return VolumeResult::failed;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::PredictPressureWork
//! \brief Predict alpha, conservative work increments and interface pressure.
//! Use Newton on the arrow system, then pressure bisection if needed.
//! This only seeds the coupled solve, including at pressure equilibrium.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
PredictPressureWork(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
                    const Real *rhobar, const Real *a_star, const Real *e_star,
                    const Real weight, const Real tol, const int max_iter, Real *alpha,
                    Real *de, Real &pi) {
  MaterialArray p, h, Kh, c, da;

  // Advected pressures, the bracket I, and the Miller-Puckett starting pressure.
  Real lo = std::numeric_limits<Real>::max();
  Real hi = std::numeric_limits<Real>::lowest();
  for (int m = 0; m < n; m++) {
    alpha[m] = a_star[m];
    const Real rho = rhobar[m] / a_star[m];
    p[m] = eos[m].PressureFromDensityInternalEnergy(rho, e_star[m], lambda[m]);
    Kh[m] = WorkBulk(eos[m], lambda[m], rho, e_star[m]);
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
    for (int m = 0; m < n; m++)
      alpha[m] += da[m];
  }

  // Bisection on pi, with alpha_m(pi) from the volume curves.  The strain residuals are
  // then at most tol, so the outer test is |sum alpha - 1| <= tol, which the final
  // renormalization removes.
  if (!done) {
    for (int m = 0; m < n; m++)
      alpha[m] = a_star[m];
    for (int it = 0; it < max_iter && !done; it++) {
      pi = 0.5 * (lo + hi);
      Real g = -1.0;
      bool full = false;
      for (int m = 0; m < n; m++) {
        const auto vr = VolumeCurve(eos[m], lambda[m], rhobar[m], a_star[m], e_star[m],
                                    pi, weight, tol, max_iter, alpha[m]);
        if (vr == VolumeResult::failed) return false;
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
    if (!done) return false;
  }

  // Work increments that sum to zero, then a final renormalization
  Real sda = 0.0;
  for (int m = 0; m < n; m++)
    sda += alpha[m] - a_star[m];
  Real asum = 0.0;
  for (int m = 0; m < n; m++) {
    const Real dam = (alpha[m] - a_star[m]) - a_star[m] * sda;
    alpha[m] = a_star[m] + dam;
    de[m] = -pi * dam;
    asum += alpha[m];
  }
  for (int m = 0; m < n; m++) {
    alpha[m] /= asum;
    if (!(alpha[m] > 0.0)) return false;
  }
  return true;
}

//----------------------------------------------------------------------------------------
namespace coupled {

//! \brief An increment after eliminating the material block, c + p * d_pi + t * d_theta.
struct Response {
  Real c, p, t;

  //! \brief Evaluate the increment for the two multiplier changes.
  KOKKOS_INLINE_FUNCTION Real operator()(Real dp, Real dt) const {
    return c + p * dp + t * dt;
  }
};

//! \brief Thermodynamic properties at one trial state.
struct State {
  Real e, T, p, cv, K;

  //! \brief Check the EOS outputs and any required stiffness.
  KOKKOS_INLINE_FUNCTION bool valid(bool require_stiffness) const {
    // Combine the EOS output checks without short-circuiting each field.
    bool ok = T > 0.0 && cv > 0.0 && (!require_stiffness || K > 0.0);
    ok &= Kokkos::isfinite(T);
    ok &= Kokkos::isfinite(cv);
    ok &= Kokkos::isfinite(K);
    ok &= Kokkos::isfinite(e);
    ok &= Kokkos::isfinite(p);
    return ok;
  }
};

//----------------------------------------------------------------------------------------
//! \fn  State Closure::relaxation_impl::coupled::Evaluate
//! \brief Evaluate the EOS at a trial density and temperature or specific energy.
template <typename EOS, typename Lambda>
KOKKOS_INLINE_FUNCTION State Evaluate(const EOS &eos, Lambda &&lambda, Real rho, Real x,
                                      bool use_T, bool table_only) {
  State s{x, x, 0.0, 0.0, 0.0};
  if (!(Kokkos::isfinite(rho) && Kokkos::isfinite(x))) return s;
  // Dispatch once. The tabular FillEos shares the lookup across all outputs.
  eos.EvaluateDevice([&](const auto &model) {
#ifdef SPINER_USE_HDF
    using Model = std::decay_t<decltype(model)>;
    if constexpr (std::is_same_v<Model, singularity::SpinerEOSDependsRhoT> ||
                  std::is_same_v<Model, singularity::SpinerEOSDependsRhoSie>) {
      if constexpr (std::is_same_v<Model, singularity::SpinerEOSDependsRhoSie>) {
        // A rho-e lookup otherwise extrapolates in log energy. Reject the
        // trial before calling FillEos, leaving the state invalid.
        if (!(x >= model.MinimumInternalEnergy() && x <= model.MaximumInternalEnergy()))
          return;
      } else if (use_T) {
        // Reject out-of-grid trials before FillEos. The cold extension
        // can return an infinite bulk modulus even at finite rho and T.
        if (!(x >= model.TMin() && (!table_only || x <= model.TMax()))) return;
      } else if (!(x >= model.MinInternalEnergyFromDensity(rho, lambda))) {
        return;
      }
      namespace q = singularity::thermalqs;
      constexpr auto outputs = q::pressure | q::specific_heat | q::bulk_modulus;
      model.FillEos(rho, s.T, s.e, s.p, s.cv, s.K,
                    outputs | (use_T ? q::specific_internal_energy : q::temperature),
                    lambda);
      if constexpr (std::is_same_v<Model, singularity::SpinerEOSDependsRhoT>) {
        if (use_T) return;
        if (table_only && s.T > model.TMax()) {
          s.cv = 0;
          return;
        }
        // FillEos reclassifies the inverted temperature. At the cold
        // boundary this can differ from the native stored-energy branch.
        if (s.T <= model.TMin()) {
          s.cv = model.SpecificHeatFromDensityInternalEnergy(rho, x, lambda);
          // Spiner floors unresolved cold-curve slopes. The native bulk
          // modulus can be undefined when formed from that derivative.
          if (!(s.cv > singularity::robust::EPS())) {
            s.cv = 0;
            return;
          }
          s.p = model.PressureFromDensityInternalEnergy(rho, x, lambda);
          s.K = model.BulkModulusFromDensityInternalEnergy(rho, x, lambda);
        }
      }
    } else
#endif
    {
      s.T = model.TemperatureFromDensityInternalEnergy(rho, x, lambda);
      s.p = model.PressureFromDensityInternalEnergy(rho, x, lambda);
      s.cv = model.SpecificHeatFromDensityInternalEnergy(rho, x, lambda);
      s.K = model.BulkModulusFromDensityInternalEnergy(rho, x, lambda);
    }
  });
  return s;
}

//! \brief Derivatives for the stability checks on a Newton trial and a state
//! reconstructed after storage. The latter may sit across a table knot.
struct MaterialJacobian {
  Real ev, et, pv, pt, Kv, Kt;
  Real fv, ft, rv, rt, rp, det;
};

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::coupled::Linearize
//! \brief Form the material Jacobian and check local stability.
template <typename EOS, typename Lambda>
KOKKOS_INLINE_FUNCTION bool Linearize(const EOS &eos, Lambda &&lambda, const State &s,
                                      Real a, Real b, Real a0, Real cv, Real wp, Real wT,
                                      Real P, Real z, bool use_T, bool table_only,
                                      MaterialJacobian &J) {
  auto &[ev, et, pv, pt, Kv, Kt, fv, ft, rv, rt, rp, det] = J;
  const Real rho = b / a, strain = (a - a0) / a;
  const Real h = Kokkos::sqrt(std::numeric_limits<Real>::epsilon());
  Real Tv, Tt;
  if (eos.template IsType<singularity::IdealGas>()) {
    ev = Tv = 0.0;
    et = 1.0;
    Tt = 1.0 / s.cv;
    pv = -s.p / a;
    pt = s.p / z;
    Kv = -s.K / a;
    Kt = s.K / z;
  } else {
    // Differentiate the actual interpolants, including the rate coefficient K.
    if (wp > 0) {
      const Real dv = b / (a * (1 - h)) <= eos.MaximumDensity() ? -h * a : h * a;
      const auto v = Evaluate(eos, lambda, b / (a + dv), z, use_T, table_only);
      if (!v.valid(true)) return false;
      ev = (v.e - s.e) / dv;
      Tv = (v.T - s.T) / dv;
      pv = (v.p - s.p) / dv;
      Kv = (v.K - s.K) / dv;
    }
    Real dz = h * (use_T ? s.T : std::max(std::abs(z), s.cv * s.T));
    auto t = Evaluate(eos, lambda, rho, z + dz, use_T, table_only);
    if (!t.valid(wp > 0)) {
      // Backward difference at the upper table boundary.
      dz = -dz;
      t = Evaluate(eos, lambda, rho, z + dz, use_T, table_only);
      if (!t.valid(wp > 0)) return false;
    }
    et = (t.e - s.e) / dz;
    Tt = (t.T - s.T) / dz;
    pt = (t.p - s.p) / dz;
    Kt = (t.K - s.K) / dz;
  }
  if (!(Tt > 0 && et > 0)) return false;
  rt = (1 - wT) * et + wT * cv * Tt;
  if (wp == 0) {
    // At fixed volume the first equation is simply da = 0. Neither
    // compressibility nor isothermal stiffness enters the heat solve.
    ev = ft = rv = rp = 0;
    fv = 1;
    det = rt;
    return rt > 0 && Kokkos::isfinite(rt);
  }
  // A clipped adiabatic bulk modulus alone cannot exclude a spinodal.
  if (!(pv * Tt - pt * Tv < 0.0)) return false;

  // Differentiate a*f, then divide through by a. This removes the 1/a
  // pole of a gas at small volume fractions.
  fv = (1 - wp) * (s.K / a + strain * Kv) + wp * ((P - s.p) / a - pv);
  ft = (1 - wp) * strain * Kt - wp * pt;
  rv = (1 - wT) * (ev + P / b) + wT * cv * Tv;
  rp = (1 - wT) * (a - a0) / b;
  // det/rt is the effective stiffness along the heat row. Retain
  // the compressive branch when the rate equation has two volume roots.
  det = fv * rt - ft * rv;
  return rt > 0 && det > 0 && Kokkos::isfinite(det);
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::coupled::StoredRoot
//! \brief Reconstruct both multipliers and verify the stored (rho,e) state.
//! Inversion can select a different branch near a cold curve. The allowance
//! for inversion error leaves the Newton and conservation tolerances intact.
template <typename EosIndexer, typename LambdaIndexer>
KOKKOS_INLINE_FUNCTION bool
StoredRoot(int n, const EosIndexer &eos, const LambdaIndexer &lambda, const Real *mass,
           const Real *a0, const Real *e0, const Real *cv, Real wp, Real wT,
           const Real *alpha, Real *sie, const Real *x, bool table_only,
           Response *scratch, Real &offset) {
  // A one-ulp pressure shift can dominate a trace phase residual.
  // Accumulate the means in extended precision where available.
  long double S = 0, SP = 0, C = 0, CT = 0, volume = 0;
  Real u = 0, scale = 0;
  for (int m = 0; m < n; ++m) {
    const Real a = alpha[m], b = mass[m], rho = b / a;
    if (!(ValidVolumeFraction(a) && rho >= eos[m].MinimumDensity() &&
          rho <= eos[m].MaximumDensity()))
      return false;
    auto s = Evaluate(eos[m], lambda[m], rho, sie[m], false, table_only);
    if (!s.valid(wp > 0)) return false;
#ifdef SPINER_USE_HDF
    // When a cold curve dominates e, adjacent floating-point energies
    // may resolve T differently. Choose the closest inverse within two
    // ulps, then check conservation and both equations on that state.
    if (x && eos[m].template IsType<singularity::SpinerEOSDependsRhoT>() &&
        std::abs(s.T - x[m]) > 1.e-10 * x[m]) {
      const Real original = sie[m];
      for (int sign = -1; sign <= 1; sign += 2) {
        Real e = original;
        for (int k = 0; k < 2; ++k) {
          e = Kokkos::nextafter(e, sign * std::numeric_limits<Real>::max());
          auto next = Evaluate(eos[m], lambda[m], rho, e, false, table_only);
          if (next.valid(wp > 0) && std::abs(next.T - x[m]) < std::abs(s.T - x[m])) {
            sie[m] = e;
            s = next;
          }
        }
      }
    }
#endif
    u += b * (sie[m] - e0[m]);
    scale += b * (std::abs(sie[m]) + std::abs(e0[m]));
    if (!(s.T >= eos[m].MinimumTemperature())) return false;
    volume += a;
    scratch[m] = {s.K, s.p, s.T};
    if (wp > 0) {
      if (!(rho >= eos[m].RhoPmin(s.T))) return false;
      S += a / s.K;
      SP += s.p * a / s.K;
    }
    C += b * cv[m];
    CT += b * cv[m] * s.T;
  }
  if (!(std::abs(volume - 1) <= 4 * n * eps && (wp == 0 || S > 0) && C > 0 &&
        Kokkos::isfinite(Real(S)) && Kokkos::isfinite(Real(C)) &&
        Kokkos::isfinite(scale) && std::abs(u) <= 4 * n * eps * scale))
    return false;
  const Real P = wp > 0 ? SP / S : 0;
  const long double mean = CT / C;
  if (!Kokkos::isfinite(P) || !Kokkos::isfinite(Real(mean))) return false;
  constexpr Real limit = std::max(Real(1.e-9), Real(32) * eps);
  for (int m = 0; m < n; ++m) {
    const Real a = alpha[m], da = a - a0[m];
    const auto [K, p, T] = scratch[m];
    const Real f = wp > 0 ? wp * (p - P) / K - (1 - wp) * da / a : -da / a;
    const Real heat = sie[m] - e0[m] + P * da / mass[m];
    const Real g = ((1 - wT) * heat / cv[m] + wT * (T - mean)) / T;
    if (!(std::abs(f) < .5 * limit)) return false;
    if (!(std::abs(g) < limit)) {
      if (wT == 1) offset = T - mean;
      return false;
    }
    bool use_T = false;
#ifdef SPINER_USE_HDF
    use_T = eos[m].template IsType<singularity::SpinerEOSDependsRhoT>();
#endif
    // For a rho-T inversion use the actual forward interpolant as the
    // base of the finite differences, including its rounded energy.
    if (!x || (use_T && x[m] != T)) {
      const Real z = use_T ? T : sie[m];
      const auto state = Evaluate(eos[m], lambda[m], mass[m] / a, z, use_T, table_only);
      MaterialJacobian J;
      if (!state.valid(wp > 0) || !Linearize(eos[m], lambda[m], state, a, mass[m], a0[m],
                                             cv[m], wp, wT, P, z, use_T, table_only, J))
        return false;
    }
  }
  return true;
}

} // namespace coupled

//! \brief Initial guess and retry strategy for a coupled solve.
enum class CoupledStart {
  incoming,
  isotherm,
  rate,
  work,
  warm,
  thermal,
  balanced,
  isochoric,
  heated,
  compensated
};

//! \brief These quantities are fixed for every restart and pressure-weight retry.
struct Incoming {
  MaterialArray T, cv;
  std::array<bool, MAX_MATERIALS> rhoT;
  Real capacity, pi, theta;
  bool tabular = false, all_rhoT = true, pressure_scale = false;
};

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::PrepareIncoming
//! \brief Compute the incoming properties shared by all solve attempts.
template <typename EosIndexer, typename LambdaIndexer>
KOKKOS_INLINE_FUNCTION bool PrepareIncoming(int n, const EosIndexer &eos,
                                            const LambdaIndexer &lambda, const Real *mass,
                                            const Real *a0, const Real *e0, Real wp,
                                            Real wT, bool table_only, Incoming &in) {
  // For the initial pressure, use a(P) = a0*p0/P for a gas at fixed T
  // and a(P) = a0 + a0*(p0-P)/K0 otherwise. Summing gives a quadratic
  // with a positive root even for a trace of gas in a solid under tension.
  Real gas_volume = 0.0, gas_pv = 0.0;
  Real excess = 0.0, compliance = 0.0, theta = 0.0, capacity = 0.0;
  in.pressure_scale = wp > 0;
  for (int m = 0; m < n; ++m) {
    if (!(mass[m] > 0.0 && ValidVolumeFraction(a0[m]))) return false;
    const Real rho = mass[m] / a0[m];
    if (!(rho >= eos[m].MinimumDensity() && rho <= eos[m].MaximumDensity())) return false;
    const auto s = coupled::Evaluate(eos[m], lambda[m], rho, e0[m], false, table_only);
    if (!s.valid(false)) return false;
    // Only compressive materials contribute to the initial pressure
    // estimate. A finite nonpositive modulus is a valid incoming state.
    in.pressure_scale &= s.K > 0;
    if (wp > 0 && s.K > 0) {
      if (eos[m].template IsType<singularity::IdealGas>()) {
        gas_volume += a0[m];
        gas_pv += a0[m] * s.p;
      } else {
        excess += (a0[m] / s.K) * s.p;
        compliance += a0[m] / s.K;
      }
    }
    theta += mass[m] * s.cv * s.T;
    capacity += mass[m] * s.cv;
    in.cv[m] = s.cv;
    in.T[m] = s.T;
#ifdef SPINER_USE_HDF
    in.rhoT[m] = eos[m].template IsType<singularity::SpinerEOSDependsRhoT>();
    in.tabular |=
        in.rhoT[m] || eos[m].template IsType<singularity::SpinerEOSDependsRhoSie>();
    in.all_rhoT &= in.rhoT[m];
#else
    in.rhoT[m] = false;
    in.all_rhoT = false;
#endif
  }
  Real pi = 0.0;
  if (wp > 0.0) {
    if (gas_volume > 0.0) {
      const Real d = excess - gas_volume;
      const Real disc = Kokkos::sqrt(d * d + 4 * compliance * gas_pv);
      pi = d < 0.0 ? 2 * gas_pv / (disc - d) : (disc + d) / (2 * compliance);
    } else if (compliance > 0) {
      pi = excess / compliance;
    }
  }
  in.pi = pi;
  in.theta = wT * theta / capacity;
  in.capacity = capacity;
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::PredictTemperature
//! \brief Estimate a common temperature at fixed volumes, including sharp Cv peaks.
template <typename EosIndexer, typename LambdaIndexer>
KOKKOS_INLINE_FUNCTION bool
PredictTemperature(int n, const EosIndexer &eos, const LambdaIndexer &lambda,
                   const Real *mass, const Real *a0, const Real *e0, const Real *T,
                   bool table_only, Real &temperature) {
  Real lo = std::numeric_limits<Real>::max(), hi = 0., floor = 0., ceiling = lo;
  for (int m = 0; m < n; ++m) {
    lo = std::min(lo, T[m]);
    hi = std::max(hi, T[m]);
    floor = std::max(floor, eos[m].MinimumTemperature());
#ifdef SPINER_USE_HDF
    if (table_only)
      eos[m].EvaluateDevice([&](const auto &model) {
        if constexpr (std::is_same_v<std::decay_t<decltype(model)>,
                                     singularity::SpinerEOSDependsRhoT>)
          ceiling = std::min(ceiling, model.TMax());
      });
#endif
  }
  lo = std::max(lo, floor);
  hi = std::min(hi, ceiling);
  if (lo > hi) return false;
  // Interpolated energy is affine in log(T) inside a grid interval.
  // Finish with bracketed secant steps to preserve cold equilibria.
  Real left = 0., right = 0., mid = lo;
  for (int j = 0; j < 20; ++j) {
    mid = j >= 16 && left < 0 && right > 0
              ? lo * Kokkos::exp(Kokkos::log(hi / lo) * (-left / (right - left)))
              : Kokkos::sqrt(lo) * Kokkos::sqrt(hi);
    mid = std::clamp(mid, lo, hi);
    Real d = 0;
    for (int m = 0; m < n; ++m) {
      const Real r = mass[m] / a0[m];
      d += mass[m] *
           (eos[m].InternalEnergyFromDensityTemperature(r, mid, lambda[m]) - e0[m]);
    }
    if (!Kokkos::isfinite(d)) return false;
    if (d == 0 || mid == lo || mid == hi) break;
    if (d > 0) {
      hi = mid;
      right = d;
    } else {
      lo = mid;
      left = d;
    }
  }
  temperature = mid;
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::PredictVolumes
//! \brief Estimate volume fractions from the predicted isotherms.
template <typename EosIndexer, typename LambdaIndexer>
KOKKOS_INLINE_FUNCTION bool
PredictVolumes(CoupledStart start, int n, const EosIndexer &eos,
               const LambdaIndexer &lambda, const Real *mass, const Real *a0,
               const Incoming &in, Real wp, Real wT, Real theta, Real &pi, Real *alpha,
               Real *x) {
  const bool balanced = start == CoupledStart::balanced;
  MaterialArray rho_min;
  // Bracket the stiff part of the predicted isotherms. All restarts use
  // the original a0, e0 and incoming heat capacities in the residuals.
  Real low = std::numeric_limits<Real>::max(), high = std::numeric_limits<Real>::lowest();
  Real min_pressure = high;
  constexpr int max_depth = 16;
  int predictor_steps = 8;
  for (int m = 0; m < n; ++m) {
    const auto &q = eos[m];
    // More bisections for wide grids. Aim to resolve 1/128 of the
    // lowest density across the interval, capped for very dilute gases.
    while (predictor_steps < max_depth &&
           (q.MaximumDensity() - q.MinimumDensity()) * 128 >
               (1 << predictor_steps) * q.MinimumDensity())
      ++predictor_steps;
    const Real rho = mass[m] / a0[m];
    Real T = (1 - wT) * in.T[m] + theta;
#ifdef SPINER_USE_HDF
    // Only the predictor calls the auxiliary rho-T table for a rho-e EOS.
    // Its temperature range can differ from that of the native energy grid.
    q.EvaluateDevice([&](const auto &model) {
      using Model = std::decay_t<decltype(model)>;
      if constexpr (std::is_same_v<Model, singularity::SpinerEOSDependsRhoSie> ||
                    std::is_same_v<Model, singularity::SpinerEOSDependsRhoT>) {
        T = std::clamp(T, model.TMin(), model.TMax());
      }
    });
#endif
    x[m] = T;
    rho_min[m] = std::max(rho * eps, std::max(q.MinimumDensity(), q.RhoPmin(T)));
    if (!(rho_min[m] < q.MaximumDensity() && T > 0)) return false;
    const Real p = q.PressureFromDensityTemperature(rho, T, lambda[m]);
    low = std::min(low, p);
    high = std::max(high, p);
    min_pressure = std::max(min_pressure,
                            q.PressureFromDensityTemperature(rho_min[m], T, lambda[m]));
  }
  low = std::max(low, min_pressure);
  if (!(low <= high)) return false;

  // Adjacent pressure trials often follow the same density bisections.
  // Reuse only the identical prefix of each path. The first change in
  // direction invalidates every subsequent cached EOS evaluation.
  struct Path {
    Real pressure[max_depth], bulk[max_depth];
    unsigned right = 0;
    int count = 0;
  };
  std::array<Path, MAX_MATERIALS> paths;
  const bool rate =
      start == CoupledStart::rate || (wp < 1 && start == CoupledStart::compensated);
  Real sum = 0.;
  for (int j = 0; j < predictor_steps; ++j) {
    // A wide table can put the true density well outside an
    // eightfold compression. The energy-balanced restart brackets
    // the entire stable isotherm in log density and positive pressure.
    pi = balanced && low > 0 ? Kokkos::sqrt(low) * Kokkos::sqrt(high) : .5 * (low + high);
    // Use partial density brackets to determine the sign of sum(a)-1.
    // Refine ambiguous decisions and the last trial to full resolution.
    const bool last = j + 1 == predictor_steps;
    int depth = last ? predictor_steps : std::min(j + 3, predictor_steps);
    for (;;) {
      sum = 0.;
      Real upper = 0.;
      for (int m = 0; m < n; ++m) {
        const auto &q = eos[m];
        Real lo = rho_min[m],
             hi = balanced ? q.MaximumDensity()
                           : std::min(q.MaximumDensity(), 8 * (mass[m] / a0[m]));
        if (!(hi > lo)) return false;
        auto &path = paths[m];
        for (int k = 0; k < depth; ++k) {
          const Real mid =
              balanced ? Kokkos::sqrt(lo) * Kokkos::sqrt(hi) : (lo + hi) * .5;
          const unsigned bit = 1u << k;
          if (k == path.count) {
            path.pressure[k] = q.PressureFromDensityTemperature(mid, x[m], lambda[m]);
            if (rate)
              path.bulk[k] = q.BulkModulusFromDensityTemperature(mid, x[m], lambda[m]);
            ++path.count;
          }
          Real f = path.pressure[k] - pi;
          if (rate) f = wp * f - (1 - wp) * path.bulk[k] * (1 - mid * a0[m] / mass[m]);
          const bool right = f < 0;
          if (right != bool(path.right & bit)) {
            path.count = k + 1;
            path.right ^= bit;
          }
          if (right)
            lo = mid;
          else
            hi = mid;
        }
        auto fraction = [&](Real r) {
          return rate ? mass[m] / r : a0[m] + wp * (mass[m] / r - a0[m]);
        };
        alpha[m] = fraction(hi);
        sum += alpha[m];
        upper += fraction(lo);
        if (!last && sum > 1.) break;
      }
      if (depth == predictor_steps || sum > 1. || upper <= 1.) break;
      depth = predictor_steps;
    }
    if (sum > 1)
      low = pi;
    else
      high = pi;
  }
  for (int m = 0; m < n; ++m) {
    alpha[m] /= sum;
    const Real rho = mass[m] / alpha[m];
    if (!(rho >= eos[m].MinimumDensity() && rho <= eos[m].MaximumDensity())) return false;
    if (!in.rhoT[m])
      x[m] = eos[m].InternalEnergyFromDensityTemperature(rho, x[m], lambda[m]);
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::CoupledAttempt
//! \brief Solve the coupled equations from one initial guess.
//! At the new volumes and temperatures solve, per material of mass b,
//!   (1-wp) K (a-a0)/a + wp (pi-p) = 0
//!   (1-wT) [e-e0 + pi (a-a0)/b] + cv0 (wT T - theta) = 0
//! together with sum a = 1 and sum b (e-e0) = 0. Thus theta is wT times the
//! capacity-weighted mean T, including in the wT -> 0 limit. At wT = 1 the
//! second row enforces common T directly. No division by a pressure or by 1-w.
//! The exchange coefficients use incoming capacities.
//! This makes the heat row monotone in T at fixed volume even near a cv peak.
//! Frozen heat retains only work. Frozen pressure fixes the volumes and pi = 0.
template <typename EosIndexer, typename LambdaIndexer>
KOKKOS_INLINE_FUNCTION bool
CoupledAttempt(const CoupledStart start, const int n, const EosIndexer &eos,
               const LambdaIndexer &lambda, const Real *mass, const Real *a0,
               const Real *e0, const Real wp, const Real wT, const Real tol,
               const int max_iter, Real *alpha, Real *sie, bool table_only,
               const Incoming &in) {
  using coupled::Evaluate;
  using coupled::Response;
  const Real h = Kokkos::sqrt(eps);
  // Weak exchange can leave volumes unchanged to working precision while
  // pi still affects work. Summing a*f/K gives the equivalent constraint
  // sum a (p-pi)/K = 0. Check volume independently at convergence.
  const bool pressure_row = wp > 0 && wp < Kokkos::sqrt(h);
  // Weak pressure exchange already uses the compensated step on every start.
  if (pressure_row && start == CoupledStart::compensated) return false;
  // At fixed volume an energy increment can be smaller than the error
  // of a round trip through the temperature table. On retry iterate in
  // the stored energy and obtain dT/de from the forward thermal slope.
  const bool isochoric =
      start == CoupledStart::isochoric || start == CoupledStart::heated;
  if (isochoric && wp != 0.) return false;
  MaterialArray x, da, dx;
  std::array<Response, MAX_MATERIALS> A, X;
  MaterialArray heat_slope, next_slope;

  const auto &cv = in.cv;
  const Real capacity = in.capacity;
  Real pi = wp > 0 ? in.pi : 0., theta = in.theta;
  for (int m = 0; m < n; ++m) {
    if (start != CoupledStart::warm) alpha[m] = a0[m];
    x[m] = in.rhoT[m] && !isochoric ? in.T[m] : e0[m];
  }
  if (start == CoupledStart::thermal || start == CoupledStart::balanced) {
    Real T;
    if (!in.all_rhoT ||
        !PredictTemperature(n, eos, lambda, mass, a0, e0, in.T.data(), table_only, T))
      return false;
    theta = wT * T;
    if (start == CoupledStart::thermal)
      for (int m = 0; m < n; ++m)
        x[m] = (1 - wT) * in.T[m] + theta;
  }

  auto heated_energy = [&](int m) { return e0[m] + cv[m] * (theta - wT * in.T[m]); };
  if (start == CoupledStart::heated) {
    // Recompute the thermal multiplier at the linearized energy estimate.
    Real sum = 0.;
    for (int m = 0; m < n; ++m) {
      x[m] = heated_energy(m);
      const auto s =
          Evaluate(eos[m], lambda[m], mass[m] / a0[m], x[m], false, table_only);
      if (!s.valid(wp > 0)) return false;
      sum += mass[m] * cv[m] * s.T;
    }
    theta = wT * sum / capacity;
  } else if (start == CoupledStart::warm || start == CoupledStart::work) {
    // Warm starts reuse a previous solution. The work predictor supplies
    // its own pressure and energy increments. Both still solve from e0.
    const bool warm = start == CoupledStart::warm;
    if (!warm) {
      for (int m = 0; m < n; ++m)
        x[m] = heated_energy(m);
      const Real seed_tol = std::max(tol, Kokkos::sqrt(h));
      if (!PredictPressureWork(n, eos, lambda, mass, a0, x.data(), wp, seed_tol, max_iter,
                               alpha, dx.data(), pi))
        return false;
    }
    Real S = 0., SP = 0.;
    theta = 0.;
    for (int m = 0; m < n; ++m) {
      if (!warm && !ValidVolumeFraction(alpha[m])) return false;
      const Real rho = mass[m] / alpha[m];
      const Real e = warm ? sie[m] : x[m] + dx[m] / mass[m];
      if (!warm && !(rho >= eos[m].MinimumDensity() && rho <= eos[m].MaximumDensity()))
        return false;
      const auto s = Evaluate(eos[m], lambda[m], rho, e, false, table_only);
      if (!s.valid(wp > 0)) return false;
      if (warm) {
        const Real weight = alpha[m] / s.K;
        S += weight;
        SP += weight * s.p;
      }
      theta += mass[m] * cv[m] * s.T;
      x[m] = in.rhoT[m] ? s.T : e;
    }
    if (warm) pi = SP / S;
    theta *= wT / capacity;
  } else if (start == CoupledStart::isotherm || start == CoupledStart::rate ||
             start == CoupledStart::compensated || start == CoupledStart::balanced) {
    if (!PredictVolumes(start, n, eos, lambda, mass, a0, in, wp, wT, theta, pi, alpha,
                        x.data()))
      return false;
  }

  // All starts enter the same Newton iteration.
  for (int m = 0; m < n; ++m)
    da[m] = dx[m] = 0.;
  Real dpi = 0.0, dtheta = 0.0, step = 1.0;
  Real previous = std::numeric_limits<Real>::infinity();
  Real previous_local = previous;
  bool previous_at_roundoff = false;
  const bool correct_heat = pressure_row || start == CoupledStart::compensated;
  int slow_steps = 0, projections = 0, roundings = 0;
  Real center = 0., radius = 0.;
  int blocked = -1;
  for (int it = 0; it < max_iter; ++it) {
    const Real P = pi + step * dpi, Q = theta + step * dtheta;
    Response volume{}, energy{};
    Real roundoff = 0.0, merit = 0.0, g = -1.0, u = 0.0, uscale = 0.0;
    Real correction = 0., local = 0., heat_capacity = 0.;
    bool common_T = wT == 1.;
    Real pressure_sum = 0., trial_compliance = 0., sensitivity = 0.;
    bool valid = Kokkos::isfinite(P) && Kokkos::isfinite(Q);
    bool done = true;
    // The heat row of an ideal gas is linear except for pi*a. Keep its
    // exact second-order term so the predicted work cannot cool a trace gas
    // through zero just because the pressure changes during expansion.
    auto trial = [&](int m) {
      const Real cross = eos[m].template IsType<singularity::IdealGas>()
                             ? (1 - wT) * step * dpi * da[m] / mass[m]
                             : 0;
      Real dz = step * (dx[m] - cross);
      // Account for rounding when a tiny proposed change in volume is
      // added to the stored fraction. Correct along the heat constraint,
      // using the derivative from the previous accepted Newton iterate.
      if (correct_heat && it > 0) {
        const Real dv = step * da[m];
        const Real actual = (alpha[m] + dv) - alpha[m];
        dz += heat_slope[m] * (dv - actual);
      }
      return x[m] + dz;
    };
    // When backtracking, check the offending material first. If it still
    // blocks the step we can skip all the other EOS calls. Accumulate the
    // Schur complement in the original order on valid trials.
    const int probe = blocked;
    blocked = -1;
    for (int j = probe > 0 ? -1 : 0; valid && j < n; ++j) {
      const int m = j < 0 ? probe : j;
      blocked = m;
      const Real a = alpha[m] + step * da[m], z = trial(m);
      if (!ValidVolumeFraction(a)) break;
      const Real b = mass[m], rho = b / a;
      const bool use_T = in.rhoT[m] && !isochoric;
      if (!(rho >= eos[m].MinimumDensity() && rho <= eos[m].MaximumDensity())) break;
      const auto s = Evaluate(eos[m], lambda[m], rho, z, use_T, table_only);
      if (!(s.valid(wp > 0) && (use_T || s.T >= eos[m].MinimumTemperature()) &&
            (wp == 0 || rho >= eos[m].RhoPmin(s.T))))
        break;

      const Real strain = (a - a0[m]) / a, dT = wT * s.T - Q;
      const Real work = P * (a - a0[m]) / b;
      const Real f = wp > 0 ? (1 - wp) * s.K * strain + wp * (P - s.p) : 0;
      const Real r = (1 - wT) * (s.e - e0[m] + work) + cv[m] * dT;
      const bool convert = isochoric && in.rhoT[m];
      const auto base =
          convert ? Evaluate(eos[m], lambda[m], rho, s.T, true, table_only) : s;
      coupled::MaterialJacobian J;
      if ((convert && !base.valid(wp > 0)) ||
          !coupled::Linearize(eos[m], lambda[m], base, a, b, a0[m], cv[m], wp, wT, P,
                              convert ? s.T : z, use_T || convert, table_only, J))
        break;
      blocked = -1;
      // A heat-only predictor for a pressure retry can keep the K/a scaling
      // of the pressure row when the incoming mixture is compressive.
      // Changing its rounding can move a cold restart across a table knot.
      if (wp == 0 && in.pressure_scale && s.K > 0) {
        const Real scale = s.K / a, scaled_det = scale * J.rt;
        if (scaled_det >= std::numeric_limits<Real>::min() &&
            Kokkos::isfinite(scaled_det)) {
          J.fv = scale;
          J.det = scaled_det;
        }
      }
      if (convert) {
        // At wp = 0 the pressure row gives da = 0 identically. Only the
        // thermal column of the local and global energy rows changes.
        J.rt /= J.et;
        J.det /= J.et;
        J.et = 1.;
      }
      const auto &[ev, et, pv, pt, Kv, Kt, fv, ft, rv, rt, rp, det] = J;
      if (j < 0) continue;
      if (correct_heat) next_slope[m] = rv / rt;
      // Solve the two local rows for (delta a, delta x), then accumulate
      // the volume and energy rows of the 2 x 2 Schur complement.
      A[m] = {(ft * r - rt * f) / det, (ft * rp - rt * wp) / det, -ft * cv[m] / det};
      X[m] = {(rv * f - fv * r) / det, (rv * wp - fv * rp) / det, fv * cv[m] / det};
      if (pressure_row) {
        const Real zeta = (s.p - P) / s.K;
        const Real w = a / s.K;
        pressure_sum += a * zeta;
        trial_compliance += w;
        sensitivity =
            std::max(sensitivity, std::max(wp / s.K, std::abs(rp) / (cv[m] * s.T)));
        const Real va = zeta + w * (pv - zeta * Kv);
        const Real vx = w * (pt - zeta * Kt);
        volume.c += a * zeta + va * A[m].c + vx * X[m].c;
        volume.p += -w + va * A[m].p + vx * X[m].p;
        volume.t += va * A[m].t + vx * X[m].t;
      } else {
        volume.c += A[m].c;
        volume.p += A[m].p;
        volume.t += A[m].t;
      }
      common_T = common_T && use_T;
      heat_capacity += b * et;
      energy.c += b * (ev * A[m].c + et * X[m].c);
      energy.p += b * (ev * A[m].p + et * X[m].p);
      energy.t += b * (ev * A[m].t + et * X[m].t);
      sie[m] = s.e;
      // Neumaier summation keeps the volume residual accurate even if
      // trace fractions are added on either side of a dominant material.
      const Real new_g = g + a;
      correction += std::abs(g) >= a ? (g - new_g) + a : (a - new_g) + g;
      g = new_g;
      u += b * (s.e - e0[m]);
      uscale += b * (std::abs(s.e) + std::abs(e0[m]));
      roundoff += (wp > 0 ? a * s.K : 0) + b * cv[m] * s.T;
      merit += a * std::abs(f) + b * std::abs(r);
      local = std::max(
          local, std::max(wp > 0 ? std::abs(f) / s.K : 0, std::abs(r) / (cv[m] * s.T)));
      // Allow for storage error even at wT=1. Weight cancellation terms
      // so a large pi at small wp cannot hide a large strain residual.
      done = done &&
             (wp == 0 ||
              std::abs(f) <= tol * s.K + 8 * eps * wp * (std::abs(P) + std::abs(s.p))) &&
             std::abs(r) <= tol * cv[m] * s.T + 8 * eps *
                                                    (std::abs(s.e) + std::abs(e0[m]) +
                                                     (1 - wT) * std::abs(work));
    }

    valid = valid && blocked < 0;
    // A relative tolerance on P is ill-conditioned near cancelling
    // material pressures. Bound the effect of replacing P by the weighted
    // mean in *both* normalized material residuals, including trace work.
    if (pressure_row && valid) {
      const Real effect = std::abs(pressure_sum / trial_compliance) * sensitivity;
      done = done && effect <= tol;
      local = std::max(local, effect);
    }
    // Every material contributes both absolute residuals with positive
    // weights. Check their sum once, but still require convergence per
    // material so a trace mass cannot hide a large local residual.
    merit += std::abs(u);
    valid = valid && Kokkos::isfinite(merit);
    g += correction;
    const bool local_root = valid && done && std::abs(g) <= 4 * n * eps;
    done = local_root && std::abs(u) <= 4 * n * eps * uscale;
    auto accept_trial = [&]() {
      for (int m = 0; m < n; ++m) {
        x[m] = trial(m);
        alpha[m] += step * da[m];
        if (correct_heat) heat_slope[m] = next_slope[m];
      }
    };
    auto shift_temperature = [&](Real delta) {
      pi = P;
      theta = Q;
      dpi = 0.;
      dtheta = delta;
      for (int m = 0; m < n; ++m) {
        da[m] = 0;
        dx[m] = delta;
      }
      step = 1.;
    };
    // A one-ulp volume change can overwhelm the cold energy residual.
    // Project at fixed volume and recheck all equations on the next trial.
    if (local_root && !done && common_T && projections < 5 && heat_capacity > 0 &&
        std::abs(u) < Kokkos::sqrt(h) * heat_capacity * Q) {
      const Real delta = -u / heat_capacity;
      accept_trial();
      shift_temperature(delta);
      ++projections;
      continue;
    }

    const bool at_roundoff = merit <= 16 * eps * (uscale + roundoff);
    // For a trace constituent the bulk norm can be at roundoff even
    // during a large oscillation on its heat capacity peak. Require the
    // dimensionless local residual to decrease in this regime.
    local =
        std::max(local, std::max(std::abs(g), uscale > 0.0 ? std::abs(u) / uscale : 0.0));
    const bool descent =
        at_roundoff && previous_at_roundoff ? local < previous_local : merit < previous;
    if (!done && (!valid || !descent)) {
      if (it == 0 || step <= eps) return false;
      // Probe a half step, then shrink faster near an admissibility
      // boundary. Each backtrack otherwise repeats all EOS derivatives.
      step *= step >= 1.0 ? 0.5 : 0.25;
      continue;
    }
    accept_trial();
    // Check the global response even for a converged initial guess.
    // At frozen volume only the energy row remains.
    const Real det = volume.p * energy.t - volume.t * energy.p;
    if (wp > 0.0 ? !(det < 0.0 && Kokkos::isfinite(det))
                 : !(energy.t > 0.0 && Kokkos::isfinite(energy.t)))
      return false;
    if (done) {
      Real offset = 0.;
      if (coupled::StoredRoot(n, eos, lambda, mass, a0, e0, cv.data(), wp, wT, alpha, sie,
                              isochoric ? nullptr : x.data(), table_only, A.data(),
                              offset))
        return true;
      // If the inverse cycles, sample common temperatures within the
      // linearized energy tolerance. Recheck every nonlinear constraint.
      if (!common_T || roundings >= 18 ||
          !(heat_capacity > 0 && std::abs(offset) > 0 && std::abs(offset) < h * Q))
        return false;
      if (roundings == 0) {
        center = Q - u / heat_capacity;
        radius = std::min(4 * n * eps * uscale / heat_capacity, h * Q);
      } else if (roundings >= 2) {
        const int k = roundings - 2;
        const Real shift = (k % 2 ? -1. : 1.) * ((k / 2 + .5) / 8.);
        offset = (center - Q) + shift * radius;
      }
      ++roundings;
      shift_temperature(offset);
      continue;
    }
    // A sequence of tiny accepted steps with negligible decrease
    // indicates stagnation against a table or stability boundary.
    // Change starts, never accept a stalled iterate as a solution.
    constexpr Real slow = 1. / 1024;
    slow_steps =
        !at_roundoff && step < slow && merit > (1 - slow) * previous ? slow_steps + 1 : 0;
    if (slow_steps >= 3) return false;
    pi = P;
    theta = Q;
    previous = merit;
    previous_local = local;
    previous_at_roundoff = at_roundoff;
    step = 1.0;

    if (!pressure_row) volume.c += g;
    energy.c += u;

    dpi = wp > 0.0 ? (volume.t * energy.c - volume.c * energy.t) / det : 0.0;
    dtheta = wp > 0.0 ? (energy.p * volume.c - volume.p * energy.c) / det
                      : -energy.c / energy.t;
    for (int m = 0; m < n; ++m) {
      da[m] = A[m](dpi, dtheta);
      dx[m] = X[m](dpi, dtheta);
      if (da[m] < -0.9 * alpha[m]) step = std::min(step, -0.9 * alpha[m] / da[m]);
    }
  }
  return false;
}

//----------------------------------------------------------------------------------------
//! \fn  CoupledResult Closure::relaxation_impl::SolveOrdered
//! \brief Try the requested weights before reducing the pressure weight.
template <typename EosIndexer, typename LambdaIndexer>
KOKKOS_INLINE_FUNCTION CoupledResult SolveOrdered(
    const int n, const EosIndexer &eos, const LambdaIndexer &lambda, const Real *mass,
    const Real *a0, const Real *e0, const Real wp, const Real wT, const Real tol,
    const int max_iter, Real *alpha, Real *sie, bool table_only) {
  constexpr CoupledResult full{CoupledOutcome::full, 1.};
  constexpr CoupledResult failed{CoupledOutcome::failed, 0.};
  auto copy_state = [n](const Real *a, const Real *e, Real *out_a, Real *out_e) {
    for (int m = 0; m < n; ++m) {
      out_a[m] = a[m];
      out_e[m] = e[m];
    }
  };
  auto restore = [&]() {
    copy_state(a0, e0, alpha, sie);
    return failed;
  };
  if (!(wp >= 0 && wp <= 1 && wT >= 0 && wT <= 1 && tol > 0 && Kokkos::isfinite(tol) &&
        max_iter > 0))
    return restore();

  Incoming in;
  if (!PrepareIncoming(n, eos, lambda, mass, a0, e0, wp, wT, table_only, in))
    return restore();
  auto solve = [&](CoupledStart start, Real fraction, int budget) {
    return CoupledAttempt(start, n, eos, lambda, mass, a0, e0, fraction * wp, wT, tol,
                          budget, alpha, sie, table_only, in);
  };
  auto try_full = [&](CoupledStart start) { return solve(start, 1., max_iter); };
  if (try_full(CoupledStart::incoming)) return full;
  if (max_iter <= 1) return restore();
  if (wp == 0 && in.tabular &&
      (try_full(CoupledStart::isochoric) || try_full(CoupledStart::heated)))
    return full;
  if (wp > 0 && in.tabular &&
      (try_full(CoupledStart::isotherm) || (wp < 1 && try_full(CoupledStart::rate)) ||
       try_full(CoupledStart::work)))
    return full;
  if (in.all_rhoT &&
      (try_full(CoupledStart::thermal) || (wp > 0 && try_full(CoupledStart::balanced))))
    return full;
  if (wp <= 0) return restore();
  // Account for rounded pressure work before reducing the pressure weight.
  if (in.tabular && wT < 1 && try_full(CoupledStart::compensated)) return full;
  // Vary only pressure. Each retry starts from the same incoming state.
  const int budget = std::min(max_iter, 24);
  Real lower = .5, upper = 1.;
  // After four geometric reductions, try an isochoric heat update as a seed.
  bool found = false;
  for (int i = 0; i < 4 && lower * wp >= eps; ++i) {
    if (solve(CoupledStart::incoming, lower, budget)) {
      found = true;
      break;
    }
    upper = lower;
    lower *= .25;
  }
  if (!found) {
    MaterialArray heated;
    const bool heat = solve(CoupledStart::incoming, 0., max_iter) ||
                      solve(CoupledStart::thermal, 0., max_iter);
    if (heat) {
      for (int m = 0; m < n; ++m)
        heated[m] = sie[m];
      if (try_full(CoupledStart::warm)) return full;
    }
    // Expand the search interval geometrically, then bisect in log
    // weight to avoid giving up many decades of pressure relaxation.
    Real factor = .25;
    for (; lower * wp >= eps * eps; lower *= factor) {
      if (heat) {
        copy_state(a0, heated.data(), alpha, sie);
        found = solve(CoupledStart::warm, lower, budget);
      }
      if (found || solve(CoupledStart::incoming, lower, budget)) {
        found = true;
        break;
      }
      upper = lower;
      factor = std::max(factor * factor, Real(1. / 65536));
    }
    if (!found) return restore();
  }

  // Save the last converged point before every retry. The upper endpoint
  // records a failed search, not a proof that a root cannot exist.
  MaterialArray best_a, best_e;
  auto save = [&]() { copy_state(alpha, sie, best_a.data(), best_e.data()); };
  auto load = [&]() { copy_state(best_a.data(), best_e.data(), alpha, sie); };
  save();
  if (try_full(CoupledStart::warm)) return full;
  // Refine the last bracket at bounded cost. Reattempt the original
  // equations from an improved state before conceding a reduced update.
  bool improved = false;
  int refinements = 0;
  for (int j = 0; j < 6 && refinements < 2; ++j) {
    const bool wide = upper > 4 * lower;
    if (!wide) ++refinements;
    const Real trial = wide ? Kokkos::sqrt(lower * upper) : .5 * (lower + upper);
    load();
    if (solve(CoupledStart::warm, trial, budget)) {
      lower = trial;
      save();
      improved = true;
    } else {
      upper = trial;
    }
  }
  if (improved) {
    load();
    if (try_full(CoupledStart::warm)) return full;
  }
  load();
  // Below epsilon in weight, insist that the actual pressure update
  // moved at least one material by more than rounding noise.
  if (lower * wp < eps) {
    bool resolved = false;
    for (int m = 0; m < n; ++m)
      resolved = resolved || std::abs(alpha[m] - a0[m]) > 8 * eps * a0[m];
    if (!resolved) return restore();
  }
  return {CoupledOutcome::reduced, lower};
}

//! \brief Cold curves can make a change of one ulp in a sum large on the thermal
//! scale. Accumulate trace materials first, in a consistent order throughout
//! the solve, including all initial guesses and continuation attempts.
template <typename Indexer>
struct OrderedMaterials {
  const Indexer &source;
  const int *order;
  //! \brief Access a material in solve order.
  KOKKOS_INLINE_FUNCTION decltype(auto) operator[](int j) const {
    return source[order[j]];
  }
};

//----------------------------------------------------------------------------------------
//! \fn  CoupledResult Closure::relaxation_impl::SolveCoupledImpl
//! \brief Solve in mass order and return results in the original material order.
template <typename EosIndexer, typename LambdaIndexer>
KOKKOS_INLINE_FUNCTION CoupledResult SolveCoupledImpl(int n, const EosIndexer &eos,
                                                      const LambdaIndexer &lambda,
                                                      const Real *mass, const Real *a0,
                                                      const Real *e0, Real wp, Real wT,
                                                      Real tol, int max_iter, Real *alpha,
                                                      Real *sie, bool table_only) {
  if (n < 1 || n > MAX_MATERIALS) return {CoupledOutcome::failed, 0.};
  std::array<int, MAX_MATERIALS> order;
  auto before = [&](int i, int j) {
    if (mass[i] != mass[j]) return mass[i] < mass[j];
    if (a0[i] != a0[j]) return a0[i] < a0[j];
    return e0[i] < e0[j];
  };
  MaterialArray b, a, e, relaxed_a, relaxed_e;
  for (int i = 0; i < n; ++i) {
    int j = i;
    while (j > 0 && before(i, order[j - 1])) {
      order[j] = order[j - 1];
      --j;
    }
    order[j] = i;
  }
  for (int i = 0; i < n; ++i) {
    b[i] = mass[order[i]];
    a[i] = a0[order[i]];
    e[i] = e0[order[i]];
  }
  const auto result = SolveOrdered(n, OrderedMaterials<EosIndexer>{eos, order.data()},
                                   OrderedMaterials<LambdaIndexer>{lambda, order.data()},
                                   b.data(), a.data(), e.data(), wp, wT, tol, max_iter,
                                   relaxed_a.data(), relaxed_e.data(), table_only);
  for (int i = 0; i < n; ++i) {
    alpha[order[i]] = relaxed_a[i];
    sie[order[i]] = relaxed_e[i];
  }
  return result;
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn  CoupledResult Closure::relaxation_impl::SolveCoupled
//! \brief Host entry point for single-cell verification. The mesh driver instantiates
//! the same implementation with material and EOS indexers on device.
CoupledResult SolveCoupled(int n, const RiotEOS::EOS *eos, Real *const *lambda,
                           const Real *mass, const Real *a0, const Real *e0, Real wp,
                           Real wT, Real tol, int max_iter, Real *alpha, Real *sie,
                           bool allow_reduced, bool table_only) {
  auto result = SolveCoupledImpl(n, eos, lambda, mass, a0, e0, wp, wT, tol, max_iter,
                                 alpha, sie, table_only);
  if (!allow_reduced && result.outcome == CoupledOutcome::reduced) {
    std::copy_n(a0, n, alpha);
    std::copy_n(e0, n, sie);
    return {CoupledOutcome::failed, 0.};
  }
  return result;
}

} // namespace relaxation_impl

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::UpdateMaterialState
//! \brief Advance alpha_m and E_m before UpdateToNextStage changes the densities.
//! Sum material volume fluxes for div u. Subtract the advected material
//! energy fluxes from the bulk energy flux to obtain the work flux.
static TaskStatus UpdateMaterialState(MeshData<Real> *umd, MeshData<Real> *u0md,
                                      const Real gam0, const Real gam1,
                                      const Real beta_dt) {
  using parthenon::X1DIR;
  using parthenon::X2DIR;
  using parthenon::X3DIR;

  auto pm = umd->GetParentPointer();
  const bool multi_d = (pm->ndim > 1);
  const bool three_d = (pm->ndim > 2);

  const std::set<parthenon::PDOpt> with_fluxes{parthenon::PDOpt::WithFluxes};
  auto v =
      riot::MakePack<ccmat::volume_fraction, ccmat::rho, ccmat::total_material_energy,
                     cm::pressure, ccbulk::total_material_energy>(umd, std::vector<int>{},
                                                                  with_fluxes);
  const auto v0 =
      riot::MakePack<ccmat::volume_fraction, ccmat::total_material_energy>(u0md);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(4);
  auto di = idx_space.GetDelta(X1DIR);
  auto dj = idx_space.GetDelta(X2DIR);
  auto dk = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        const int nmat = v.GetSize(b, ccmat::rho());

        auto material_fluxes = [&](int m) {
          return std::array{RiotLoop::make_sparse_flux_pack_view(idx_range, v, X1DIR, m),
                            RiotLoop::make_sparse_flux_pack_view(idx_range, v, X2DIR, m),
                            RiotLoop::make_sparse_flux_pack_view(idx_range, v, X3DIR, m)};
        };
        // Inflow minus outflow, in the same order as sparse_update::UpdateToNextStage.
        auto flux_difference = [&](const auto &f, auto field, auto kji, int k, int j,
                                   int i) {
          const Real dx =
              Kokkos::fma(coords.FaceArea<X1DIR>(k, j, i), f[0](field, kji), Real(0)) -
              Kokkos::fma(coords.FaceArea<X1DIR>(k, j, i + 1), f[0](field, kji + di),
                          Real(0));
          Real dy = 0.;
          if (multi_d) {
            dy = Kokkos::fma(coords.FaceArea<X2DIR>(k, j, i), f[1](field, kji), Real(0)) -
                 Kokkos::fma(coords.FaceArea<X2DIR>(k, j + 1, i), f[1](field, kji + dj),
                             Real(0));
          }
          Real dudt = dx + dy;
          if (three_d) {
            dudt +=
                Kokkos::fma(coords.FaceArea<X3DIR>(k, j, i), f[2](field, kji), Real(0)) -
                Kokkos::fma(coords.FaceArea<X3DIR>(k + 1, j, i), f[2](field, kji + dk),
                            Real(0));
          }
          return dudt;
        };

        // Stage sums. ndivw holds the material flux sum until we subtract it below.
        auto ndivu = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto ndivw = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto rsum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto psum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          ndivu(kji) = 0.0;
          ndivw(kji) = 0.0;
          rsum(kji) = 0.0;
          psum(kji) = 0.0;
        });
        idx_range.TeamBarrier();
        for (int m = 0; m < nmat; m++) {
          auto u = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          auto f = material_fluxes(m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            ndivu(kji) +=
                ivol * flux_difference(f, ccmat::volume_fraction(), kji, k, j, i);
            ndivw(kji) +=
                flux_difference(f, ccmat::total_material_energy(), kji, k, j, i);
            rsum(kji) += u(ccmat::rho(), kji);
            psum(kji) += u(ccmat::volume_fraction(), kji) * u(cm::pressure(), kji);
          });
          idx_range.TeamBarrier();
        }
        const std::array bulk_flux{RiotLoop::make_flux_pack_view(idx_range, v, X1DIR),
                                   RiotLoop::make_flux_pack_view(idx_range, v, X2DIR),
                                   RiotLoop::make_flux_pack_view(idx_range, v, X3DIR)};
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          const Real ivol = 1.0 / coords.CellVolume(k, j, i);
          const Real bulk =
              flux_difference(bulk_flux, ccbulk::total_material_energy(), kji, k, j, i);
          ndivw(kji) = ivol * (bulk - ndivw(kji));
        });
        idx_range.TeamBarrier();

        for (int m = 0; m < nmat; m++) {
          auto u = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          auto u0 = RiotLoop::make_sparse_pack_view(idx_range, v0, m);
          auto f = material_fluxes(m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            const Real da = flux_difference(f, ccmat::volume_fraction(), kji, k, j, i);
            const Real de =
                flux_difference(f, ccmat::total_material_energy(), kji, k, j, i);
            Real &a = u(ccmat::volume_fraction(), kji);
            Real &energy = u(ccmat::total_material_energy(), kji);
            const Real y = u(ccmat::rho(), kji) / rsum(kji);
            const Real l_alpha = ivol * da - a * ndivu(kji);
            const Real l_energy =
                ivol * de + y * ndivw(kji) +
                (a * u(cm::pressure(), kji) - y * psum(kji)) * ndivu(kji);
            a = gam0 * a + gam1 * u0(ccmat::volume_fraction(), kji) + beta_dt * l_alpha;
            energy = gam0 * energy + gam1 * u0(ccmat::total_material_energy(), kji) +
                     beta_dt * l_energy;
          });
        }
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AccumulateCellDelta
//! \brief Adds the change of alpha_m and E_m over the stage to ccbulk::cell_delta, after
//! UpdateToNextStage has set it from the other fields and the material sources are in.
TaskStatus AccumulateCellDelta(MeshData<Real> *umd, MeshData<Real> *u0md) {
  auto pm = umd->GetParentPointer();
  if (!pm->packages.Get("riot")->Param<bool>("sparse_physics"))
    return TaskStatus::complete;
  auto v = riot::MakePack<ccmat::volume_fraction, ccmat::total_material_energy>(umd);
  const auto v0 =
      riot::MakePack<ccmat::volume_fraction, ccmat::total_material_energy>(u0md);
  auto delta = riot::MakePack<ccbulk::cell_delta>(umd);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto vd = RiotLoop::make_var_view(idx_range, delta, 0);
        for (int n = v.GetLowerBound(b); n <= v.GetUpperBound(b); n++) {
          auto u = RiotLoop::make_var_view(idx_range, v, n);
          auto u0 = RiotLoop::make_var_view(idx_range, v0, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            vd(kji) += std::abs(u(kji) - u0(kji)) / (std::abs(u(kji)) + 1.0);
          });
          idx_range.TeamBarrier();
        }
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::Relax
//! \brief Apply the material relaxation terms over one integrator stage.
TaskStatus Relax(MeshData<Real> *md, const Stage stage) {
  using closure_impl::LocalEosIndexer;
  using relaxation_impl::ValidVolumeFraction;

  auto pm = md->GetParentPointer();
  auto &closure = pm->packages.Get("closure");
  const Real tol = closure->Param<Real>("tol");
  const int max_iter = closure->Param<int>("max_iter");

  constexpr bool table_only = true;
  const Relaxation pressure = closure->Param<Relaxation>("pressure");
  const Relaxation thermal = closure->Param<Relaxation>("thermal");
  const TauP tau_p_model = closure->Param<TauP>("tau_p_model");
  const Real stage_dt = stage.beta * stage.dt;
  // Backward Euler over beta * dt, after the RK register mix.
  auto implicit_weight = KOKKOS_LAMBDA(const Real tau) {
    return stage_dt / (stage_dt + tau);
  };
  const Real w_p0 = pressure == Relaxation::rate && tau_p_model == TauP::constant
                        ? implicit_weight(closure->Param<Real>("tau_p"))
                        : Real(pressure == Relaxation::equilibrium);
  const Real w_T = thermal == Relaxation::rate
                       ? StageWeight(closure->Param<Real>("tau_T"), stage)
                       : Real(thermal == Relaxation::equilibrium);

  // Velocity relaxation, with the material momenta in ccmat::momentum
  const Relaxation velocity = closure->Param<Relaxation>("velocity");
  const bool has_material_momenta = (velocity != Relaxation::equilibrium);
  const Real w_v = velocity == Relaxation::rate
                       ? StageWeight(closure->Param<Real>("tau_v"), stage)
                       : Real(0.0);

  // The per-cell tau_p models (closure.cpp)
  const Real c_tau = closure->Param<Real>("c_tau");
  const int ndim = pm->ndim;

  auto &materials = pm->packages.Get("materials");
  auto &eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  auto &eos_from_matid = materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto &hydro = pm->packages.Get("hydro");
  const Real mfrac_thr = hydro->Param<Real>("mass_frac_thresh");
  const Real vfrac_thr = hydro->Param<Real>("vol_frac_thresh");
  const Real tfloor = hydro->Param<Real>("temp_floor");

  const bool sparse_physics = pm->packages.Get("riot")->Param<bool>("sparse_physics");

  // With ionization the relaxation acts on the ions: E_m less the electron share s_m
  const bool electrons = pm->packages.Get("riot")->Param<bool>("do_ionization");
  RiotEOS::EOS_Array_t electron_eos;
  Real Te_root_tol = 0.0;
  if (electrons) {
    electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
    Te_root_tol = pm->packages.Get("ionization")->Param<Real>("Te_root_tol");
  }

  auto v =
      riot::MakePack<ccmat::volume_fraction, ccmat::rho, ccmat::total_material_energy,
                     ccmat::momentum, ccbulk::momentum, ccbulk::temperature,
                     ccbulk::electron_internal_energy, ccbulk::electron_temperature,
                     ccbulk::cell_delta, cm::lr_cache, cm::lT_cache, cm::ionization_zbar>(
          md);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;
  using LambdaIndexer_t = RiotEOS::LambdaIndexerMultiCoord<decltype(v)>;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto &coords = v.GetCoordinates(b);

        // The block's material slots stay fixed even as the active cell slice changes.
        using MaterialView = decltype(RiotLoop::make_sparse_pack_view(idx_range, v, 0));
        std::array<MaterialView, MAX_MATERIALS> mat;
        for (int m = 0; m < nmat; ++m)
          mat[m] = RiotLoop::make_sparse_pack_view(idx_range, v, m);
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          auto S = [&](const int m, const int c) -> Real & {
            if (c == comp::alpha) return mat[m](ccmat::volume_fraction(), kji);
            if (c == comp::rhobar) return mat[m](ccmat::rho(), kji);
            return mat[m](ccmat::total_material_energy(), kji);
          };
          auto M = [&](const int m, const int d) -> Real & {
            return mat[m](ccmat::momentum(d), kji);
          };

          // Bulk density and velocity after the update
          Real rho = 0.0;
          std::array<Real, MAX_MATERIALS * comp::size> old;
          for (int m = 0; m < nmat; m++) {
            rho += std::max(S(m, comp::rhobar), 0.0);
            for (int c = 0; c < comp::size; c++)
              old[comp::size * m + c] = S(m, c);
          }
          const Real irho = 1.0 / (rho + 1.e-100);
          const Real ux = pv(ccbulk::momentum(0), kji) * irho;
          const Real uy = pv(ccbulk::momentum(1), kji) * irho;
          const Real uz = pv(ccbulk::momentum(2), kji) * irho;
          const Real ke = 0.5 * (ux * ux + uy * uy + uz * uz);

          // The electron shares s_m of u_e, over the materials present
          MaterialArray share;
          Real u_e = 0.0, T_e = 0.0;
          if (electrons) {
            u_e = pv(ccbulk::electron_internal_energy(), kji);
            std::array<int, MAX_MATERIALS> present;
            MaterialArray rb_p, a_p, s_p;
            int np = 0;
            for (int m = 0; m < nmat; m++) {
              share[m] = 0.0;
              if (S(m, comp::rhobar) > 0.0 && S(m, comp::alpha) > 0.0) {
                present[np] = m;
                rb_p[np] = S(m, comp::rhobar);
                a_p[np] = S(m, comp::alpha);
                np++;
              }
            }
            LocalEosIndexer<RiotEOS::EOS> eos_p(present.data(), eos_map.data(),
                                                electron_eos);
            LambdaIndexer_t lambda_p(v, present.data(), b, k, j, i);
            T_e = relaxation_impl::ElectronShares(
                np, eos_p, lambda_p, rb_p.data(), a_p.data(), u_e,
                pv(ccbulk::electron_temperature(), kji), pv(ccbulk::temperature(), kji),
                Te_root_tol, s_p.data());
            for (int q = 0; q < np; q++)
              share[present[q]] = s_p[q];
          }

          // Removes material m from the cell (and its electron share from u_e)
          bool removed = false;
          auto remove = [&](const int m) {
            if (electrons) {
              u_e -= share[m];
              share[m] = 0.0;
            }
            removed = removed || S(m, comp::rhobar) != 0.0 || S(m, comp::energy) != 0.0;
            S(m, comp::alpha) = 0.0;
            S(m, comp::rhobar) = 0.0;
            S(m, comp::energy) = 0.0;
            if (has_material_momenta) {
              for (int d = 0; d < 3; d++)
                M(m, d) = 0.0;
            }
          };

          // Threshold masking, as in PostCommsFillDerived
          std::array<int, MAX_MATERIALS> slice;
          int n = 0;
          for (int m = 0; m < nmat; m++) {
            if (S(m, comp::rhobar) > mfrac_thr * rho && S(m, comp::alpha) > vfrac_thr) {
              slice[n++] = m;
            } else {
              remove(m);
            }
          }

          // Integrate drag toward the mass-weighted velocity v* at fixed mass.
          // The work v* . d(rhobar_m v_m) conserves total energy as drag heats
          // the materials. Recover kinetic energy from the stored momenta.
          MaterialArray ke_m;
          std::array<Real, 3> vstar = {0.0, 0.0, 0.0};
          if (w_v > 0.0 && n > 0) {
            Real rsum = 0.0;
            for (int s = 0; s < n; s++) {
              rsum += S(slice[s], comp::rhobar);
              for (int d = 0; d < 3; d++)
                vstar[d] += M(slice[s], d);
            }
            for (int d = 0; d < 3; d++)
              vstar[d] /= rsum;
          }
          for (int s = 0; s < n; s++) {
            const int m = slice[s];
            if (!has_material_momenta) {
              ke_m[m] = ke;
              continue;
            }
            const Real rb = S(m, comp::rhobar);
            Real vv = 0.0;
            for (int d = 0; d < 3; d++) {
              const Real v_old = M(m, d) / rb;
              if (w_v > 0.0) {
                const Real v_new = vstar[d] + (1.0 - w_v) * (v_old - vstar[d]);
                M(m, d) = rb * v_new;
                S(m, comp::energy) += rb * vstar[d] * (v_new - v_old);
              }
              const Real v_stored = M(m, d) / rb;
              vv += v_stored * v_stored;
            }
            ke_m[m] = 0.5 * vv;
          }

          MaterialArray rhobar_s, a_star_s, e_star_s, alpha_s, sie_s, de_s, T_s, C_s;
          LocalEosIndexer<RiotEOS::EOS> eos_c(slice.data(), eos_map.data(), eos);
          LocalEosIndexer<RiotEOS::EOS> eos_e(slice.data(), eos_map.data(), electron_eos);
          LambdaIndexer_t lambda_c(v, slice.data(), b, k, j, i);

          Real w_p = w_p0;
          // Pandare uses c_tau max_m h/c_s,m. The acoustic model uses layers
          // of width alpha_m h and impedance Z_m = rho_m c_s,m. For rates
          // r_m = c_s,m/(alpha_m h), the slowest nonzero rate lambda solves
          // sum_m r_m/[Z_m (r_m - lambda)] = sum_m 1/Z_m. Use the total ion
          // and electron modulus for sound speed. K <= 0 gives infinite tau_p.
          auto tau_p_weight = [&]() {
            Real h = coords.CellWidth(parthenon::X1DIR, k, j, i);
            if (ndim > 1) h = std::min(h, coords.CellWidth(parthenon::X2DIR, k, j, i));
            if (ndim > 2) h = std::min(h, coords.CellWidth(parthenon::X3DIR, k, j, i));
            Real tau = 0.0;
            MaterialArray r, iz;
            for (int s = 0; s < n; s++) {
              const Real rho_m = rhobar_s[s] / a_star_s[s];
              Real K = eos_c[s].BulkModulusFromDensityInternalEnergy(rho_m, e_star_s[s],
                                                                     lambda_c[s]);
              if (electrons) {
                K += eos_e[s].BulkModulusFromDensityInternalEnergy(
                    rho_m, share[slice[s]] / rhobar_s[s], lambda_c[s]);
              }
              if (!(K > 0.0)) return Real(0.0);
              const Real cs = std::sqrt(K / rho_m);
              tau = std::max(tau, c_tau * h / cs);
              r[s] = cs / (a_star_s[s] * h);
              iz[s] = 1.0 / (rho_m * cs);
            }
            if (tau_p_model == TauP::pandare) return implicit_weight(tau);

            // Bisection on the bracket (r_(1), r_(2)), where the secular function rises
            // monotonically from -infinity to +infinity, until the midpoint is no longer
            // inside it.  An empty bracket (r_(1) = r_(2)) is a repeated root.
            Real lo = std::numeric_limits<Real>::infinity();
            Real hi = lo;
            Real izsum = 0.0;
            for (int s = 0; s < n; s++) {
              izsum += iz[s];
              if (r[s] < lo) {
                hi = lo;
                lo = r[s];
              } else if (r[s] < hi) {
                hi = r[s];
              }
            }
            while (true) {
              const Real mid = 0.5 * (lo + hi);
              if (!(mid > lo && mid < hi)) break;
              Real f = -izsum;
              for (int s = 0; s < n; s++)
                f += iz[s] * r[s] / (r[s] - mid);
              if (f < 0.0) {
                lo = mid;
              } else {
                hi = mid;
              }
            }
            return implicit_weight(1.0 / lo);
          };

          bool accepted = false;
          while (!accepted && n > 0) {
            Real asum = 0.0;
            for (int s = 0; s < n; s++)
              asum += S(slice[s], comp::alpha);
            bool valid_advected = true;
            for (int s = 0; s < n; s++) {
              const int m = slice[s];
              rhobar_s[s] = S(m, comp::rhobar);
              a_star_s[s] = S(m, comp::alpha) / asum;
              valid_advected = valid_advected && ValidVolumeFraction(a_star_s[s]);
              // Match the arithmetic in PostCommsFillDerivedMaterial.
              e_star_s[s] = S(m, comp::energy) / rhobar_s[s] - ke_m[m];
              if (electrons) e_star_s[s] -= share[m] / rhobar_s[s];
            }

            const Real Tguess = std::max(pv(ccbulk::temperature(), kji), tfloor);
            bool repaired = false, conservative = false;
            // Stage the total energies locally. Adding kinetic energy and
            // electron shares, or renormalizing the fractions in FillDerived,
            // can erase a cold root even when its specific energy passed.
            auto try_solution = [&]() {
              const auto result = relaxation_impl::SolveCoupledImpl(
                  n, eos_c, lambda_c, rhobar_s.data(), a_star_s.data(), e_star_s.data(),
                  w_p, w_T, tol, max_iter, alpha_s.data(), sie_s.data(), table_only);
              if (result.outcome == relaxation_impl::CoupledOutcome::failed) return false;
              Real sum = 0.;
              for (int s = 0; s < n; ++s)
                sum += alpha_s[s];
              MaterialArray normalized, s_new;
              for (int s = 0; s < n; ++s)
                normalized[s] = alpha_s[s] / sum;
              Real new_T_e = T_e;
              if (electrons) {
                new_T_e = relaxation_impl::ElectronShares(
                    n, eos_e, lambda_c, rhobar_s.data(), normalized.data(), u_e, T_e,
                    pv(ccbulk::temperature(), kji), Te_root_tol, s_new.data());
                if (!(new_T_e > 0 && Kokkos::isfinite(new_T_e))) return false;
              }
              bool changed = sum != 1.;
              for (int s = 0; s < n; ++s) {
                const int m = slice[s];
                const Real rb = rhobar_s[s], ee = electrons ? s_new[s] : 0.;
                de_s[s] = rb * (sie_s[s] + ke_m[m]) + ee;
                const Real recovered = de_s[s] / rb - ke_m[m] - ee / rb;
                changed = changed || recovered != sie_s[s];
                sie_s[s] = recovered;
                if (!Kokkos::isfinite(recovered)) return false;
                const Real rho_m = rb / normalized[s];
                if (!(rho_m >= eos_c[s].MinimumDensity() &&
                      rho_m <= eos_c[s].MaximumDensity()))
                  return false;
                const Real T = eos_c[s].TemperatureFromDensityInternalEnergy(
                    rho_m, recovered, lambda_c[s]);
                if (!(T >= tfloor && Kokkos::isfinite(T))) return false;
              }
              if (changed) {
                for (int s = 0; s < n; ++s) {
                  C_s[s] = relaxation_impl::coupled::Evaluate(
                               eos_c[s], lambda_c[s], rhobar_s[s] / a_star_s[s],
                               e_star_s[s], false, table_only)
                               .cv;
                }
                std::array<relaxation_impl::coupled::Response, MAX_MATERIALS> scratch;
                Real offset = 0.;
                if (!relaxation_impl::coupled::StoredRoot(
                        n, eos_c, lambda_c, rhobar_s.data(), a_star_s.data(),
                        e_star_s.data(), C_s.data(), w_p * result.pressure_fraction, w_T,
                        normalized.data(), sie_s.data(), nullptr, table_only,
                        scratch.data(), offset))
                  return false;
              }
              if (electrons) {
                T_e = new_T_e;
                for (int s = 0; s < n; ++s)
                  share[slice[s]] = s_new[s];
              }
              return true;
            };

            bool solved = false;
            if (valid_advected && n > 1) {
              if (tau_p_model != TauP::constant) w_p = tau_p_weight();
              if (w_p != 0. || w_T != 0.) solved = try_solution();
            }
            accepted = solved;
            if (!accepted && valid_advected) {
              // A single material and two frozen weights are identities.
              // A rejected solve also starts here, with unchanged total energies.
              Fallback::RungOneAdvected(n, a_star_s.data(), e_star_s.data(),
                                        alpha_s.data(), sie_s.data());
              bool finite = true, cold = false;
              for (int s = 0; s < n; ++s) {
                T_s[s] = eos_c[s].TemperatureFromDensityInternalEnergy(
                    rhobar_s[s] / alpha_s[s], sie_s[s], lambda_c[s]);
                finite = finite && Kokkos::isfinite(T_s[s]);
                cold = cold || T_s[s] < tfloor;
              }
              repaired = finite && cold &&
                         Fallback::RungTwoThermalRepair(
                             n, eos_c, lambda_c, rhobar_s.data(), alpha_s.data(),
                             T_s.data(), tfloor, Tguess, n == 1, sie_s.data(), C_s.data(),
                             de_s.data(), conservative);
              accepted = finite && (!cold || repaired);
            }

            if (accepted) {
              if (repaired) {
                auto &stored = de_s;
                auto &minimum = T_s;
                for (int s = 0; s < n; ++s) {
                  const int m = slice[s];
                  const Real rb = rhobar_s[s], ee = electrons ? share[m] : 0.0;
                  minimum[s] = Fallback::StoredFloor(C_s[s], rb, ke_m[m], ee);
                  stored[s] = std::max(rb * (sie_s[s] + ke_m[m]) + ee, minimum[s]);
                }
                auto original = [&](const int s) { return S(slice[s], comp::energy); };
                PARTHENON_REQUIRE(!conservative ||
                                      Fallback::BalanceStoredRepair(
                                          n, original, minimum.data(), stored.data()),
                                  "closure: could not conserve material energy at the "
                                  "representable floor");
                for (int s = 0; s < n; ++s) {
                  const int m = slice[s];
                  const Real rb = rhobar_s[s], ee = electrons ? share[m] : 0.0;
                  const Real sie = stored[s] / rb - ke_m[m] - ee / rb;
                  const Real T = eos_c[s].TemperatureFromDensityInternalEnergy(
                      rb / alpha_s[s], sie, lambda_c[s]);
                  PARTHENON_REQUIRE(
                      Fallback::MeetsTemperatureFloor(T, tfloor, sie, C_s[s]),
                      "closure: stored material energy cannot represent the repaired "
                      "floor");
                }
              }
              for (int s = 0; s < n; s++) {
                const int m = slice[s];
                S(m, comp::alpha) = alpha_s[s];
                if (repaired || solved) S(m, comp::energy) = de_s[s];
              }
            } else if (n == 1) {
              break;
            } else {
              Fallback::RungThreeDeleteLightest(n, slice.data(), rhobar_s.data(), remove);
            }
          }

          if (!accepted) {
            Fallback::RungFourAbortEmptyCell(nmat, old.data(), coords, b, k, j, i, rho,
                                             ux, uy, uz);
          }

          // A material compressed below the volume fraction threshold is masked here
          // rather than later in PostCommsFillDerived
          int n_kept = 0;
          Real asum = 0.0;
          for (int s = 0; s < n; s++) {
            const int m = slice[s];
            if (S(m, comp::alpha) > vfrac_thr) {
              slice[n_kept++] = m;
              asum += S(m, comp::alpha);
            } else {
              remove(m);
            }
          }
          if (n_kept < n) {
            for (int s = 0; s < n_kept; s++)
              S(slice[s], comp::alpha) /= asum;
          }

          if (electrons) {
            pv(ccbulk::electron_internal_energy(), kji) = u_e;
            pv(ccbulk::electron_temperature(), kji) = T_e;
          }

          // The bulk momentum is the sum of the material momenta, or else keeps the
          // velocity when mass is removed
          if (has_material_momenta) {
            for (int d = 0; d < 3; d++) {
              Real msum = 0.0;
              for (int m = 0; m < nmat; m++)
                msum += M(m, d);
              pv(ccbulk::momentum(d), kji) = msum;
            }
          } else if (removed) {
            Real rho_new = 0.0;
            for (int m = 0; m < nmat; m++)
              rho_new += S(m, comp::rhobar);
            pv(ccbulk::momentum(0), kji) = rho_new * ux;
            pv(ccbulk::momentum(1), kji) = rho_new * uy;
            pv(ccbulk::momentum(2), kji) = rho_new * uz;
          }

          // Accumulate the change into delta, as UpdateMaterialState does, so that a
          // block which is still relaxing stays active
          if (sparse_physics) {
            Real d = 0.0;
            for (int m = 0; m < nmat; m++) {
              for (int c = 0; c < comp::size; c++) {
                d += std::abs(S(m, c) - old[comp::size * m + c]) /
                     (std::abs(S(m, c)) + 1.0);
              }
            }
            pv(ccbulk::cell_delta(), kji) += d;
          }
        });
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Apply
//! \brief Deposit the change in bulk internal energy from radiation into E_m.
//! Use each material's EOS energy change at fixed density, then distribute
//! the residual by heat capacity or, if its sum is nonpositive, by mass.
template <typename MaterialTemperature>
void Apply(MeshData<Real> *md, IndexDomain domain) {
  using closure_impl::LocalEosIndexer;

  auto pm = md->GetParentPointer();
  if (!RelaxationMode(pm)) {
    ApplyPTE(md, domain);
    return;
  }
  auto &materials = pm->packages.Get("materials");
  auto &eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  auto &eos_from_matid = materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v =
      riot::MakePack<ccmat::total_material_energy, ccmat::rho, ccmat::internal_energy,
                     cm::rho, cm::temperature, MaterialTemperature, cm::lr_cache,
                     cm::lT_cache, cm::ionization_zbar, ccbulk::internal_energy>(md);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return;
  using LambdaIndexer_t = RiotEOS::LambdaIndexerMultiCoord<decltype(v)>;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(domain, 0, nblocks, md, parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          auto S = [&](const int m) -> Real & {
            return v(b, ccmat::total_material_energy(m), k, j, i);
          };

          // The change, summed in the order of the derived fill so that it is zero when
          // nothing changed
          std::array<int, MAX_MATERIALS> slice;
          int n = 0;
          Real usum = 0.0;
          for (int m = 0; m < nmat; m++) {
            usum += v(b, ccmat::internal_energy(m), k, j, i);
            if (v(b, ccmat::rho(m), k, j, i) > 0.0) slice[n++] = m;
          }
          const Real dE = pv(ccbulk::internal_energy(), kji) - usum;
          if (n == 0) return;
          if (n == 1) {
            S(slice[0]) += dE;
            return;
          }

          if (dE == 0.0) {
            bool exchanged_energy = false;
            for (int s = 0; s < n; ++s) {
              const int m = slice[s];
              exchanged_energy |= v(b, MaterialTemperature(m), k, j, i) !=
                                  v(b, cm::temperature(m), k, j, i);
            }
            if (!exchanged_energy) return;
          }

          // The energies of the local solve and the heat capacities at T_m^rad
          LocalEosIndexer<RiotEOS::EOS> eos_c(slice.data(), eos_map.data(), eos);
          LambdaIndexer_t lambda_c(v, slice.data(), b, k, j, i);
          MaterialArray s_s, c_s;
          Real ssum = 0.0, csum = 0.0;
          for (int s = 0; s < n; s++) {
            const int m = slice[s];
            const Real rhob = v(b, ccmat::rho(m), k, j, i);
            const Real rho = v(b, cm::rho(m), k, j, i);
            const Real T0 = v(b, cm::temperature(m), k, j, i);
            const Real T1 = v(b, MaterialTemperature(m), k, j, i);
            const Real e0 =
                eos_c[s].InternalEnergyFromDensityTemperature(rho, T0, lambda_c[s]);
            const Real e1 =
                eos_c[s].InternalEnergyFromDensityTemperature(rho, T1, lambda_c[s]);
            s_s[s] = (T1 == T0) ? 0.0 : rhob * (e1 - e0);
            c_s[s] =
                rhob * eos_c[s].SpecificHeatFromDensityTemperature(rho, T1, lambda_c[s]);
            ssum += s_s[s];
            csum += c_s[s];
          }
          // The rest by C_m, or by mass if those fail
          if (!(csum > 0.0)) {
            csum = 0.0;
            for (int s = 0; s < n; s++) {
              c_s[s] = v(b, ccmat::rho(slice[s]), k, j, i);
              csum += c_s[s];
            }
          }
          const Real rest = dE - ssum;
          for (int s = 0; s < n; s++)
            S(slice[s]) += s_s[s] + rest * c_s[s] / csum;
        });
      });
}

template void
Apply<cell_variables::cell_averaged::rad::material_temperature>(MeshData<Real> *,
                                                                IndexDomain);
template void
Apply<RadiationDiffusion::MultiGroupVars::material_temperature>(MeshData<Real> *,
                                                                IndexDomain);

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::BulkKineticEnergy
//! \brief Specific kinetic energy at the bulk velocity.
template <typename View, typename Index>
KOKKOS_INLINE_FUNCTION static Real BulkKineticEnergy(const View &pv, Index kji) {
  return 0.5 * (SQR(pv(ccbulk::velocity(0), kji)) + SQR(pv(ccbulk::velocity(1), kji)) +
                SQR(pv(ccbulk::velocity(2), kji)));
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AddMaterialSources
//! \brief Apply reaction sources after UpdateToNextStage updates rhobar_m.
//! Subtract kinetic and reactant terms from the bulk source to recover the
//! product energy. Share it by updated mass times the initial specific heat
//! for equal first-order temperature changes, falling back to mass weights.
TaskStatus AddMaterialSources(MeshData<Real> *umd, MeshData<Real> *src,
                              const Real beta_dt) {
  auto v = riot::MakePack<ccmat::rho, ccmat::total_material_energy, cm::specific_heat,
                          ccbulk::velocity>(umd);
  auto vs = riot::MakePack<ccmat::rho, ccmat::total_material_energy,
                           ccbulk::total_material_energy>(src);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto pvs = RiotLoop::make_pack_view(idx_range, vs);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          // Use the updated mass. Keep all four source sums local to the cell.
          auto rhobar = [&](const int m) { return v(b, ccmat::rho(m), k, j, i); };
          auto c = [&](const int m) {
            return rhobar(m) * v(b, cm::specific_heat(m), k, j, i);
          };
          auto react = [&](const int m) {
            return vs(b, ccmat::total_material_energy(m), k, j, i);
          };
          const Real ke = BulkKineticEnergy(pv, kji);
          Real gsum = 0.0, rsum = 0.0, csum = 0.0, msum = 0.0;
          for (int m = 0; m < nmat; m++) {
            gsum += vs(b, ccmat::rho(m), k, j, i);
            rsum += react(m);
            csum += c(m);
            msum += std::max(rhobar(m), 0.0);
          }
          // sum Gamma^+, the energy the products deposit, shared by rhobar_m c_v,m, else
          // by mass
          const Real deposit =
              pvs(ccbulk::total_material_energy(), kji) - ke * gsum - rsum;
          const bool use_c = csum > 0.0;
          for (int m = 0; m < nmat; m++) {
            const Real w =
                use_c ? c(m) / csum
                      : (msum > 0.0 ? std::max(rhobar(m), 0.0) / msum : 1.0 / nmat);
            v(b, ccmat::total_material_energy(m), k, j, i) +=
                beta_dt * (ke * vs(b, ccmat::rho(m), k, j, i) + react(m) + w * deposit);
          }
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AddMaterialEnergySources
//! \brief Add material work from gravity or strength after UpdateToNextStage.
//! Bulk energy is reconstructed from the material energies.
TaskStatus AddMaterialEnergySources(MeshData<Real> *umd, MeshData<Real> *src,
                                    const Real beta_dt) {
  auto v = riot::MakePack<ccmat::total_material_energy>(umd);
  auto vs = riot::MakePack<ccmat::total_material_energy>(src);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;
  PARTHENON_REQUIRE(vs.GetNBlocks() == nblocks,
                    "AddMaterialEnergySources: source pack does not match the state");

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::total_material_energy());
        for (int m = 0; m < nmat; m++) {
          auto energy =
              RiotLoop::make_var_view(idx_range, v, ccmat::total_material_energy(m));
          auto source =
              RiotLoop::make_var_view(idx_range, vs, ccmat::total_material_energy(m));
          RiotLoop::inner(idx_range,
                          [&](const auto kji) { energy(kji) += beta_dt * source(kji); });
        }
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AddMagneticWork
//! \brief After the bulk energy and face field updates, share the remaining magnetic
//! work by mass so that sum E_m = E - B^2/2 in each cell.
TaskStatus AddMagneticWork(MeshData<Real> *umd) {
  Hydro::FaceToCellB(umd, IndexDomain::interior);
  auto v = riot::MakePack<ccmat::rho, ccmat::total_material_energy,
                          ccbulk::total_material_energy, ccbulk::bfield>(umd);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(2);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto excess = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto msum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          excess(kji) =
              -pv(ccbulk::total_material_energy(), kji) +
              0.5 * (SQR(pv(ccbulk::bfield(0), kji)) + SQR(pv(ccbulk::bfield(1), kji)) +
                     SQR(pv(ccbulk::bfield(2), kji)));
          msum(kji) = 0.0;
        });
        idx_range.TeamBarrier();
        for (int m = 0; m < nmat; m++) {
          auto pv_m = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            excess(kji) += pv_m(ccmat::total_material_energy(), kji);
            msum(kji) += std::max(pv_m(ccmat::rho(), kji), 0.0);
          });
          idx_range.TeamBarrier();
        }
        for (int m = 0; m < nmat; m++) {
          auto pv_m = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real y = (msum(kji) > 0.0)
                               ? std::max(pv_m(ccmat::rho(), kji), 0.0) / msum(kji)
                               : 1.0 / nmat;
            pv_m(ccmat::total_material_energy(), kji) -= y * excess(kji);
          });
        }
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Closure::AddMaterialUpdateTasks
//! \brief Advance material volumes and energies using the stage densities.
parthenon::TaskID AddMaterialUpdateTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID before_update,
                                         parthenon::TaskID &field_deps,
                                         MeshData<Real> *umd, MeshData<Real> *u0md,
                                         Real gam0, Real gam1, Real beta_dt,
                                         bool do_explicit_resistivity) {
  auto update =
      tl.AddTask(before_update, UpdateMaterialState, umd, u0md, gam0, gam1, beta_dt);
  if (do_explicit_resistivity) {
    // The correction reads the stage magnetic field before UpdateFaceFields.
    update = tl.AddTask(update, Resistivity::ExplicitCorrection, umd, beta_dt);
    field_deps = update;
  }
  return update;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Closure::AddMaterialSourceTasks
//! \brief Apply the stage sources to the material energies, then record the cell delta.
parthenon::TaskID AddMaterialSourceTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID update,
                                         parthenon::TaskID update_b, MeshData<Real> *umd,
                                         MeshData<Real> *u0md, int partition,
                                         Real beta_dt) {
  auto *pm = umd->GetParentPointer();
  const auto &packages = pm->packages.AllPackages();
  // Each source writes the same material energies.
  auto add_source = [&](const char *name, auto &task) {
    const auto pkg = packages.find(name);
    if (pkg == packages.end()) return;
    auto *dudt =
        RiotUtils::GetOrAddSubsetPartition(pm, pkg->second, "dudt", partition).get();
    update = tl.AddTask(update, task, umd, dudt, beta_dt);
  };
  add_source("TNBurn", AddMaterialSources);
  add_source("gravity", AddMaterialEnergySources);
  add_source("strength", AddMaterialEnergySources);
  add_source("laser", Ionization::AddSourcesToMaterials);
  if (!update_b.empty()) {
    update = tl.AddTask(update | update_b, AddMagneticWork, umd);
  }
  return tl.AddTask(update, AccumulateCellDelta, umd, u0md);
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::SeedState
//! \brief Initialize E_m after problem generation, skipping restarts.
//! Without initial PTE, keep the energies set by the regions. Masked
//! materials lose their energy and any separately evolved momentum.
void SeedState(MeshBlock *pmb, ParameterInput *pin) {
  const bool apply_closure = pin->GetOrAddBoolean("regions", "apply_closure", true);
  auto pmbd = pmb->meshblock_data.Get();
  parthenon::BlockList_t block_list{pmbd->GetBlockSharedPointer()};
  MeshData<Real> md_block("SeedState::temp", block_list, pmbd->GetMeshPointer());
  md_block.GetBlockData(0) = pmbd;
  auto md = &md_block;
  if (apply_closure) {
    Multiphysics::FillInteriorDerivedFromBulk(md);
    ApplyPTE(md, IndexDomain::interior);
    Multiphysics::PostCommsFillDerivedBulk(md);
  }

  auto v = riot::MakePack<ccmat::total_material_energy, ccmat::rho, cm::sie,
                          ccbulk::velocity, ccmat::momentum>(md);
  const bool has_material_momenta = MaterialVelocities(pin);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return;
  // Preserve the host memory sweep, including inter-row ghosts in this block.
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        for (int m = 0; m < nmat; m++) {
          auto pv_m = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real ke = BulkKineticEnergy(pv, kji);
            const Real rhobar = pv_m(ccmat::rho(), kji);
            if (apply_closure) {
              pv_m(ccmat::total_material_energy(), kji) =
                  rhobar * (pv_m(cm::sie(), kji) + ke);
            } else if (rhobar == 0.0) {
              pv_m(ccmat::total_material_energy(), kji) = 0.0;
            }
            if (has_material_momenta && rhobar == 0.0) {
              for (int d = 0; d < 3; d++)
                pv_m(ccmat::momentum(d), kji) = 0.0;
            }
          });
        }
      });
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::MaskMaterialMomentumAndFillVelocity
//! \brief Return the kinetic energy per unit material mass after applying the cell mask.
template <typename MaterialView, typename Index>
KOKKOS_INLINE_FUNCTION static Real
MaskMaterialMomentumAndFillVelocity(const MaterialView &pv_m, Index kji, Real mask,
                                    Real rhobar) {
  Real ke = 0.0;
  for (int d = 0; d < 3; ++d) {
    Real &momentum = pv_m(ccmat::momentum(d), kji);
    momentum *= mask;
    const Real velocity = mask > 0.0 ? momentum / rhobar : 0.0;
    pv_m(cm::velocity(d), kji) = velocity;
    ke += 0.5 * velocity * velocity;
  }
  return ke;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::PostCommsFillDerivedMaterial
//! \brief Normalize volumes, mask trace materials and recover primitives, including
//! ghosts. Use material velocities when evolved separately. With ionization, subtract the
//! electron share before evaluating the ion EOS. Temperature and specific heat are ion
//! values. Pressure, bulk modulus and internal energy are totals.
void PostCommsFillDerivedMaterial(MeshData<Real> *md) {
  using RiotEOS::EOS_Array_t;
  auto pm = md->GetParentPointer();

  auto &materials = pm->packages.Get("materials");
  const auto &eos = materials->Param<EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");

  auto &hydro = pm->packages.Get("hydro");
  const Real mass_frac_thresh = hydro->Param<Real>("mass_frac_thresh");
  const Real vol_frac_thresh = hydro->Param<Real>("vol_frac_thresh");

  // The electrons, with ionization
  const bool electrons = pm->packages.Get("riot")->Param<bool>("do_ionization");
  EOS_Array_t electron_eos;
  parthenon::ParArray1D<int> nphase;
  Real Te_root_tol = 0.0;
  if (electrons) {
    electron_eos = materials->Param<EOS_Array_t>("d.d.electron_EOS");
    nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
    Te_root_tol = pm->packages.Get("ionization")->Param<Real>("Te_root_tol");
  }

  auto v = riot::MakePack<
      ccmat::total_material_energy, ccmat::rho, ccmat::volume_fraction,
      ccmat::internal_energy, cm::rho, cm::sie, cm::internal_energy, cm::temperature,
      cm::pressure, cm::bulk_modulus, cm::specific_heat, cm::lr_cache, cm::lT_cache,
      cm::ionization_zbar, ccbulk::rho, ccbulk::momentum, ccbulk::velocity,
      ccbulk::internal_energy, ccbulk::total_material_energy, ccbulk::pressure,
      ccbulk::bulk_modulus, ccbulk::temperature, ccmat::electron_internal_energy,
      cm::electron_sie, cm::electron_internal_energy, ccbulk::electron_internal_energy,
      ccbulk::electron_temperature, ccbulk::electron_pressure,
      ccbulk::electron_bulk_modulus, ccbulk::electron_gruneisen_parameter,
      ccmat::momentum, cm::velocity, ccbulk::bfield>(md);
  if (v.GetNBlocks() == 0) return;
  // With MHD the bulk total energy also holds the magnetic energy, which E_m does not
  const bool do_mhd = pm->packages.Get("hydro")->Param<bool>("do_mhd");
  if (do_mhd) Hydro::FaceToCellB(md, IndexDomain::entire);
  const bool has_material_momenta = MaterialVelocities(pm);

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, v.GetNBlocks(), md,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(2);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto vfrac_sum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto heat_sum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        const int nmat = v.GetSize(b, ccmat::rho());

        // Renormalize alpha and recompute the bulk density
        Multiphysics::derived::RenormalizeVolumeFractions(idx_range, v, b, nmat,
                                                          vol_frac_thresh, vfrac_sum);

        // Mask materials below the mass and volume fraction thresholds, and evaluate the
        // material primitives
        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            Real &alpha = pv_n(ccmat::volume_fraction(), kji);
            Real &rhobar = pv_n(ccmat::rho(), kji);
            Real &energy = pv_n(ccmat::total_material_energy(), kji);
            const Real mask = Multiphysics::derived::MaterialMask(
                pv, pv_n, kji, mass_frac_thresh, vol_frac_thresh);
            alpha *= mask;
            rhobar *= mask;
            energy *= mask;
            pv_n(cm::rho(), kji) = mask > 0.0 ? rhobar / alpha : 0.0;
            const Real ke =
                has_material_momenta
                    ? MaskMaterialMomentumAndFillVelocity(pv_n, kji, mask, rhobar)
                    : BulkKineticEnergy(pv, kji);
            pv_n(cm::sie(), kji) = (mask > 0.0) ? energy / rhobar - ke : 0.0;
          });
        }
        idx_range.TeamBarrier();

        // The electron temperature and shares, and the electron pressure and bulk modulus
        // of each material, which the ion ones are added to below
        if (electrons) {
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            std::array<int, MAX_MATERIALS> slice;
            MaterialArray rhobar_s, alpha_s, s_s;
            int ns = 0;
            for (int n = 0; n < nmat; n++) {
              v(b, cm::electron_sie(n), k, j, i) = 0.0;
              v(b, cm::electron_internal_energy(n), k, j, i) = 0.0;
              v(b, ccmat::electron_internal_energy(n), k, j, i) = 0.0;
              v(b, cm::pressure(n), k, j, i) = 0.0;
              v(b, cm::bulk_modulus(n), k, j, i) = 0.0;
              if (v(b, ccmat::rho(n), k, j, i) > 0.0) {
                slice[ns] = n;
                rhobar_s[ns] = v(b, ccmat::rho(n), k, j, i);
                alpha_s[ns] = v(b, ccmat::volume_fraction(n), k, j, i);
                ns++;
              }
            }
            closure_impl::LocalEosIndexer<RiotEOS::EOS> eos_e(
                slice.data(), eos_map.data(), electron_eos);
            RiotEOS::LambdaIndexerMultiCoord<decltype(v)> lambda(v, slice.data(), b, k, j,
                                                                 i);
            Real &T_e = pv(ccbulk::electron_temperature(), kji);
            T_e = relaxation_impl::ElectronShares(
                ns, eos_e, lambda, rhobar_s.data(), alpha_s.data(),
                pv(ccbulk::electron_internal_energy(), kji), T_e,
                pv(ccbulk::temperature(), kji), Te_root_tol, s_s.data());
            Real p_e = 0.0, K_e = 0.0, Gamma_e = 0.0;
            for (int q = 0; q < ns; q++) {
              const int n = slice[q];
              const Real rho_m = rhobar_s[q] / alpha_s[q];
              const Real sie_e = s_s[q] / rhobar_s[q];
              v(b, cm::electron_sie(n), k, j, i) = sie_e;
              v(b, cm::electron_internal_energy(n), k, j, i) = rho_m * sie_e;
              v(b, ccmat::electron_internal_energy(n), k, j, i) = s_s[q];
              v(b, cm::pressure(n), k, j, i) =
                  eos_e[q].PressureFromDensityTemperature(rho_m, T_e, lambda[q]);
              v(b, cm::bulk_modulus(n), k, j, i) =
                  eos_e[q].BulkModulusFromDensityTemperature(rho_m, T_e, lambda[q]);
              p_e += alpha_s[q] * v(b, cm::pressure(n), k, j, i);
              K_e += alpha_s[q] * v(b, cm::bulk_modulus(n), k, j, i);
              Gamma_e += alpha_s[q] * eos_e[q].GruneisenParamFromDensityTemperature(
                                          rho_m, T_e, lambda[q]);
            }
            pv(ccbulk::electron_pressure(), kji) = p_e;
            pv(ccbulk::electron_bulk_modulus(), kji) = K_e;
            pv(ccbulk::electron_gruneisen_parameter(), kji) = Gamma_e;
          });
          idx_range.TeamBarrier();
        }

        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          const int mat_id = v(b, ccmat::rho(n)).sparse_id;
          const int phase_id = v(b, ccmat::rho(n)).v;
          auto &eosm = eos(eos_from_matid(mat_id) + phase_id);
          auto eosmloop = [&](const auto &eosm_c) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              RiotEOS::LambdaIndexerSingle lambda(pv_n, kji);
              const Real rho_val = pv_n(cm::rho(), kji);
              const Real sie = pv_n(cm::sie(), kji);
              const bool present = (rho_val > 0.0);
              // The ion part, and the electron pressure and bulk modulus set above
              const Real sie_i = electrons ? sie - pv_n(cm::electron_sie(), kji) : sie;
              const Real p_e = electrons ? pv_n(cm::pressure(), kji) : 0.0;
              const Real K_e = electrons ? pv_n(cm::bulk_modulus(), kji) : 0.0;
              Real p = 0.0, K = 0.0;
              if (present) {
                p = eosm_c.PressureFromDensityInternalEnergy(rho_val, sie_i, lambda);
                K = eosm_c.BulkModulusFromDensityInternalEnergy(rho_val, sie_i, lambda);
              }
              pv_n(cm::pressure(), kji) = electrons ? p + p_e : p;
              pv_n(cm::bulk_modulus(), kji) = electrons ? K + K_e : K;
              pv_n(cm::temperature(), kji) =
                  present ? eosm_c.TemperatureFromDensityInternalEnergy(rho_val, sie_i,
                                                                        lambda)
                          : 0.0;
              pv_n(cm::specific_heat(), kji) =
                  present ? eosm_c.SpecificHeatFromDensityInternalEnergy(rho_val, sie_i,
                                                                         lambda)
                          : 0.0;
              pv_n(ccmat::internal_energy(), kji) = pv_n(ccmat::rho(), kji) * sie;
              pv_n(cm::internal_energy(), kji) = rho_val * sie;
            });
          };
          eosm.EvaluateDevice(eosmloop);
        }
        idx_range.TeamBarrier();

        // Bulk sums: those of pte mode, then the total energy, pressure and the heat
        // capacity weighted temperature
        Multiphysics::derived::SumBulk(idx_range, v, nmat);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv(ccbulk::total_material_energy(), kji) = 0.0;
          pv(ccbulk::pressure(), kji) = 0.0;
          pv(ccbulk::temperature(), kji) = 0.0;
          heat_sum(kji) = 0.0;
          if (has_material_momenta) {
            for (int d = 0; d < 3; ++d)
              pv(ccbulk::momentum(d), kji) = 0.0;
          }
        });
        idx_range.TeamBarrier();
        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real alpha = pv_n(ccmat::volume_fraction(), kji);
            const Real heat = pv_n(ccmat::rho(), kji) * pv_n(cm::specific_heat(), kji);
            pv(ccbulk::total_material_energy(), kji) +=
                pv_n(ccmat::total_material_energy(), kji);
            pv(ccbulk::pressure(), kji) += alpha * pv_n(cm::pressure(), kji);
            pv(ccbulk::temperature(), kji) += heat * pv_n(cm::temperature(), kji);
            heat_sum(kji) += heat;
            if (has_material_momenta) {
              for (int d = 0; d < 3; ++d)
                pv(ccbulk::momentum(d), kji) += pv_n(ccmat::momentum(d), kji);
            }
          });
          idx_range.TeamBarrier();
        }
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv(ccbulk::temperature(), kji) /= heat_sum(kji);
          if (do_mhd) {
            pv(ccbulk::total_material_energy(), kji) +=
                0.5 * (SQR(pv(ccbulk::bfield(0), kji)) + SQR(pv(ccbulk::bfield(1), kji)) +
                       SQR(pv(ccbulk::bfield(2), kji)));
          }
          if (has_material_momenta) {
            const Real irho = 1.0 / (pv(ccbulk::rho(), kji) + 1.e-100);
            for (int d = 0; d < 3; ++d)
              pv(ccbulk::velocity(d), kji) = pv(ccbulk::momentum(d), kji) * irho;
          } else {
            Multiphysics::derived::SyncBulkMomentum(pv, kji);
          }
        });
      });

  // Recompute the electron pseudo-entropy from the electron internal energy, as in pte
  // mode
  if (electrons) {
    Ionization::ConvertElectronEnergyEntropyWork(
        md, Ionization::EntropyDirection::ToEntropy, IndexDomain::entire);
  }
}

} // namespace Closure
