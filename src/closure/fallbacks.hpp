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
#ifndef CLOSURE_FALLBACKS_HPP_
#define CLOSURE_FALLBACKS_HPP_
// This file was made in part with generative AI.

#include <array>

#include <singularity-eos/closure/mixed_cell_models.hpp>

#include "closure/relaxation.hpp"
#include "microphysics/pte_closure.hpp"

namespace Closure::Fallback {
using relaxation_impl::ValidVolumeFraction;
using RiotLimits::MAX_MATERIALS;

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::Fallback::IdealGasPTEProjection
//! \brief Compute the equilibrium volume fractions and specific internal energies of an
//! ideal-gas mixture at fixed material masses and total internal energy.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
IdealGasPTEProjection(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
                      const Real *rhobar, const Real rhoe, const Real tfloor, Real *alpha,
                      Real *sie) {
  Real heat_capacity = 0.0, pressure_per_temperature = 0.0;
  for (int m = 0; m < n; ++m) {
    const auto coeff = closure_impl::GetIdealGasCoefficients(eos[m], lambda[m]);
    sie[m] = coeff.cv;
    alpha[m] = rhobar[m] * coeff.gm1_cv;
    heat_capacity += rhobar[m] * coeff.cv;
    pressure_per_temperature += alpha[m];
  }
  if (!(heat_capacity > 0.0 && pressure_per_temperature > 0.0)) return false;
  const Real T = rhoe / heat_capacity;
  if (!(T >= tfloor)) return false;
  for (int m = 0; m < n; ++m) {
    alpha[m] /= pressure_per_temperature;
    if (!ValidVolumeFraction(alpha[m])) return false;
    sie[m] *= T;
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::Fallback::GeneralPTEProjection
//! \brief The PTE state P(X*) with the cell's masses and total internal energy
//! rhoe.  The volume fractions and temperature come from the existing PTE solver.  The
//! material energies are e_m(rho_m, T), with the residual distributed by the heat
//! capacities C_m = rhobar_m c_v,m, so that the partial internal energies sum to rhoe.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
GeneralPTEProjection(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
                     const Real *rhobar, const Real *a_star, const Real rhoe,
                     const Real Tguess, const Real tfloor,
                     const singularity::MixParams &pte_params, Real *alpha, Real *sie) {
  std::array<Real, MAX_MATERIALS> rho_s, temp_s, press_s, cv_s;
  std::array<Real, singularity::PTESolverRhoTRequiredScratch(MAX_MATERIALS)> scratch;
  Real rho = 0.0;
  for (int m = 0; m < n; m++) {
    alpha[m] = a_star[m];
    rho_s[m] = rhobar[m] / a_star[m];
    temp_s[m] = Tguess;
    press_s[m] = eos[m].PressureFromDensityTemperature(rho_s[m], Tguess, lambda[m]);
    sie[m] = eos[m].InternalEnergyFromDensityTemperature(rho_s[m], Tguess, lambda[m]);
    rho += rhobar[m];
  }
  constexpr Real vfrac_tot = 1.0;
  EosIndexer_t eos_pte = eos;
  LambdaIndexer_t lambda_pte = lambda;
  std::array<Real *, 5> scr{rho_s.data(), alpha, sie, temp_s.data(), press_s.data()};
  singularity::PTESolverRhoT<EosIndexer_t, Real *, LambdaIndexer_t> method(
      n, eos_pte, vfrac_tot, rhoe / rho, scr[0], scr[1], scr[2], scr[3], scr[4],
      lambda_pte, scratch.data(), Tguess, pte_params);
  const auto status = singularity::PTESolver(method);
  if (!status.converged || !(temp_s[0] >= tfloor)) return false;

  // Distribute the energy residual by heat capacity
  Real resid = rhoe, csum = 0.0;
  for (int m = 0; m < n; m++) {
    if (!ValidVolumeFraction(alpha[m])) return false;
    cv_s[m] = rhobar[m] * eos[m].SpecificHeatFromDensityTemperature(rhobar[m] / alpha[m],
                                                                    temp_s[0], lambda[m]);
    resid -= rhobar[m] * sie[m];
    csum += cv_s[m];
  }
  if (csum == 0.0) return false;
  for (int m = 0; m < n; m++) {
    sie[m] += resid * cv_s[m] / (csum * rhobar[m]);
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::Fallback::RungOnePTE
//! \brief Compute the pressure-temperature equilibrium target for the relaxation blend.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
RungOnePTE(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
           const Real *rhobar, const Real *a_star, const Real rhoe, const Real Tguess,
           const Real tfloor, const bool use_general_pte,
           const singularity::MixParams &params, Real *alpha, Real *sie) {
  if (use_general_pte) {
    return GeneralPTEProjection(n, eos, lambda, rhobar, a_star, rhoe, Tguess, tfloor,
                                params, alpha, sie);
  }
  return IdealGasPTEProjection(n, eos, lambda, rhobar, rhoe, tfloor, alpha, sie);
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Fallback::RungTwoAdvected
//! \brief Restore the normalized advected fractions and material energies.
KOKKOS_INLINE_FUNCTION void RungTwoAdvected(const int n, const Real *a_star,
                                            const Real *e_star, Real *alpha, Real *sie) {
  for (int s = 0; s < n; ++s) {
    alpha[s] = a_star[s];
    sie[s] = e_star[s];
  }
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::Fallback::MeetsTemperatureFloor
//! \brief Accept the EOS floor energy even when inversion rounds its temperature down.
KOKKOS_INLINE_FUNCTION bool MeetsTemperatureFloor(const Real T, const Real tfloor,
                                                  const Real sie, const Real floor_sie) {
  const Real tol = 8.0 * std::numeric_limits<Real>::epsilon() * std::abs(tfloor);
  return T >= tfloor - tol || (T < tfloor && sie == floor_sie);
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::Fallback::RungThreeThermalRepair
//! \brief Repair cold materials at fixed density using energy available above the floor.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
RungThreeThermalRepair(const int n, const EosIndexer_t &eos,
                       const LambdaIndexer_t &lambda, const Real *rhobar,
                       const Real *alpha, const Real *temperature, const Real tfloor,
                       const Real target, const bool allow_floor, Real *sie,
                       Real *floor_sie, Real *trial, bool &conservative) {
  Real available = 0.0, needed = 0.0;
  for (int s = 0; s < n; ++s) {
    const Real rho = rhobar[s] / alpha[s];
    floor_sie[s] = eos[s].InternalEnergyFromDensityTemperature(rho, tfloor, lambda[s]);
    const Real margin = rhobar[s] * (sie[s] - floor_sie[s]);
    if (temperature[s] < tfloor) {
      if (!(margin <= 0.0)) return false;
      needed -= margin;
    } else {
      if (!(margin >= 0.0)) return false;
      available += margin;
    }
  }

  // A successful solve may use the ordinary floor if the cell cannot fund repair.
  const Real budget_tol = n * std::numeric_limits<Real>::epsilon() * available;
  const bool funded = needed - available <= budget_tol;
  conservative = funded;
  if (!funded && !allow_floor) return false;
  auto try_target = [&](const Real T) {
    Real transfer = 0.0;
    for (int s = 0; s < n; ++s) {
      if (temperature[s] >= tfloor) continue;
      trial[s] = T == tfloor ? floor_sie[s]
                             : eos[s].InternalEnergyFromDensityTemperature(
                                   rhobar[s] / alpha[s], T, lambda[s]);
      if (!(trial[s] >= floor_sie[s])) return false;
      transfer += rhobar[s] * (trial[s] - sie[s]);
    }
    if (funded && !(transfer - available <= budget_tol)) return false;
    Real fraction = 0.0;
    if (funded && available > 0.0 && transfer > 0.0) {
      fraction = available - transfer <= budget_tol ? 1.0 : transfer / available;
    }
    for (int s = 0; s < n; ++s) {
      if (temperature[s] >= tfloor) {
        trial[s] = fraction == 1.0
                       ? floor_sie[s]
                       : Kokkos::fma(-fraction, sie[s] - floor_sie[s], sie[s]);
      }
      const Real result = eos[s].TemperatureFromDensityInternalEnergy(
          rhobar[s] / alpha[s], trial[s], lambda[s]);
      if (!MeetsTemperatureFloor(result, tfloor, trial[s], floor_sie[s])) return false;
    }
    return true;
  };
  const bool reached_target = funded && target > tfloor && try_target(target);
  if (!reached_target && !try_target(tfloor)) return false;
  for (int s = 0; s < n; ++s)
    sie[s] = trial[s];
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::Fallback::StoredFloor
//! \brief Round the material total energy up to retain the floor through FillDerived.
KOKKOS_INLINE_FUNCTION Real StoredFloor(const Real floor_sie, const Real mass,
                                        const Real ke, const Real electron_energy) {
  auto recover = [&](const Real E) { return E / mass - ke - electron_energy / mass; };
  const Real energy = mass * (floor_sie + ke) + electron_energy;
  if (recover(energy) >= floor_sie) return energy;
  const Real up = Kokkos::nextafter(energy, std::numeric_limits<Real>::max());
  if (recover(up) >= floor_sie) return up;
  const Real corrected = up + mass * (floor_sie - recover(up));
  return recover(corrected) >= floor_sie
             ? corrected
             : Kokkos::nextafter(corrected, std::numeric_limits<Real>::max());
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::Fallback::BalanceStoredRepair
//! \brief Reconcile the stored energy changes within roundoff of the energy exchanged.
template <typename OriginalEnergy>
KOKKOS_INLINE_FUNCTION bool BalanceStoredRepair(const int n,
                                                const OriginalEnergy &original,
                                                const Real *minimum, Real *energy) {
  Real excess = 0.0, exchanged = 0.0;
  for (int s = 0; s < n; ++s) {
    const Real change = energy[s] - original(s);
    excess += change;
    exchanged += std::abs(change);
  }
  const Real tol = n * std::numeric_limits<Real>::epsilon() * exchanged;
  for (int s = 0; s < n && std::abs(excess) > tol; ++s) {
    const Real adjusted = std::max(minimum[s], energy[s] - excess);
    const Real remaining = excess + (adjusted - energy[s]);
    if (std::abs(remaining) < std::abs(excess)) {
      energy[s] = adjusted;
      excess = remaining;
    }
  }
  return std::abs(excess) <= tol;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Fallback::RungFourDeleteLightest
//! \brief Remove the least-mass material from the cell and its active material list.
template <typename Remove>
KOKKOS_INLINE_FUNCTION void RungFourDeleteLightest(int &n, int *slice, const Real *rhobar,
                                                   const Remove &remove) {
  int smin = 0;
  for (int s = 1; s < n; ++s) {
    if (rhobar[s] < rhobar[smin]) smin = s;
  }
  remove(slice[smin]);
  for (int s = smin; s < n - 1; ++s) {
    slice[s] = slice[s + 1];
  }
  --n;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Fallback::RungFiveAbortEmptyCell
//! \brief Report the cell and material states and abort when no usable material state
//! remains.
template <typename Coords>
KOKKOS_INLINE_FUNCTION void
RungFiveAbortEmptyCell(const int nmat, const Real *old, const Coords &coords, const int b,
                       const int k, const int j, const int i, const Real rho,
                       const Real ux, const Real uy, const Real uz) {
  printf("closure: no admissible state  b=%d k=%d j=%d i=%d  x=%g y=%g z=%g  "
         "rho=%g u=(%g %g %g)\n",
         b, k, j, i, coords.template Xc<parthenon::X1DIR>(i),
         coords.template Xc<parthenon::X2DIR>(j), coords.template Xc<parthenon::X3DIR>(k),
         rho, ux, uy, uz);
  for (int m = 0; m < nmat; m++) {
    printf("  initial m=%d alpha=%.17g rhobar=%.17g rhobarE=%.17g\n", m,
           old[m * comp::size + comp::alpha], old[m * comp::size + comp::rhobar],
           old[m * comp::size + comp::energy]);
  }
  PARTHENON_FAIL("closure: aborting on a cell with no admissible state");
}

} // namespace Closure::Fallback
#endif // CLOSURE_FALLBACKS_HPP_
