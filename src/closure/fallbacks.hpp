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

#include <algorithm>
#include <limits>

#include "closure/closure.hpp"

namespace Closure::Fallback {

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Fallback::RungOneAdvected
//! \brief Restore the normalized advected fractions and material energies.
KOKKOS_INLINE_FUNCTION void RungOneAdvected(const int n, const Real *a_star,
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
//! \fn  bool Closure::Fallback::RungTwoThermalRepair
//! \brief Repair cold materials at fixed density using energy available above the floor.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
RungTwoThermalRepair(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
                     const Real *rhobar, const Real *alpha, const Real *temperature,
                     const Real tfloor, const Real target, const bool allow_floor,
                     Real *sie, Real *floor_sie, Real *trial, bool &conservative) {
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

  // A lone remaining material may use the ordinary floor if repair is unfunded.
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
  Real excess = 0.0, magnitude = 0.0;
  for (int s = 0; s < n; ++s) {
    excess += energy[s] - original(s);
    magnitude += std::max(std::abs(energy[s]), std::abs(original(s)));
  }
  const Real tol = n * std::numeric_limits<Real>::epsilon() * magnitude;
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
//! \fn  void Closure::Fallback::RungThreeDeleteLightest
//! \brief Remove the least-mass material from the cell and its active material list.
template <typename Remove>
KOKKOS_INLINE_FUNCTION void
RungThreeDeleteLightest(int &n, int *slice, const Real *rhobar, const Remove &remove) {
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
//! \fn  void Closure::Fallback::RungFourAbortEmptyCell
//! \brief Report the cell and material states and abort when no usable material state
//! remains.
template <typename Coords>
KOKKOS_INLINE_FUNCTION void
RungFourAbortEmptyCell(const int nmat, const Real *old, const Coords &coords, const int b,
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
