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
// This file was made in part with generative AI.

#ifndef IONIZATION_CONDUCTION_SOLVER_HPP_
#define IONIZATION_CONDUCTION_SOLVER_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include <parthenon/package.hpp>
#include <utils/reductions.hpp>

#include "ionization/ionization.hpp"
#include "ionization/ionization_base.hpp"
#include "variables.hpp"

namespace Ionization {

// Temperature variable the conduction of a species is solved for. For the electrons it is
// the electron temperature itself. For the ions it is a work copy of the bulk (ion)
// temperature, filled at the start of each conduction step: the solve needs its ghost
// values prolongated like the Newton correction (unlimited linear), while the bulk
// temperature keeps the prolongation hydro registers for it. The derived-state refresh
// after the step recomputes the bulk temperature from the updated energies.
template <TransportSpecies Species>
using ConductionTemperatureVar =
    std::conditional_t<Species == TransportSpecies::Electron,
                       cell_variables::cell_averaged::bulk::electron_temperature,
                       Ionization::ion_conduction_temperature>;

// Whether thermal conduction of the given species is enabled.
template <TransportSpecies Species>
inline bool ConductionEnabled(const parthenon::StateDescriptor &pkg) {
  return Species == TransportSpecies::Electron
             ? pkg.Param<bool>("electron_thermal_conduction")
             : pkg.Param<bool>("ion_thermal_conduction");
}

// Thermal energy density of the species whose conduction is being solved: the electron
// internal energy, or the ion internal energy, i.e. the total internal energy less the
// electron internal energy. The conserved total material energy must not be used for
// the ions: it also holds the kinetic (and magnetic) energy, which is not conducted and
// which the equation of state knows nothing about. Requires a refreshed
// ccbulk::internal_energy (the total internal energy, derived in FillDerived).
template <TransportSpecies Species, class PackView, class Idx>
KOKKOS_FORCEINLINE_FUNCTION Real ConductionEnergy(const PackView &pv, const Idx kji) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  if constexpr (Species == TransportSpecies::Electron) {
    return pv(ccbulk::electron_internal_energy(), kji);
  } else {
    return pv(ccbulk::internal_energy(), kji) -
           pv(ccbulk::electron_internal_energy(), kji);
  }
}

// Signed temperature increment for a one-sided finite difference at T, shared by the
// electron and ion conduction. It is directed toward where the iteration is heading, i.e.
// the sign of the displacement T - T_start accumulated since the start of the conduction
// step (forward when there is no displacement yet). The slope over that side is the one
// the next Newton step sees. T_start is defined in ghost cells too, so the choice does
// not depend on the domain decomposition.
KOKKOS_FORCEINLINE_FUNCTION Real OneSidedDifferenceStep(const Real T, const Real T_start,
                                                        const Real relative_step) {
  Real h = relative_step * std::max(std::abs(T), Real(1.0));
  const Real displacement = T - T_start;
  if (std::isfinite(displacement) && displacement < 0.0 && T - h > 0.0) h = -h;
  return h;
}

// Second evaluation point for the one-sided finite differences of quantities that depend
// on temperature through the ionization state (the conductivity and the electron heat
// capacity). The first point (T, zA) is already known to the caller.
//  * Direction: see OneSidedDifferenceStep.
//  * Size: start from 1e-3 T and shrink by 4x (at most 3 times) while the ionization
//    state changes by more than 10% across the interval, so that steep ionization fronts
//    are resolved; smooth regions never take a second evaluation.
KOKKOS_FORCEINLINE_FUNCTION void
OneSidedDifferencePoint(const Real mu, const Real znuc, const Real rho, const Real T,
                        const Real T_start, const Real zA, const bool fully_ionized,
                        Real &tB, Real &zB) {
  constexpr Real initial_relative_step = 1.e-3;
  constexpr Real max_relative_zbar_change = 0.1;
  constexpr Real zbar_scale_floor = 1.e-2;
  constexpr Real shrink = 0.25;
  constexpr int max_shrinks = 3;
  Real h = OneSidedDifferenceStep(T, T_start, initial_relative_step);
  for (int n = 0;; ++n) {
    tB = T + h;
    zB = znuc;
    ComputeIonizationState(mu, znuc, rho, tB, zB, fully_ionized);
    if (n == max_shrinks ||
        std::abs(zB - zA) <=
            max_relative_zbar_change * std::max(std::abs(zA), zbar_scale_floor))
      break;
    h *= shrink;
  }
}

//----------------------------------------------------------------------------------------
//! \struct Ionization::ConductionReductions
//! \brief Global reductions used by the nonlinear conduction solve.
//!
//! Each AllReduce owns a duplicated MPI communicator, which is expensive to create, so
//! they are built once in Initialize and shared by every conduction solve (the electron
//! and ion steps and all retry attempts run one at a time, and every solve sets the
//! reduction value before use).
struct ConductionReductions {
  std::shared_ptr<parthenon::AllReduce<Real>> residual_norm =
      std::make_shared<parthenon::AllReduce<Real>>();
  std::shared_ptr<parthenon::AllReduce<Real>> correction_norm =
      std::make_shared<parthenon::AllReduce<Real>>();
  std::shared_ptr<parthenon::AllReduce<Real>> temperature_minimum =
      std::make_shared<parthenon::AllReduce<Real>>();
#ifndef NDEBUG
  std::shared_ptr<parthenon::AllReduce<Real>> jacobian_check_difference_norm =
      std::make_shared<parthenon::AllReduce<Real>>();
  std::shared_ptr<parthenon::AllReduce<Real>> jacobian_check_analytic_norm =
      std::make_shared<parthenon::AllReduce<Real>>();
#endif

  // A reduction left in flight by an aborted solve would make the next StartReduce a
  // no-op; start every solve from a clean state.
  void Reset() {
    residual_norm->active = false;
    correction_norm->active = false;
    temperature_minimum->active = false;
#ifndef NDEBUG
    jacobian_check_difference_norm->active = false;
    jacobian_check_analytic_norm->active = false;
#endif
  }
};

//----------------------------------------------------------------------------------------
//! \struct Ionization::ConductionNewtonControl
//! \brief Host-side state shared by the tasks of one nonlinear conduction solve: residual
//! norms, the line-search step, the inexact-Newton forcing, and convergence flags. One
//! instance exists per solve attempt.
struct ConductionNewtonControl {
  Real baseline_residual_rms = std::numeric_limits<Real>::infinity();
  Real residual_rms = std::numeric_limits<Real>::infinity();
  // Global floor for trial temperatures: the minimum start-of-step temperature.
  Real temperature_floor = 0.0;
  // Fraction of the Newton correction applied by the current line-search trial.
  Real step = 1.0;
  // False if the linear solve returned a non-finite correction; the trial is then the
  // unchanged iterate.
  bool correction_finite = true;
  // Inexact-Newton forcing state: residual at the start of the previous nonlinear
  // iteration and the relative linear-solve tolerance used for it.
  Real previous_baseline_residual_rms = std::numeric_limits<Real>::infinity();
  Real linear_forcing = 0.0;
  int backtracks = 0;
  int iteration = 0;
  bool retry_line_search = false;
  bool line_search_failed = false;
  bool converged = false;
  bool convergence_checked = false;
};

} // namespace Ionization

#endif // IONIZATION_CONDUCTION_SOLVER_HPP_
