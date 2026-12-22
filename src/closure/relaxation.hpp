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

#include "microphysics/eos_riot.hpp"

namespace Closure::relaxation_impl {
using parthenon::Real;

//! \brief A reduced pressure weight is a recovery decision, never convergence of
//! the requested equations. Only the driver may elect to keep that result.
enum class CoupledOutcome { failed, full, reduced };

//! \brief Outcome and fraction of the requested pressure weight applied.
struct CoupledResult {
  CoupledOutcome outcome;
  Real pressure_fraction;
};

// Host entry point for single-cell verification. The mesh driver instantiates
// the same implementation with material and EOS indexers on device.
CoupledResult SolveCoupled(int n, const RiotEOS::EOS *eos, Real *const *lambda,
                           const Real *mass, const Real *a0, const Real *e0, Real wp,
                           Real wT, Real tol, int max_iter, Real *alpha, Real *sie,
                           bool allow_reduced, bool table_only = true);

} // namespace Closure::relaxation_impl
#endif // CLOSURE_RELAXATION_HPP_
