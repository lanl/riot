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
#ifndef CLOSURE_DEPOSIT_HPP_
#define CLOSURE_DEPOSIT_HPP_

#include <array>

#include <Kokkos_Core.hpp>

#include "closure/pte_closure.hpp"
#include "microphysics/eos_riot.hpp"
#include "riot_limits.hpp"
#include "variables.hpp"

namespace Closure {

//----------------------------------------------------------------------------------------
//! \fn  void Closure::DepositEnergy
//! \brief Deposit the cell energy dE into E_m. Each material takes its EOS energy change
//! at fixed density from T0(m) to T1(m), and the rest is shared by heat capacity at
//! T1(m) or, if those do not sum positive, by mass. A pure cell takes all of dE.
template <typename Pack, typename T0_t, typename T1_t>
KOKKOS_INLINE_FUNCTION void DepositEnergy(const Real dE, const RiotEOS::EOS_Array_t &eos,
                                          const int *eos_map, const Pack &v, const int b,
                                          const int k, const int j, const int i,
                                          const T0_t &T0, const T1_t &T1) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  auto S = [&](const int m) -> Real & {
    return v(b, ccmat::total_material_energy(m), k, j, i);
  };

  std::array<int, RiotLimits::MAX_MATERIALS> slice;
  int n = 0;
  const int nmat = v.GetSize(b, ccmat::rho());
  for (int m = 0; m < nmat; m++) {
    if (v(b, ccmat::rho(m), k, j, i) > 0.0) slice[n++] = m;
  }
  if (n == 0) return;
  if (n == 1) {
    S(slice[0]) += dE;
    return;
  }

  if (dE == 0.0) {
    bool exchanged_energy = false;
    for (int s = 0; s < n; ++s) {
      const int m = slice[s];
      exchanged_energy |= T1(m) != T0(m);
    }
    if (!exchanged_energy) return;
  }

  // The EOS energy changes and the heat capacities at T1
  closure_impl::LocalEosIndexer<RiotEOS::EOS> eos_c(slice.data(), eos_map, eos);
  RiotEOS::LambdaIndexerMultiCoord<Pack> lambda_c(v, slice.data(), b, k, j, i);
  std::array<Real, RiotLimits::MAX_MATERIALS> s_s, c_s;
  Real ssum = 0.0, csum = 0.0;
  for (int s = 0; s < n; s++) {
    const int m = slice[s];
    const Real rhob = v(b, ccmat::rho(m), k, j, i);
    const Real rho = v(b, cm::rho(m), k, j, i);
    const Real t0 = T0(m);
    const Real t1 = T1(m);
    const Real e0 = eos_c[s].InternalEnergyFromDensityTemperature(rho, t0, lambda_c[s]);
    const Real e1 = eos_c[s].InternalEnergyFromDensityTemperature(rho, t1, lambda_c[s]);
    s_s[s] = (t1 == t0) ? 0.0 : rhob * (e1 - e0);
    c_s[s] = rhob * eos_c[s].SpecificHeatFromDensityTemperature(rho, t1, lambda_c[s]);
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
}

} // namespace Closure

#endif // CLOSURE_DEPOSIT_HPP_
