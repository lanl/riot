//========================================================================================
// (C) (or copyright) 2023-2026. Triad National Security, LLC. All rights reserved.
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
#ifndef MULTIPHYSICS_FILL_SHARED_DERIVED_HPP_
#define MULTIPHYSICS_FILL_SHARED_DERIVED_HPP_
// This file was made in part with generative AI.

#include <algorithm>

#include <parthenon/package.hpp>
using namespace parthenon::package::prelude;

#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

namespace Multiphysics {

void PostCommsFillDerived(MeshData<Real> *rc);
void PostCommsFillDerivedBulk(MeshData<Real> *md);
void FillInteriorDerived(MeshData<Real> *rc);
void FillInteriorDerivedFields(MeshData<Real> *md, bool from_bulk, bool apply_closure);
void FillInteriorBlockDerived(std::shared_ptr<MeshBlockData<Real>> pmbd,
                              bool apply_closure = true);

// Helpers shared by the post-comms fills of both state representations (the bulk state of
// pte mode, PostCommsFillDerivedBulk, and the material state of relaxation mode,
// Closure::PostCommsFillDerivedMaterial)
namespace derived {

//----------------------------------------------------------------------------------------
//! \fn  void Multiphysics::derived::RenormalizeVolumeFractions
//! \brief Zeroes the volume fractions below vol_frac_thresh and renormalizes the rest to
//! sum to one (which repairs prolongated ghosts), and sets the bulk density from the
//! floored material densities.  vfrac_sum is per-point scratch.
template <typename IdxRange_t, typename Pack_t, typename Scratch_t>
KOKKOS_INLINE_FUNCTION void
RenormalizeVolumeFractions(const IdxRange_t &idx_range, const Pack_t &v, const int b,
                           const int nmat, const Real vol_frac_thresh,
                           const Scratch_t &vfrac_sum) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  auto pv = RiotLoop::make_pack_view(idx_range, v);
  for (int n = 0; n < nmat; n++) {
    auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
    RiotLoop::inner(idx_range, [&](const auto kji) {
      const Real vf = pv_n(ccmat::volume_fraction(), kji);
      pv_n(ccmat::volume_fraction(), kji) = (vf > vol_frac_thresh) ? vf : 0.0;
      vfrac_sum(kji) = (n == 0) ? pv_n(ccmat::volume_fraction(), kji)
                                : (vfrac_sum(kji) + pv_n(ccmat::volume_fraction(), kji));
    });
    idx_range.TeamBarrier();
  }
  for (int n = 0; n < nmat; n++) {
    auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
    RiotLoop::inner(idx_range, [&](const auto kji) {
      pv(ccbulk::rho(), kji) =
          (n == 0) ? std::max(pv_n(ccmat::rho(), kji), 0.0)
                   : (pv(ccbulk::rho(), kji) + std::max(pv_n(ccmat::rho(), kji), 0.0));
      pv_n(ccmat::volume_fraction(), kji) /= std::max(vfrac_sum(kji), 1.0e-16);
    });
    idx_range.TeamBarrier();
  }
}

//----------------------------------------------------------------------------------------
//! \fn  Real Multiphysics::derived::MaterialMask
//! \brief 1 if the material is above the mass and volume fraction thresholds, else 0
template <typename PackView_t, typename SparseView_t, typename Idx_t>
KOKKOS_FORCEINLINE_FUNCTION Real MaterialMask(const PackView_t &pv,
                                              const SparseView_t &pv_n, const Idx_t kji,
                                              const Real mass_frac_thresh,
                                              const Real vol_frac_thresh) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  return 1.0 * (pv_n(ccmat::rho(), kji) > mass_frac_thresh * pv(ccbulk::rho(), kji) &&
                pv_n(ccmat::volume_fraction(), kji) > vol_frac_thresh);
}

//----------------------------------------------------------------------------------------
//! \fn  void Multiphysics::derived::SumBulk
//! \brief The bulk density, internal energy and bulk modulus as sums over the (masked)
//! materials
template <typename IdxRange_t, typename Pack_t>
KOKKOS_INLINE_FUNCTION void SumBulk(const IdxRange_t &idx_range, const Pack_t &v,
                                    const int nmat) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  auto pv = RiotLoop::make_pack_view(idx_range, v);
  RiotLoop::inner(idx_range, [&](const auto kji) {
    pv(ccbulk::rho(), kji) = 0.0;
    pv(ccbulk::internal_energy(), kji) = 0.0;
    pv(ccbulk::bulk_modulus(), kji) = 0.0;
  });
  idx_range.TeamBarrier();
  for (int n = 0; n < nmat; n++) {
    auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
    RiotLoop::inner(idx_range, [&](const auto kji) {
      pv(ccbulk::rho(), kji) += pv_n(ccmat::rho(), kji);
      pv(ccbulk::internal_energy(), kji) += pv_n(ccmat::internal_energy(), kji);
      pv(ccbulk::bulk_modulus(), kji) +=
          pv_n(ccmat::volume_fraction(), kji) * pv_n(cm::bulk_modulus(), kji);
    });
    idx_range.TeamBarrier();
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void Multiphysics::derived::SyncBulkMomentum
//! \brief The bulk momentum from the (masked) bulk density and the bulk velocity
template <typename PackView_t, typename Idx_t>
KOKKOS_FORCEINLINE_FUNCTION void SyncBulkMomentum(const PackView_t &pv, const Idx_t kji) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  const Real rho_val = pv(ccbulk::rho(), kji);
  pv(ccbulk::momentum(0), kji) = rho_val * pv(ccbulk::velocity(0), kji);
  pv(ccbulk::momentum(1), kji) = rho_val * pv(ccbulk::velocity(1), kji);
  pv(ccbulk::momentum(2), kji) = rho_val * pv(ccbulk::velocity(2), kji);
}

} // namespace derived

} // namespace Multiphysics

#endif // MULTIPHYSICS_FILL_SHARED_DERIVED_HPP_
