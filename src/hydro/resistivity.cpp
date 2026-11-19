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
//
// Ohmic resistivity for CT MHD, dB/dt = -curl(eta J) with J = curl B (Heaviside-Lorentz
// units) and eta the magnetic diffusivity. The resistive EMF eta J lives on the cell
// edges, like the ideal EMF, so the update keeps div B at round-off. The dissipated
// magnetic energy becomes internal energy, since the total energy includes B^2/2.

#include <set>
#include <vector>

#include <kokkos_abstraction.hpp>
#include <pack/sparse_pack/sparse_pack.hpp>
#include <parthenon/package.hpp>

#include "ct.hpp"
#include "hydro.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Hydro {

namespace {
using CT::Dir;
using CT::EdgeTE;
using TE = parthenon::TopologicalElement;

//! Add eta J_n to the E_n edge flux of bfield. Every field touched is node layout, so
//! this uses flat views over NN memory.
template <int n, int NDIM, typename Pack_t>
void AddResistiveEMFDir(MeshData<Real> *md, const Pack_t &v, const Real eta) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;
  constexpr int edge_dir = static_cast<int>(EdgeTE(n)) % 3 + 1;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, EdgeTE(n), TE::NN);
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, v, edge_dir);
        RiotLoop::inner(idx_range, [&](const auto e) {
          const auto [k, j, i] = idx_range.GetKJI(e);
          fv(ccbulk::bfield(), e) += eta * CT::EdgeCurrent<n, NDIM, ccbulk::bfield>(
                                               coords, k, j, i, pv, e, dp, dq);
        });
      });
}

template <int NDIM>
void AddResistiveEMFImpl(MeshData<Real> *md, const Real eta) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using parthenon::PDOpt;
  auto v = riot::MakePack<ccbulk::bfield>(md, std::vector<int>{},
                                          std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return;
  AddResistiveEMFDir<0, NDIM>(md, v, eta);
  AddResistiveEMFDir<1, NDIM>(md, v, eta);
  AddResistiveEMFDir<2, NDIM>(md, v, eta);
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Hydro::AddResistiveEMF
//! \brief Add the explicit resistive EMF eta J to the edge fluxes of bfield, after
//!        CalculateCornerEMF has filled them with the ideal EMF.
TaskStatus AddResistiveEMF(MeshData<Real> *md) {
  if (md->NumBlocks() == 0) return TaskStatus::complete;
  const Real eta =
      md->GetParentPointer()->packages.Get("hydro")->Param<Real>("resistivity");
  switch (md->GetParentPointer()->ndim) {
  case 1:
    AddResistiveEMFImpl<1>(md, eta);
    break;
  case 2:
    AddResistiveEMFImpl<2>(md, eta);
    break;
  default:
    AddResistiveEMFImpl<3>(md, eta);
  }
  return TaskStatus::complete;
}

} // namespace Hydro
