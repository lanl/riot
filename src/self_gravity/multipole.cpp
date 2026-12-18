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
// This file was made in part with generative AI.

#include <string>

#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "self_gravity/multipole.hpp"
#include "variables.hpp"

namespace SelfGravity {
using namespace parthenon::driver::prelude;

MultipoleSolver::MultipoleSolver(ParameterInput *pin, StateDescriptor *pkg) {
  const std::string block_name = "self_gravity";

  const int lmax = pin->GetOrAddInteger(block_name, "lmax", 0, "Multipole order");
  // TODO(AH): Change this as higher orders are implemented
  PARTHENON_REQUIRE(lmax == 0, "Self-gravity: only lmax = 0 is implemented");

  static const parthenon::MetadataFlag OperatorSplit =
      Metadata::GetOrAddFlag(riot::metadata::OperatorSplit);
  pkg->AddField<phi>(
      Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy, OperatorSplit}));

  // Default value for nrbin_: 4 * nx1
  const int nrbin_default = 4 * pin->GetInteger("parthenon/mesh", "nx1");
  this->nrbin_ =
      pin->GetOrAddInteger(block_name, "nrbin", nrbin_default, "Number of radial bins");

  // Where to apply center-of-mass correction
  std::string center =
      pin->GetOrAddString(block_name, "center", "com", {"origin", "com", "fixed"},
                          "Expansion center: origin, center of mass, or fixed point");
  center_ = {0.0, 0.0, 0.0};
  com_update_ = (center == "com"); // Only com mode needs update
  if (center == "fixed") {
    center_[0] = pin->GetReal(block_name, "center_x1");
    center_[1] = pin->GetReal(block_name, "center_x2");
    center_[2] = pin->GetReal(block_name, "center_x3");
  }

  // Per-rank bin buffers, shared by all partitions on the rank
  m_local_ = Kokkos::View<Real *>("m_local", nrbin_);
  m_enc_ = Kokkos::View<Real *>("m_enc", nrbin_ + 1);
  reduce_mass_.val.resize(nrbin_, 0.0);
}

namespace {
// Set phi = 0 everywhere, ghosts included (the source reads the first ghost layer)
TaskStatus ZeroPotential(MeshData<Real> *md) {
  if (md->NumBlocks() == 0) return TaskStatus::complete;
  auto vphi = riot::MakePack<phi>(md);
  const int nblocks = vphi.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv_phi = RiotLoop::make_pack_view(idx_range, vphi);
        RiotLoop::inner(idx_range, [&](const auto kji) { pv_phi(phi(), kji) = 0.0; });
      });
  return TaskStatus::complete;
}
} // namespace

// stub: phi = 0 until the monopole replaces it in step 7
TaskID MultipoleSolver::AddPotentialTasks(TaskList &tl, TaskID dep, Mesh *pmesh,
                                          int partition, Real stage_time) {
  auto &md_base = pmesh->mesh_data.GetOrAdd("base", partition);
  return tl.AddTask(dep, ZeroPotential, md_base.get());
}

} // namespace SelfGravity
