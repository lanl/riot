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

#include "diagnostics/masses.hpp"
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
  nrbin_ =
      pin->GetOrAddInteger(block_name, "nrbin", nrbin_default, "Number of radial bins");

  // Maximum binning radius (relative to center-of-mass)
  // Default: (x1min + x1max) / 2
  Real x1min = pin->GetReal("parthenon/mesh", "x1min");
  Real x1max = pin->GetReal("parthenon/mesh", "x1max");
  const Real rmax_default = (x1min + x1max) / 2.0;
  rmax_ = pin->GetOrAddReal(
      block_name, "rmax", rmax_default,
      "Maximum radius relative to center of mass for which to bin mass");
  dr_ = rmax_ / nrbin_;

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
  inert_matid_ = pkg->Param<int>("inert_matid");
  reduce_com_.val.resize(4, 0.0); // (M, sum m x1, sum m x2, sum m x3)

  // Per-rank bin buffers, shared by all partitions on the rank
  m_local_ = Kokkos::View<Real *>("m_local", nrbin_);
  m_enc_ = Kokkos::View<Real *>("m_enc", nrbin_ + 1);
  phi_rad_ = Kokkos::View<Real *>("phi_rad", nrbin_ + 1);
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

TaskID MultipoleSolver::AddPotentialTasks(TaskList &tl, TaskID dep, Mesh *pmesh,
                                          int partition, Real stage_time) {
  using TQ = parthenon::TaskQualifier;
  using reduce_t = AllReduce<std::vector<Real>>;
  auto &md_base = pmesh->mesh_data.GetOrAdd("base", partition);

  // Center of mass: each partition adds its moments, then one reduction over ranks
  // NOTE(AH): Since the mass moments are calculated via a diagnostic functions,
  // this involves more global reductions than necessary, making this potentially
  // rather expensive. However, I assume that if the center of mass moves significantly
  // one would use a Poisson based solver anyway in a production setup.
  auto center = dep;
  if (com_update_) {
    auto zero = tl.AddTask(TQ::once_per_region, dep, [this]() {
      std::fill(reduce_com_.val.begin(), reduce_com_.val.end(), 0.0);
      return TaskStatus::complete;
    });
    auto accum = tl.AddTask(TQ::local_sync, zero, &MultipoleSolver::AccumulateMassMoments,
                            this, md_base.get());
    auto start = tl.AddTask(TQ::once_per_region, accum, &reduce_t::StartReduce,
                            &reduce_com_, MPI_SUM);
    auto check = tl.AddTask(TQ::once_per_region | TQ::local_sync, start,
                            &reduce_t::CheckReduce, &reduce_com_);
    center = tl.AddTask(TQ::once_per_region | TQ::local_sync, check,
                        &MultipoleSolver::CalculateCenterOfMass, this);
  }

  auto zero_bins = tl.AddTask(TQ::once_per_region, center,
                              &MultipoleSolver::ZeroRadialBins, this, md_base.get());

  return tl.AddTask(center, ZeroPotential, md_base.get());
}

TaskStatus MultipoleSolver::ZeroRadialBins(MeshData<Real> *md) {
  Kokkos::deep_copy(m_local_, 0.0);
  Kokkos::deep_copy(m_enc_, 0.0);
  Kokkos::deep_copy(phi_rad_, 0.0);

  return TaskStatus::complete;
}

// Add this partition's mass and first moments, summed over the non-inert materials
TaskStatus MultipoleSolver::AccumulateMassMoments(MeshData<Real> *md) {
  const auto mass = masses::ReduceMassesLocal(md);
  const auto moments = masses::ReduceMassMomentsLocal(md);
  for (int m = 0; m < static_cast<int>(mass.size()); m++) {
    if (m == inert_matid_) continue;
    reduce_com_.val[0] += mass[m];
    for (int d = 0; d < 3; d++) {
      reduce_com_.val[1 + d] += moments[3 * m + d];
    }
  }
  return TaskStatus::complete;
}

// Center of mass from the reduced moments
TaskStatus MultipoleSolver::CalculateCenterOfMass() {
  const Real mtot = reduce_com_.val[0];
  if (mtot <= 0.0) return TaskStatus::complete;
  for (int d = 0; d < 3; d++) {
    center_[d] = reduce_com_.val[1 + d] / mtot;
  }
  return TaskStatus::complete;
}

TaskStatus MultipoleSolver::AccumulateEnclosedMass(MeshData<Real> *md) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  using parthenon::MakePackDescriptor;
  auto pm = md->GetParentPointer();
  auto &resolved_pkgs = pm->resolved_packages;

  static auto desc = MakePackDescriptor<ccmat::rho>(resolved_pkgs.get());
  auto v = desc.GetPack(md);
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  auto &materials = pm->packages.Get("materials");
  const auto &matids = materials->Param<std::vector<int>>("matids");
  int nummat = matids.size();

  Kokkos::View<Real *> m_local_dev("m_local_accum", nrbin_);
  Kokkos::deep_copy(m_local_dev, 0.0);

  for (int matid_target = 0; matid_target < nummat; ++matid_target) {
    if (matid_target == inert_matid_) continue;
    Real moment = 0;
    parthenon::par_for(
        parthenon::loop_pattern_mdrange_tag, "Accumulate enclosed mass", DevExecSpace(),
        0, v.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lm) {
          const int nmat_block = v.GetSize(b, ccmat::rho());
          auto &coords = v.GetCoordinates(b);
          const Real x[3] = {coords.Xc<X1DIR>(k, j, i), coords.Xc<X2DIR>(k, j, i),
                             coords.Xc<X3DIR>(k, j, i)};
          const Real r = std::sqrt(SQR(x[0] - center_[0]) + SQR(x[1] - center_[1]) +
                                   SQR(x[2] - center_[2]));
          if (r >= rmax_) return;
          for (int m = 0; m < nmat_block; ++m) {
            const int matid = v(b, ccmat::rho(m)).sparse_id;
            if (matid == matid_target) {
              const Real rho = v(b, ccmat::rho(m), k, j, i);
              const Real dV = coords.CellVolume(k, j, i);

              int bin = static_cast<int>(r / dr_);
              if (bin < 0) bin = 0;
              if (bin >= nrbin_) bin = nrbin_ - 1;
              const Real dm = rho * dV;
              Kokkos::atomic_add(&m_local_dev(bin), dm);
            }
          }
        });
  }
  Kokkos::deep_copy(m_local_, m_local_dev);

  return TaskStatus::complete;
}

} // namespace SelfGravity
