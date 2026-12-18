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
#include "utils/error_checking.hpp"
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
  PARTHENON_REQUIRE((nrbin_ > 0), "nrbin > 0 required for multipole gravity.");
  PARTHENON_REQUIRE(pin->GetInteger("parthenon/mesh", "nx2") > 1 &&
                        pin->GetInteger("parthenon/mesh", "nx3") > 1,
                    "Multipole gravity requires a 3D mesh");

  // Maximum binning radius (relative to center-of-mass)
  // Default: Distance to corner in all positive octant
  // NOTE(AH): This default choice assumes a square box centered around (0, 0, 0)
  // If needed, it might make sense to add a more dynamic calculation of the bins.
  Real x1max = pin->GetReal("parthenon/mesh", "x1max");
  Real x2max = pin->GetReal("parthenon/mesh", "x2max");
  Real x3max = pin->GetReal("parthenon/mesh", "x3max");
  const Real rmax_default = std::sqrt(x1max * x1max + x2max * x2max + x3max * x3max);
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
  m_local_ = parthenon::ParArray1D<Real>("m_local", nrbin_);
  m_enc_ = parthenon::ParArray1D<Real>("m_enc", nrbin_ + 1);
  phi_rad_ = parthenon::ParArray1D<Real>("phi_rad", nrbin_ + 1);
  reduce_mass_.val.resize(nrbin_, 0.0);
}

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
  auto accum = tl.AddTask(TQ::local_sync, zero_bins,
                          &MultipoleSolver::AccumulateEnclosedMass, this, md_base.get());
  // Shell masses of this rank to the host, then summed over ranks
  auto fill = tl.AddTask(TQ::once_per_region, accum, [this]() {
    auto m_local = m_local_.GetHostMirrorAndCopy();
    for (int i = 0; i < nrbin_; i++) {
      reduce_mass_.val[i] = m_local(i);
    }
    return TaskStatus::complete;
  });
  auto start_mass = tl.AddTask(TQ::once_per_region, fill, &reduce_t::StartReduce,
                               &reduce_mass_, MPI_SUM);
  auto check_mass = tl.AddTask(TQ::once_per_region | TQ::local_sync, start_mass,
                               &reduce_t::CheckReduce, &reduce_mass_);
  auto tables = tl.AddTask(TQ::once_per_region | TQ::local_sync, check_mass,
                           &MultipoleSolver::BuildRadialTables, this, md_base.get());

  // Every partition fills its own blocks once the tables are ready
  return tl.AddTask(tables, &MultipoleSolver::FillPotential, this, md_base.get());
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

// Bin this partition's mass (non-inert materials) by distance from center_ into the
// per-rank buffer m_local_, which ZeroRadialBins zeroes once per region
TaskStatus MultipoleSolver::AccumulateEnclosedMass(MeshData<Real> *md) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  using parthenon::MakePackDescriptor;
  auto pm = md->GetParentPointer();

  static auto desc = MakePackDescriptor<ccmat::rho>(pm->resolved_packages.get());
  auto v = desc.GetPack(md);
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  auto m_local = m_local_;
  const int nrbin = nrbin_;
  const int inert = inert_matid_;
  const Real dr = dr_;
  const Real x0 = center_[0], y0 = center_[1], z0 = center_[2];

  parthenon::par_for(
      parthenon::loop_pattern_mdrange_tag, "Accumulate enclosed mass", DevExecSpace(), 0,
      v.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        auto &coords = v.GetCoordinates(b);
        const Real dx = coords.Xc<X1DIR>(k, j, i) - x0;
        const Real dy = coords.Xc<X2DIR>(k, j, i) - y0;
        const Real dz = coords.Xc<X3DIR>(k, j, i) - z0;
        const Real r = std::sqrt(dx * dx + dy * dy + dz * dz);
        // Mass beyond rmax goes into the last bin, so the total mass is kept
        const int bin = std::min(static_cast<int>(r / dr), nrbin - 1);

        const Real dV = coords.CellVolume(k, j, i);
        Real dm = 0.0;
        const int nmat_block = v.GetSize(b, ccmat::rho());
        for (int m = 0; m < nmat_block; ++m) {
          if (v(b, ccmat::rho(m)).sparse_id == inert) continue;
          dm += std::max(v(b, ccmat::rho(m), k, j, i), 0.0) * dV;
        }
        Kokkos::atomic_add(&m_local(bin), dm);
      });

  return TaskStatus::complete;
}

// Enclosed mass and potential tables from the shell masses reduced over all ranks, built
// on the host once per rank. Each shell is taken as uniform, and phi is integrated inward
// from -G M / rmax at the outer edge
TaskStatus MultipoleSolver::BuildRadialTables(MeshData<Real> *md) {
  auto pm = md->GetParentPointer();
  const Real gravity_g =
      pm->packages.Get("self_gravity")->Param<Real>("four_pi_G") / (4.0 * M_PI);

  auto m_enc = m_enc_.GetHostMirror();
  auto phi_rad = phi_rad_.GetHostMirror();

  m_enc(0) = 0.0;
  for (int i = 0; i < nrbin_; i++) {
    m_enc(i + 1) = m_enc(i) + reduce_mass_.val[i];
  }

  const Real mtot = m_enc(nrbin_);
  phi_rad(nrbin_) = -gravity_g * mtot / rmax_;

  for (int i = nrbin_ - 1; i >= 0; i--) {
    const Real r_inner = i * dr_;
    const Real r_outer = (i + 1) * dr_;
    const Real m_inner = m_enc(i);
    const Real shell_mass = m_enc(i + 1) - m_inner;
    Real dphi = 0.0;
    if (i == 0) {
      dphi = -gravity_g * shell_mass / (2.0 * r_outer);
    } else {
      const Real denom = r_outer * r_outer * r_outer - r_inner * r_inner * r_inner;
      dphi = -gravity_g *
             (m_inner * (1.0 / r_inner - 1.0 / r_outer) +
              shell_mass / denom *
                  (0.5 * (r_outer * r_outer - r_inner * r_inner) +
                   r_inner * r_inner * r_inner * (1.0 / r_outer - 1.0 / r_inner)));
    }
    phi_rad(i) = phi_rad(i + 1) + dphi;
  }

  Kokkos::deep_copy(m_enc_, m_enc);
  Kokkos::deep_copy(phi_rad_, phi_rad);
  return TaskStatus::complete;
}

// phi in every cell, ghosts included, by linear interpolation in the radial table;
// beyond rmax the point-mass potential -G M / r
TaskStatus MultipoleSolver::FillPotential(MeshData<Real> *md) {
  auto vphi = riot::MakePack<phi>(md);
  if (vphi.GetNBlocks() == 0) return TaskStatus::complete;
  const auto ib = md->GetBoundsI(IndexDomain::entire);
  const auto jb = md->GetBoundsJ(IndexDomain::entire);
  const auto kb = md->GetBoundsK(IndexDomain::entire);

  auto phi_rad = phi_rad_;
  const int nrbin = nrbin_;
  const Real dr = dr_;
  const Real rmax = rmax_;
  const Real x0 = center_[0], y0 = center_[1], z0 = center_[2];

  parthenon::par_for(
      parthenon::loop_pattern_mdrange_tag, "Fill multipole potential", DevExecSpace(), 0,
      vphi.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        auto &coords = vphi.GetCoordinates(b);
        const Real dx = coords.Xc<X1DIR>(k, j, i) - x0;
        const Real dy = coords.Xc<X2DIR>(k, j, i) - y0;
        const Real dz = coords.Xc<X3DIR>(k, j, i) - z0;
        const Real r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r >= rmax) {
          // phi_rad(nrbin) = -G M / rmax
          vphi(b, phi(), k, j, i) = phi_rad(nrbin) * rmax / r;
        } else {
          // Table nodes sit on the bin edges r_s = s dr, s = 0..nrbin
          const Real s = r / dr;
          const int s0 = std::min(static_cast<int>(s), nrbin - 1);
          const Real w = s - s0;
          vphi(b, phi(), k, j, i) = (1.0 - w) * phi_rad(s0) + w * phi_rad(s0 + 1);
        }
      });
  return TaskStatus::complete;
}

} // namespace SelfGravity
