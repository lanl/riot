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

#include <memory>
#include <set>
#include <string>
#include <vector>

#include <kokkos_abstraction.hpp>
#include <pack/sparse_pack/sparse_pack.hpp>
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "ct.hpp"
#include "hydro.hpp"
#include "resistivity_equation.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Hydro {

namespace {
using CT::Dir;
using CT::EdgeTE;
using CT::FaceTE;
using CT::Measure;
using TE = parthenon::TopologicalElement;
namespace ffbulk = face_variables::face_averaged::bulk;
using rbfield = Resistivity::bfield;

template <typename F>
void DispatchNDIM(MeshData<Real> *md, const F &f) {
  switch (md->GetParentPointer()->ndim) {
  case 1:
    f(std::integral_constant<int, 1>());
    break;
  case 2:
    f(std::integral_constant<int, 2>());
    break;
  default:
    f(std::integral_constant<int, 3>());
  }
}

//! Set (or add, if add) eta J_n from the face field in_t to the E_n edge flux of out_t.
//! Every field touched is node layout, so this uses flat views over NN memory.
template <int n, int NDIM, bool add, typename in_t, typename out_t, typename PackIn_t,
          typename PackOut_t>
void SetResistiveEMFDir(MeshData<Real> *md, const PackIn_t &vin, const PackOut_t &vout,
                        const Real eta) {
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;
  constexpr int edge_dir = static_cast<int>(EdgeTE(n)) % 3 + 1;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md,
                                     EdgeTE(n), TE::NN);
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, vin);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout, edge_dir);
        RiotLoop::inner(idx_range, [&](const auto e) {
          const auto [k, j, i] = idx_range.GetKJI(e);
          const Real emf =
              eta * CT::EdgeCurrent<n, NDIM, in_t>(coords, k, j, i, pv, e, dp, dq);
          if constexpr (add) {
            fv(out_t(), e) += emf;
          } else {
            fv(out_t(), e) = emf;
          }
        });
      });
}

template <bool add, typename in_t, typename out_t>
void SetResistiveEMF(MeshData<Real> *md_in, MeshData<Real> *md_out, const Real eta) {
  using parthenon::PDOpt;
  auto vin = riot::MakePack<in_t>(md_in);
  auto vout = riot::MakePack<out_t>(md_out, std::vector<int>{},
                                    std::set<PDOpt>{PDOpt::WithFluxes});
  if (vin.GetNBlocks() == 0) return;
  DispatchNDIM(md_in, [&](auto ndim) {
    constexpr int NDIM = decltype(ndim)::value;
    SetResistiveEMFDir<0, NDIM, add, in_t, out_t>(md_in, vin, vout, eta);
    SetResistiveEMFDir<1, NDIM, add, in_t, out_t>(md_in, vin, vout, eta);
    SetResistiveEMFDir<2, NDIM, add, in_t, out_t>(md_in, vin, vout, eta);
  });
}

Real Eta(MeshData<Real> *md) {
  return md->GetMeshPointer()->packages.Get("hydro")->Param<Real>("resistivity");
}

//! grad(div rbfield) on the F_d face of cell (k, j, i), zero for an inactive d. The
//! branching lives here rather than in the kernel, since a device lambda cannot first
//! capture a variable inside a constexpr-if.
template <int d, int NDIM, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real GradDiv(const Coords_t &coords, const int k, const int j,
                                         const int i, const View_t &pv, const Idx_t f,
                                         const Off_t d1, const Off_t d2, const Off_t d3,
                                         const Off_t dd) {
  if constexpr (d < NDIM) {
    const Real div_hi = CT::Divergence<NDIM, rbfield>(coords, k, j, i, pv, f, d1, d2, d3);
    const Real div_lo = CT::Divergence<NDIM, rbfield>(
        coords, k - (d == 2), j - (d == 1), i - (d == 0), pv, f - dd, d1, d2, d3);
    return (div_hi - div_lo) / CT::FaceDualLength<d, NDIM>(coords, k, j, i);
  } else {
    return 0.0;
  }
}

//----------------------------------------------------------------------------------------
//! \brief out = in + dt [curl E - grad(eta div in)] on the F_d faces, where E is the
//!        edge flux of in. The grad-div term acts on the active directions only. Radial
//!        faces on the axis have zero area and are left unchanged.
template <int d, int NDIM, typename Pack_t>
void ApplyResistiveDir(MeshData<Real> *md, const Pack_t &vin, const Pack_t &vout,
                       const Real dt, const Real eta) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  constexpr TE te = FaceTE(d);
  constexpr int ep_dir = static_cast<int>(EdgeTE(p)) % 3 + 1;
  constexpr int eq_dir = static_cast<int>(EdgeTE(q)) % 3 + 1;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md, te, TE::NN);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  const auto dd = idx_space.GetDelta(Dir(d));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, vin);
        auto pout = RiotLoop::make_pack_view(idx_range, vout);
        auto fp = RiotLoop::make_flux_pack_view(idx_range, vin, ep_dir);
        auto fq = RiotLoop::make_flux_pack_view(idx_range, vin, eq_dir);
        RiotLoop::inner(idx_range, [&](const auto f) {
          const auto [k, j, i] = idx_range.GetKJI(f);
          Real val = pv(te, rbfield(), f);
          const Real area = Measure<te>(coords, k, j, i);
          if (area > 0.0) {
            Real rate = CT::FaceCirculation<d, NDIM, rbfield>(coords, k, j, i, fp, fq, f,
                                                              dp, dq) /
                        area;
            rate -= eta * GradDiv<d, NDIM>(coords, k, j, i, pv, f, d1, d2, d3, dd);
            val += dt * rate;
          }
          pout(te, rbfield(), f) = val;
        });
      });
}

TaskStatus SetResistiveOperatorEMF(std::shared_ptr<MeshData<Real>> &md) {
  SetResistiveEMF<false, rbfield, rbfield>(md.get(), md.get(), Eta(md.get()));
  return TaskStatus::complete;
}

TaskStatus ApplyResistive(std::shared_ptr<MeshData<Real>> &md_in,
                          std::shared_ptr<MeshData<Real>> &md_out) {
  using parthenon::PDOpt;
  auto *md = md_in.get();
  auto vin =
      riot::MakePack<rbfield>(md, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  auto vout = riot::MakePack<rbfield>(md_out.get(), std::vector<int>{},
                                      std::set<PDOpt>{PDOpt::WithFluxes});
  if (vin.GetNBlocks() == 0) return TaskStatus::complete;
  const Real dt =
      md->GetMeshPointer()->packages.Get("hydro")->Param<Real>("resistivity_dt");
  const Real eta = Eta(md);
  DispatchNDIM(md, [&](auto ndim) {
    constexpr int NDIM = decltype(ndim)::value;
    ApplyResistiveDir<0, NDIM>(md, vin, vout, dt, eta);
    ApplyResistiveDir<1, NDIM>(md, vin, vout, dt, eta);
    ApplyResistiveDir<2, NDIM>(md, vin, vout, dt, eta);
  });
  return TaskStatus::complete;
}

//! L_n^2 / V_e of the E_n edge of cell (k, j, i), shifted by one cell along s
template <int n, int NDIM, int s, typename Coords_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeStiffness(const Coords_t &coords, const int k,
                                               const int j, const int i) {
  const int kk = k + (s == 2);
  const int jj = j + (s == 1);
  const int ii = i + (s == 0);
  const Real len = Measure<EdgeTE(n)>(coords, kk, jj, ii);
  const Real vol = CT::EdgeDualVolume<n, NDIM>(coords, kk, jj, ii);
  return (vol > 0.0) ? len * len / vol : 0.0;
}

//! Sum of L^2 / V_e over the four edges bounding the F_d face of cell (k, j, i). A
//! separate function, since a device lambda cannot first capture p and q inside a
//! constexpr-if.
template <int d, int NDIM, typename Coords_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceEdgeStiffness(const Coords_t &coords, const int k,
                                                   const int j, const int i) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  Real curl = 0.0;
  if constexpr (p < NDIM) {
    curl += EdgeStiffness<q, NDIM, -1>(coords, k, j, i) +
            EdgeStiffness<q, NDIM, p>(coords, k, j, i);
  }
  if constexpr (q < NDIM) {
    curl += EdgeStiffness<p, NDIM, -1>(coords, k, j, i) +
            EdgeStiffness<p, NDIM, q>(coords, k, j, i);
  }
  return curl;
}

//----------------------------------------------------------------------------------------
//! \brief Diagonal of A on the F_d faces. The curl curl part couples the face to the two
//!        E_q edges offset along p and the two E_p edges offset along q, each with weight
//!        h_d L^2 / (A_d V_e). The grad-div part has weight A_d / h_d (1 / V_lo + 1 /
//!        V_hi). Both reduce to 2 / dx^2 per active direction on a uniform grid.
template <int d, int NDIM, typename Pack_t>
void SetResistiveDiagonalDir(MeshData<Real> *md, const Pack_t &v, const Real dt,
                             const Real eta) {
  constexpr TE te = FaceTE(d);

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, te, TE::NN);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto f) {
          const auto [k, j, i] = idx_range.GetKJI(f);
          Real diag = 1.0;
          const Real area = Measure<te>(coords, k, j, i);
          if (area > 0.0) {
            const Real h = CT::FaceDualLength<d, NDIM>(coords, k, j, i);
            Real stiffness = h / area * FaceEdgeStiffness<d, NDIM>(coords, k, j, i);
            if constexpr (d < NDIM) {
              stiffness += area / h *
                           (1.0 / Measure<TE::CC>(coords, k, j, i) +
                            1.0 / Measure<TE::CC, d, -1>(coords, k, j, i));
            }
            diag += dt * eta * stiffness;
          }
          pv(te, rbfield(), f) = diag;
        });
      });
}

//! Copy the face field from_t on md_from to to_t on md_to, on the interior faces
template <int d, typename from_t, typename to_t, typename PackFrom_t, typename PackTo_t>
void CopyFaceFieldDir(MeshData<Real> *md, const PackFrom_t &vfrom, const PackTo_t &vto) {
  constexpr TE te = FaceTE(d);
  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vfrom.GetNBlocks(), md, te, TE::NN);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pfrom = RiotLoop::make_pack_view(idx_range, vfrom);
        auto pto = RiotLoop::make_pack_view(idx_range, vto);
        RiotLoop::inner(idx_range, [&](const auto f) {
          pto(te, to_t(), f) = pfrom(te, from_t(), f);
        });
      });
}

//! Set the initial guess and right hand side of the resistive solve to B^n
TaskStatus CopyBToResistiveSolve(MeshData<Real> *md_base, MeshData<Real> *md_u,
                                 MeshData<Real> *md_rhs) {
  auto vb = riot::MakePack<ffbulk::bfield>(md_base);
  if (vb.GetNBlocks() == 0) return TaskStatus::complete;
  for (auto *md : {md_u, md_rhs}) {
    auto v = riot::MakePack<rbfield>(md);
    CopyFaceFieldDir<0, ffbulk::bfield, rbfield>(md_base, vb, v);
    CopyFaceFieldDir<1, ffbulk::bfield, rbfield>(md_base, vb, v);
    CopyFaceFieldDir<2, ffbulk::bfield, rbfield>(md_base, vb, v);
  }
  return TaskStatus::complete;
}

//! Set the bfield edge fluxes to the resistive EMF of the solution of the implicit solve
TaskStatus SetImplicitResistiveEMF(MeshData<Real> *md_u, MeshData<Real> *md_base) {
  SetResistiveEMF<false, rbfield, ffbulk::bfield>(md_u, md_base, Eta(md_base));
  return TaskStatus::complete;
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Hydro::AddResistiveEMF
//! \brief Add the explicit resistive EMF eta J to the edge fluxes of bfield, after
//!        CalculateCornerEMF has filled them with the ideal EMF.
TaskStatus AddResistiveEMF(MeshData<Real> *md) {
  if (md->NumBlocks() == 0) return TaskStatus::complete;
  SetResistiveEMF<true, ffbulk::bfield, ffbulk::bfield>(md, md, Eta(md));
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Hydro::resistivity_iterations
//! \brief Iterations of the most recent implicit resistive solve (history output)
Real resistivity_iterations(MeshData<Real> *md) {
  return md->GetMeshPointer()->packages.Get("hydro")->Param<int>(
      "resistivity_iterations");
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Hydro::ResistiveEquation::Ax
//! \brief The edge EMF eta curl md_in, corrected at fine-coarse boundaries on the leaf
//!        grid, then the face update. Multigrid levels skip the flux correction, as in
//!        Ionization::AddFluxContribution.
parthenon::TaskID ResistiveEquation::Ax(parthenon::TaskList &tl,
                                        parthenon::TaskID depends_on,
                                        std::shared_ptr<MeshData<Real>> &md_mat,
                                        std::shared_ptr<MeshData<Real>> &md_in,
                                        std::shared_ptr<MeshData<Real>> &md_out) {
  auto emf = tl.AddTask(depends_on, SetResistiveOperatorEMF, md_in);
  if (md_in->grid.type() != parthenon::GridType::two_level_composite) {
    auto start = tl.AddTask(depends_on, parthenon::StartReceiveFluxCorrections, md_in);
    auto send = tl.AddTask(emf, parthenon::LoadAndSendFluxCorrections, md_in);
    auto recv = tl.AddTask(start, parthenon::ReceiveFluxCorrections, md_in);
    emf = tl.AddTask(send | recv, parthenon::SetFluxCorrections, md_in);
  }
  return tl.AddTask(emf, ApplyResistive, md_in, md_out);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Hydro::ResistiveEquation::SetDiagonal
TaskStatus ResistiveEquation::SetDiagonal(std::shared_ptr<MeshData<Real>> &md_mat,
                                          std::shared_ptr<MeshData<Real>> &md_diag) {
  auto *md = md_diag.get();
  auto v = riot::MakePack<rbfield>(md);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  const Real dt =
      md->GetMeshPointer()->packages.Get("hydro")->Param<Real>("resistivity_dt");
  const Real eta = Eta(md);
  DispatchNDIM(md, [&](auto ndim) {
    constexpr int NDIM = decltype(ndim)::value;
    SetResistiveDiagonalDir<0, NDIM>(md, v, dt, eta);
    SetResistiveDiagonalDir<1, NDIM>(md, v, dt, eta);
    SetResistiveDiagonalDir<2, NDIM>(md, v, dt, eta);
  });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskCollection Hydro::ResistiveStep
//! \brief Operator split backward Euler step of Ohmic resistivity. Solve A B* = B^n (see
//!        resistivity_equation.hpp), then set the edge EMF to eta curl B* and update B^n
//!        with constrained transport, B^{n+1} = B^n - dt curl E.
parthenon::TaskCollection ResistiveStep(Mesh *pmesh, parthenon::SimTime &tm,
                                        const Real dt) {
  using parthenon::TaskID;
  parthenon::TaskCollection tc;
  TaskID none(0);

  auto &pkg = pmesh->packages.Get("hydro");
  pkg->UpdateParam("resistivity_dt", dt);
  auto solver = pkg->Param<std::shared_ptr<ResistiveSolver>>("resistivity_solver");
  const bool multilevel = pmesh->multilevel;

  const int num_partitions = pmesh->DefaultNumPartitions();
  parthenon::TaskRegion &tr = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &tl = tr[i];
    auto &md_base = pmesh->mesh_data.GetOrAdd("base", i);
    auto &md = pmesh->mesh_data.Add("resistivity_base", md_base, {rbfield::name()});
    auto &md_u = pmesh->mesh_data.Add("resistivity_u", md, {rbfield::name()});
    auto &md_rhs = pmesh->mesh_data.Add("resistivity_rhs", md, {rbfield::name()});
    auto &md_b = pmesh->mesh_data.AddShallow("resistivity_bfield", md_base,
                                             {ffbulk::bfield::name()});

    auto copy =
        tl.AddTask(none, CopyBToResistiveSolve, md_base.get(), md_u.get(), md_rhs.get());
    auto setup = solver->AddSetupTasks(tl, copy, i, pmesh);
    auto solve = solver->AddTasks(tl, setup, i, pmesh);
    if (i == 0) {
      tl.AddTask(solve, [pkg, solver]() {
        pkg->UpdateParam("resistivity_iterations", solver->GetFinalIterations());
        return TaskStatus::complete;
      });
    }

    // CT update of B^n with E = eta curl B*
    auto comm = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
        solve, tl, md_u, multilevel);
    auto emf = tl.AddTask(comm, SetImplicitResistiveEMF, md_u.get(), md_base.get());
    auto start = tl.AddTask(none, parthenon::StartReceiveFluxCorrections, md_b);
    auto send = tl.AddTask(emf, parthenon::LoadAndSendFluxCorrections, md_b);
    auto recv = tl.AddTask(start, parthenon::ReceiveFluxCorrections, md_b);
    auto set = tl.AddTask(send | recv, parthenon::SetFluxCorrections, md_b);
    auto update =
        tl.AddTask(set, UpdateFaceFields, md_base.get(), md_base.get(), 1.0, 0.0, dt);

    auto int_derived = tl.AddTask(
        update, parthenon::Update::PreCommFillDerived<MeshData<Real>>, md_base.get());
    namespace mdname = riot::container_names;
    auto &mu0 = pmesh->mesh_data.AddShallow(
        mdname::u0, md_base, pmesh->mesh_data.GetCreationFields(mdname::u0));
    auto set_bc = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
        int_derived, tl, mu0, multilevel);
    tl.AddTask(set_bc, parthenon::Update::FillDerived<MeshData<Real>>, md_base.get());
  }
  return tc;
}

} // namespace Hydro
