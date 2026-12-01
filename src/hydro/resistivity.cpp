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
//
// eta is set in the cells from the state, then averaged to the edges with the
// control-volume-weighted harmonic mean of the cells sharing the edge. The current along
// an edge flows through these cells side by side, so their conductances 1 / eta add, and
// a resistive cell next to a conductor does not insulate the edge between them. The
// grad div term of the implicit step takes the mean of the two cells on each face.

#include <array>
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
#include "microphysics/eos_riot.hpp"
#include "resistivity_equation.hpp"
#include "resistivity_model.hpp"
#include "riot_limits.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Hydro {

namespace {
using CT::Dir;
using CT::EdgeTE;
using CT::FaceTE;
using CT::Index3;
using CT::KJI;
using CT::Measure;
using TE = parthenon::TopologicalElement;
namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace ffbulk = face_variables::face_averaged::bulk;
using rbfield = Resistivity::bfield;
using Resistivity::eta_edge;
using Resistivity::eta_face;

//! Harmonic mean of the cell eta over the four cells sharing the E_n edge of cell c,
//! weighted by their volumes
template <int n, typename Pack_t>
void FillEdgeEtaDir(MeshData<Real> *md, const Pack_t &v) {
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, EdgeTE(n), TE::CC);
  const auto dp = idx_space.GetDelta(Dir((n + 1) % 3));
  const auto dq = idx_space.GetDelta(Dir((n + 2) % 3));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto e) {
          const Index3 c(idx_range.GetKJI(e));
          const Index3 op = KJI(dp);
          const Index3 oq = KJI(dq);
          const Real v0 = Measure<TE::CC>(coords, c);
          const Real vp = Measure<TE::CC>(coords, c - op);
          const Real vq = Measure<TE::CC>(coords, c - oq);
          const Real vpq = Measure<TE::CC>(coords, c - op - oq);
          const Real eta0 = pv(Resistivity::eta(), e);
          const Real etap = pv(Resistivity::eta(), e - dp);
          const Real etaq = pv(Resistivity::eta(), e - dq);
          const Real etapq = pv(Resistivity::eta(), e - dp - dq);
          // Scaled by the largest eta so that v / eta cannot underflow at eta_max
          const Real eta_ref = std::max(std::max(eta0, etap), std::max(etaq, etapq));
          const Real resistance = v0 * (eta_ref / eta0) + vp * (eta_ref / etap) +
                                  vq * (eta_ref / etaq) + vpq * (eta_ref / etapq);
          pv(EdgeTE(n), eta_edge(), e) = eta_ref * (v0 + vp + vq + vpq) / resistance;
        });
      });
}

//! Mean of the cell eta on either side of the F_d faces
template <int d, typename Pack_t>
void FillFaceEtaDir(MeshData<Real> *md, const Pack_t &v) {
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, FaceTE(d), TE::CC);
  const auto dd = idx_space.GetDelta(Dir(d));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto f) {
          pv(FaceTE(d), eta_face(), f) =
              0.5 * (pv(Resistivity::eta(), f) + pv(Resistivity::eta(), f - dd));
        });
      });
}

//! Set (or add, if add) eta J_n from the face field in_t to the E_n edge flux of out_t.
//! Every field touched is node layout, so this uses flat views over NN memory.
template <int n, bool add, typename in_t, typename out_t, typename PackIn_t,
          typename PackOut_t, typename PackEta_t>
void SetResistiveEMFDir(MeshData<Real> *md, const PackIn_t &vin, const PackOut_t &vout,
                        const PackEta_t &veta) {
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
        auto pe = RiotLoop::make_pack_view(idx_range, veta);
        RiotLoop::inner(idx_range, [&](const auto e) {
          const Real emf =
              pe(EdgeTE(n), eta_edge(), e) *
              CT::DualCurl<n, in_t>(coords, Index3(idx_range.GetKJI(e)), pv, e, dp, dq);
          if constexpr (add) {
            fv(out_t(), e) += emf;
          } else {
            fv(out_t(), e) = emf;
          }
        });
      });
}

//! Set (or add) the EMF eta_edge curl in_t of md_in to the edge fluxes of out_t of
//! md_out, with eta_edge from md_eta
template <bool add, typename in_t, typename out_t>
void SetResistiveEMF(MeshData<Real> *md_in, MeshData<Real> *md_out,
                     MeshData<Real> *md_eta) {
  using parthenon::PDOpt;
  auto vin = riot::MakePack<in_t>(md_in);
  auto vout = riot::MakePack<out_t>(md_out, std::vector<int>{},
                                    std::set<PDOpt>{PDOpt::WithFluxes});
  auto veta = riot::MakePack<eta_edge>(md_eta);
  if (vin.GetNBlocks() == 0) return;
  SetResistiveEMFDir<0, add, in_t, out_t>(md_in, vin, vout, veta);
  SetResistiveEMFDir<1, add, in_t, out_t>(md_in, vin, vout, veta);
  SetResistiveEMFDir<2, add, in_t, out_t>(md_in, vin, vout, veta);
}

//----------------------------------------------------------------------------------------
//! \brief out = in + dt [curl E - eta_face grad div in] on the F_d faces, where E is
//!        the edge flux of in. Radial faces on the axis have zero area and are left
//!        unchanged.
template <int d, typename Pack_t, typename PackEta_t>
void ApplyResistiveDir(MeshData<Real> *md, const Pack_t &vin, const Pack_t &vout,
                       const PackEta_t &veta, const Real dt) {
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
        auto pe = RiotLoop::make_pack_view(idx_range, veta);
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          const Real rate = CT::Curl<d, rbfield>(coords, c, fp, fq, f, dp, dq) -
                            pe(te, eta_face(), f) *
                                CT::GradDiv<d, rbfield>(coords, c, pv, f, d1, d2, d3, dd);
          pout(te, rbfield(), f) = pv(te, rbfield(), f) + dt * rate;
        });
      });
}

TaskStatus SetResistiveOperatorEMF(std::shared_ptr<MeshData<Real>> &md_mat,
                                   std::shared_ptr<MeshData<Real>> &md) {
  SetResistiveEMF<false, rbfield, rbfield>(md.get(), md.get(), md_mat.get());
  return TaskStatus::complete;
}

TaskStatus ApplyResistive(std::shared_ptr<MeshData<Real>> &md_mat,
                          std::shared_ptr<MeshData<Real>> &md_in,
                          std::shared_ptr<MeshData<Real>> &md_out) {
  using parthenon::PDOpt;
  auto *md = md_in.get();
  auto vin =
      riot::MakePack<rbfield>(md, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  auto vout = riot::MakePack<rbfield>(md_out.get(), std::vector<int>{},
                                      std::set<PDOpt>{PDOpt::WithFluxes});
  auto veta = riot::MakePack<eta_face>(md_mat.get());
  if (vin.GetNBlocks() == 0) return TaskStatus::complete;
  const Real dt =
      md->GetMeshPointer()->packages.Get("hydro")->Param<Real>("resistivity_dt");
  ApplyResistiveDir<0>(md, vin, vout, veta, dt);
  ApplyResistiveDir<1>(md, vin, vout, veta, dt);
  ApplyResistiveDir<2>(md, vin, vout, veta, dt);
  return TaskStatus::complete;
}

//! eta_e L_n^2 / V_e of the E_n edge of cell c, with e its index into pe and dp and dq
//! its transverse unit offsets
template <int n, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeStiffness(const Coords_t &coords, const Index3 &c,
                                               const View_t &pe, const Idx_t e,
                                               const Off_t dp, const Off_t dq) {
  const Real len = Measure<EdgeTE(n)>(coords, c);
  const Real vol = CT::EdgeControlVolume(coords, c, dp, dq);
  return (vol > 0.0) ? pe(EdgeTE(n), eta_edge(), e) * len * len / vol : 0.0;
}

//! Sum of eta_e L^2 / V_e over the four edges bounding the F_d face f of cell c, the two
//! E_q edges offset along p and the two E_p edges offset along q. An edge pair along a
//! collapsed direction is a single edge, whose two terms in the curl cancel.
template <int d, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceEdgeStiffness(const Coords_t &coords,
                                                   const Index3 &c, const View_t &pe,
                                                   const Idx_t f, const Off_t dd,
                                                   const Off_t dp, const Off_t dq) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  Real curl = 0.0;
  if (!RiotUtils::IsZeroOffset(dp)) {
    curl += EdgeStiffness<q>(coords, c, pe, f, dd, dp) +
            EdgeStiffness<q>(coords, c + KJI(dp), pe, f + dp, dd, dp);
  }
  if (!RiotUtils::IsZeroOffset(dq)) {
    curl += EdgeStiffness<p>(coords, c, pe, f, dq, dd) +
            EdgeStiffness<p>(coords, c + KJI(dq), pe, f + dq, dq, dd);
  }
  return curl;
}

//----------------------------------------------------------------------------------------
//! \brief Diagonal of A on the F_d faces. The curl curl part couples the face to the two
//!        E_q edges offset along p and the two E_p edges offset along q, each with weight
//!        h_d eta_e L^2 / (A_d V_e). The grad-div part has weight eta_f A_d / h_d (1 /
//!        V_lo + 1 / V_hi) if d is active. Both reduce to 2 eta / dx^2 per active
//!        direction on a uniform grid with constant eta.
template <int d, typename Pack_t, typename PackEta_t>
void SetResistiveDiagonalDir(MeshData<Real> *md, const Pack_t &v, const PackEta_t &veta,
                             const Real dt) {
  constexpr TE te = FaceTE(d);

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, te, TE::NN);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir((d + 1) % 3));
  const auto dq = idx_space.GetDelta(Dir((d + 2) % 3));
  const bool d_active = !RiotUtils::IsZeroOffset(dd);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto pe = RiotLoop::make_pack_view(idx_range, veta);
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          Real diag = 1.0;
          const Real area = Measure<te>(coords, c);
          if (area > 0.0) {
            const Real h = CT::FaceDualLength<d>(coords, c, dd);
            Real stiffness =
                h / area * FaceEdgeStiffness<d>(coords, c, pe, f, dd, dp, dq);
            if (d_active) {
              stiffness += pe(te, eta_face(), f) * area / h *
                           (1.0 / Measure<TE::CC>(coords, c) +
                            1.0 / Measure<TE::CC>(coords, c - KJI(dd)));
            }
            diag += dt * stiffness;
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
  SetResistiveEMF<false, rbfield, ffbulk::bfield>(md_u, md_base, md_base);
  return TaskStatus::complete;
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  void Hydro::FillCellResistivity
//! \brief Set eta in the cells of domain from the state
void FillCellResistivity(MeshData<Real> *md, const IndexDomain domain) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  auto pm = md->GetMeshPointer();
  auto &hydro = pm->packages.Get("hydro");
  using lt = RiotUtils::LoopType<>;

  if (hydro->Param<std::string>("resistivity_model") != "spitzer") {
    auto v = riot::MakePack<ccbulk::rho, Resistivity::eta>(md);
    if (v.GetNBlocks() == 0) return;
    const auto model = hydro->Param<Resistivity::PowerLaw>("resistivity_power_law");
    auto idx_space = lt::GetIndexSpace(domain, 0, v.GetNBlocks(), md, TE::CC);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto pv = RiotLoop::make_pack_view(idx_range, v);
          RiotLoop::inner(idx_range, [&](const auto c) {
            pv(Resistivity::eta(), c) = model(pv(ccbulk::rho(), c));
          });
        });
    return;
  }

  // Spitzer: sum the volume fraction weighted conductivities of the materials (in
  // parallel, so a conducting material shorts out the cell), with the Coulomb logarithm
  // and floors of the ionization package
  auto v =
      riot::MakePack<ccmat::rho, cm::rho, ccmat::volume_fraction, cm::ionization_zbar,
                     ccbulk::electron_temperature, ccbulk::temperature, Resistivity::eta>(
          md);
  if (v.GetNBlocks() == 0) return;
  const auto model = hydro->Param<Resistivity::Spitzer>("resistivity_spitzer");
  auto &ionization = pm->packages.Get("ionization");
  const auto log_kind = Ionization::ParseCoulombLogarithmKind(
      ionization->Param<std::string>("coulomb_logarithm"));
  const Real zbar_floor = ionization->Param<Real>("zbar_floor");
  const Real ni_floor = ionization->Param<Real>("ion_number_density_floor");
  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto idx_space = lt::GetIndexSpace(domain, 0, v.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, RiotLimits::MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
        auto sigma = RiotLoop::make_var_view(idx_range, v, Resistivity::eta());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        for (int m = 0; m < nmat; ++m) {
          auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          auto zbarm = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          const Real mi = Ionization::CouplingModelConstants::amu *
                          ion_eos(eos_map[m]).MeanAtomicMass();
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real ni = std::max(rhom(kji) / mi, ni_floor);
            const Real zbar = std::max(zbarm(kji), zbar_floor);
            const Real clog = Ionization::EvaluateCoulombLogarithm(
                tele(kji), tion(kji), zbar * ni, ni, mi, zbar, log_kind);
            const Real sigma_m =
                fvm(kji) * Resistivity::SpitzerConductivity(tele(kji), zbar, clog);
            sigma(kji) = (m == 0) ? sigma_m : sigma(kji) + sigma_m;
          });
          idx_range.TeamBarrier();
        }
        RiotLoop::inner(idx_range,
                        [&](const auto kji) { sigma(kji) = model(sigma(kji)); });
      });
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Hydro::FillResistivity
//! \brief Set eta in the cells from the state (ghosts included), then on the interior
//!        edges and faces
TaskStatus FillResistivity(MeshData<Real> *md) {
  auto v = riot::MakePack<Resistivity::eta, eta_edge, eta_face>(md);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  FillCellResistivity(md, IndexDomain::entire);
  FillEdgeEtaDir<0>(md, v);
  FillEdgeEtaDir<1>(md, v);
  FillEdgeEtaDir<2>(md, v);
  FillFaceEtaDir<0>(md, v);
  FillFaceEtaDir<1>(md, v);
  FillFaceEtaDir<2>(md, v);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Hydro::AddResistiveEMF
//! \brief Add the explicit resistive EMF eta J to the edge fluxes of bfield, after
//!        CalculateCornerEMF has filled them with the ideal EMF.
TaskStatus AddResistiveEMF(MeshData<Real> *md) {
  if (md->NumBlocks() == 0) return TaskStatus::complete;
  FillResistivity(md);
  SetResistiveEMF<true, ffbulk::bfield, ffbulk::bfield>(md, md, md);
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
  auto emf = tl.AddTask(depends_on, SetResistiveOperatorEMF, md_mat, md_in);
  if (md_in->grid.type() != parthenon::GridType::two_level_composite) {
    auto start = tl.AddTask(depends_on, parthenon::StartReceiveFluxCorrections, md_in);
    auto send = tl.AddTask(emf, parthenon::LoadAndSendFluxCorrections, md_in);
    auto recv = tl.AddTask(start, parthenon::ReceiveFluxCorrections, md_in);
    emf = tl.AddTask(send | recv, parthenon::SetFluxCorrections, md_in);
  }
  return tl.AddTask(emf, ApplyResistive, md_mat, md_in, md_out);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Hydro::ResistiveEquation::SetDiagonal
TaskStatus ResistiveEquation::SetDiagonal(std::shared_ptr<MeshData<Real>> &md_mat,
                                          std::shared_ptr<MeshData<Real>> &md_diag) {
  auto *md = md_diag.get();
  auto v = riot::MakePack<rbfield>(md);
  auto veta = riot::MakePack<eta_edge, eta_face>(md_mat.get());
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  const Real dt =
      md->GetMeshPointer()->packages.Get("hydro")->Param<Real>("resistivity_dt");
  SetResistiveDiagonalDir<0>(md, v, veta, dt);
  SetResistiveDiagonalDir<1>(md, v, veta, dt);
  SetResistiveDiagonalDir<2>(md, v, veta, dt);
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
    const std::vector<std::string> base_fields{rbfield::name(), eta_edge::name(),
                                               eta_face::name()};
    auto &md = pmesh->mesh_data.Add("resistivity_base", md_base, base_fields);
    auto &md_u = pmesh->mesh_data.Add("resistivity_u", md, {rbfield::name()});
    auto &md_rhs = pmesh->mesh_data.Add("resistivity_rhs", md, {rbfield::name()});
    auto &md_b = pmesh->mesh_data.AddShallow("resistivity_bfield", md_base,
                                             {ffbulk::bfield::name()});
    // The solver base container on the multigrid levels, which setup fills with the
    // restricted eta
    for (int level = pmesh->GetGMGMinLevel(); level <= pmesh->GetGMGMaxLevel(); ++level) {
      auto partitions = pmesh->GetMultigridBlockPartitions(level);
      if (i >= partitions.size()) continue;
      auto &md_base_mg = pmesh->mesh_data.Add("base", partitions[i]);
      pmesh->mesh_data.Add("resistivity_base", md_base_mg, base_fields);
    }

    auto fill = tl.AddTask(none, FillResistivity, md_base.get());
    auto copy =
        tl.AddTask(fill, CopyBToResistiveSolve, md_base.get(), md_u.get(), md_rhs.get());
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
