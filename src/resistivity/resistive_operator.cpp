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
// The resistive EMF eta curl B on the edges (explicit EMF and the CT finish of the
// implicit step), the resistive Poynting flux eta J x B on the faces, and the operator A
// of the implicit step (resistivity_equation.hpp): its action, built from that EMF, and
// its diagonal.

#include <memory>
#include <set>
#include <vector>

#include <kokkos_abstraction.hpp>
#include <pack/sparse_pack/sparse_pack.hpp>
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "resistivity.hpp"
#include "resistivity_equation.hpp"
#include "riot_utils/discrete_operators.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

namespace Resistivity {

namespace {
namespace DiscreteOperators = RiotUtils::DiscreteOperators;
using DiscreteOperators::Dir;
using DiscreteOperators::EdgeTE;
using DiscreteOperators::FaceTE;
using DiscreteOperators::Index3;
using DiscreteOperators::KJI;
using DiscreteOperators::Measure;
using TE = parthenon::TopologicalElement;
namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace eebulk = edge_variables::edge_averaged::bulk;
namespace ffbulk = face_variables::face_averaged::bulk;
using rbfield = ffbulk::resistive_bfield;

//----------------------------------------------------------------------------------------
// Resistive EMF

//! Set (or add, if add) eta J_n from the face field in_t to the E_n edge flux of out_t.
//! Every field touched is node layout, so this uses flat views over NN memory.
template <int n, bool add, typename in_t, typename out_t, typename PackIn_t,
          typename PackOut_t, typename PackEta_t>
void SetResistiveEMFDir(MeshData<Real> *md, const PackIn_t &vin, const PackOut_t &vout,
                        const PackEta_t &veta) {
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md,
                                     EdgeTE(n), TE::NN);
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, vin);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        auto eta_e = RiotLoop::make_var_view(idx_range, veta, EdgeTE(n), eebulk::Deta());
        RiotLoop::inner(idx_range, [&](const auto e) {
          const Real emf =
              eta_e(e) * DiscreteOperators::DualCurl<n, in_t>(
                             coords, Index3(idx_range.GetKJI(e)), pv, e, dp, dq);
          if constexpr (add) {
            fv(EdgeTE(n), out_t(), e) += emf;
          } else {
            fv(EdgeTE(n), out_t(), e) = emf;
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
  auto veta = riot::MakePack<eebulk::Deta>(md_eta);
  if (vin.GetNBlocks() == 0) return;
  SetResistiveEMFDir<0, add, in_t, out_t>(md_in, vin, vout, veta);
  SetResistiveEMFDir<1, add, in_t, out_t>(md_in, vin, vout, veta);
  SetResistiveEMFDir<2, add, in_t, out_t>(md_in, vin, vout, veta);
}

//----------------------------------------------------------------------------------------
// Resistive Poynting flux

//! Component d of the face field var_t at the centroid of cell c, with ci its index and
//! dd the unit offset along d, interpolated linearly from the two F_d faces
template <int d, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real CellComponent(const Coords_t &coords, const Index3 &c,
                                               const View_t &pv, const Idx_t ci,
                                               const Off_t dd) {
  constexpr auto dir = Dir(d);
  const int n = (d == 0) ? c.i : ((d == 1) ? c.j : c.k);
  const Real xlo = coords.template Xf<dir>(n);
  const Real xhi = coords.template Xf<dir>(n + 1);
  const Real xc = coords.template Xc<dir>(n);
  return ((xhi - xc) * pv(FaceTE(d), var_t(), ci) +
          (xc - xlo) * pv(FaceTE(d), var_t(), ci + dd)) /
         (xhi - xlo);
}

//! Set (or add, if add) the Poynting flux (eta J x B)_d = E_p B_q - E_q B_p, E = eta J,
//! of the face field in_t to the F_d energy fluxes of md_out. E_p and E_q are the means
//! of the two edges of each kind bounding the face, and B_p and B_q the means of the
//! cell-centred field on either side, as in Athena++.
template <int d, bool add, typename in_t, typename PackIn_t, typename PackOut_t,
          typename PackEta_t>
void SetPoyntingFluxDir(MeshData<Real> *md, const PackIn_t &vin, const PackOut_t &vout,
                        const PackEta_t &veta) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  constexpr TE te = FaceTE(d);

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md, te, TE::NN);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, vin);
        auto eta_p = RiotLoop::make_var_view(idx_range, veta, EdgeTE(p), eebulk::Deta());
        auto eta_q = RiotLoop::make_var_view(idx_range, veta, EdgeTE(q), eebulk::Deta());
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          const Index3 cm = c - KJI(dd);
          const Real e_p =
              0.5 *
              (eta_p(f) * DiscreteOperators::DualCurl<p, in_t>(coords, c, pv, f, dq, dd) +
               eta_p(f + dq) * DiscreteOperators::DualCurl<p, in_t>(coords, c + KJI(dq),
                                                                    pv, f + dq, dq, dd));
          const Real e_q =
              0.5 *
              (eta_q(f) * DiscreteOperators::DualCurl<q, in_t>(coords, c, pv, f, dd, dp) +
               eta_q(f + dp) * DiscreteOperators::DualCurl<q, in_t>(coords, c + KJI(dp),
                                                                    pv, f + dp, dd, dp));
          const Real b_p = 0.5 * (CellComponent<p, in_t>(coords, c, pv, f, dp) +
                                  CellComponent<p, in_t>(coords, cm, pv, f - dd, dp));
          const Real b_q = 0.5 * (CellComponent<q, in_t>(coords, c, pv, f, dq) +
                                  CellComponent<q, in_t>(coords, cm, pv, f - dd, dq));
          Real &flux =
              vout.flux(b, Dir(d), ccbulk::total_material_energy(), c.k, c.j, c.i);
          if constexpr (add) {
            flux += e_p * b_q - e_q * b_p;
          } else {
            flux = e_p * b_q - e_q * b_p;
          }
        });
      });
}

//! Set (or add) the Poynting flux eta J x B of the face field in_t of md_in to the energy
//! fluxes of md_out, with eta_edge from md_out
template <bool add, typename in_t>
void SetPoyntingFlux(MeshData<Real> *md_in, MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  auto vin = riot::MakePack<in_t>(md_in);
  auto vout = riot::MakePack<ccbulk::total_material_energy>(
      md_out, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  auto veta = riot::MakePack<eebulk::Deta>(md_out);
  if (vin.GetNBlocks() == 0) return;
  const int ndim = md_in->GetMeshPointer()->ndim;
  SetPoyntingFluxDir<0, add, in_t>(md_in, vin, vout, veta);
  if (ndim > 1) SetPoyntingFluxDir<1, add, in_t>(md_in, vin, vout, veta);
  if (ndim > 2) SetPoyntingFluxDir<2, add, in_t>(md_in, vin, vout, veta);
}

//! The EMF of A, eta curl md, in the edge fluxes of md
TaskStatus SetResistiveOperatorEMF(std::shared_ptr<MeshData<Real>> &md_mat,
                                   std::shared_ptr<MeshData<Real>> &md) {
  SetResistiveEMF<false, rbfield, rbfield>(md.get(), md.get(), md_mat.get());
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
// Ohmic heating

//! eta_e J_e^2 of the E_n edge e of cell c, with dp and dq its transverse unit offsets
template <int n, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeJE(const Coords_t &coords, const Index3 &c,
                                        const View_t &pv, const Idx_t e, const Off_t dp,
                                        const Off_t dq) {
  const Real j = DiscreteOperators::DualCurl<n, var_t>(coords, c, pv, e, dp, dq);
  return pv(EdgeTE(n), eebulk::Deta(), e) * j * j;
}

//! A quarter of the sum of eta_e J_e^2 over the four E_n edges of cell c, at offsets 0,
//! dp, dq and dp + dq. Along collapsed directions these are the same edge.
template <int n, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeOhmicHeating(const Coords_t &coords, const Index3 &c,
                                                  const View_t &pv, const Idx_t ci,
                                                  const Off_t dp, const Off_t dq) {
  const Index3 op = KJI(dp);
  const Index3 oq = KJI(dq);
  return 0.25 * (EdgeJE<n, var_t>(coords, c, pv, ci, dp, dq) +
                 EdgeJE<n, var_t>(coords, c + op, pv, ci + dp, dp, dq) +
                 EdgeJE<n, var_t>(coords, c + oq, pv, ci + dq, dp, dq) +
                 EdgeJE<n, var_t>(coords, c + op + oq, pv, ci + dp + dq, dp, dq));
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Resistivity::AddResistiveFluxes
//! \brief Add the explicit resistive EMF eta J to the edge fluxes of bfield, after
//!        CalculateCornerEMF has filled them with the ideal EMF, and the Poynting flux
//!        eta J x B to the energy fluxes
TaskStatus AddResistiveFluxes(MeshData<Real> *md) {
  if (md->NumBlocks() == 0) return TaskStatus::complete;
  FillResistivity(md);
  SetResistiveEMF<true, ffbulk::bfield, ffbulk::bfield>(md, md, md);
  SetPoyntingFlux<true, ffbulk::bfield>(md, md);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Resistivity::SetImplicitResistiveFluxes
//! \brief Set the bfield edge fluxes to the resistive EMF of the solution B* of the
//!        implicit solve, and the energy fluxes to its Poynting flux
TaskStatus SetImplicitResistiveFluxes(MeshData<Real> *md_u, MeshData<Real> *md_base) {
  SetResistiveEMF<false, rbfield, ffbulk::bfield>(md_u, md_base, md_base);
  SetPoyntingFlux<false, rbfield>(md_u, md_base);
  return TaskStatus::complete;
}

namespace {
//! \brief The energy update of UpdateResistiveEnergy that also heats the electrons with
//!        Q_e = dE - d(B^2/2), the change of the total energy less that of the magnetic
//!        energy of the cell field. B^n is ccbulk::bfield (set by Hydro::FaceToCellB
//!        before the CT update) and B^{n+1} the same interpolation of the updated faces,
//!        so the ion energy that FillSharedDerived forms, E - KE - B^2/2 - E_e, is
//!        unchanged by the step.
template <int NDIM>
void UpdateResistiveEnergyElectrons(MeshData<Real> *md, const Real dt) {
  using parthenon::PDOpt;
  using energy = ccbulk::total_material_energy;
  using eint = ccbulk::electron_internal_energy;
  using bf = ffbulk::bfield;
  using DiscreteOperators::CellFaceComponent;
  auto v = riot::MakePack<energy, eint, bf, ccbulk::bfield>(
      md, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          const Real de =
              -dt * DiscreteOperators::Divergence<energy>(coords, cc, fv, c, d1, d2, d3);
          const Real b0 = CellFaceComponent<0, NDIM, bf>(coords, cc, pv, c, d1);
          const Real b1 = CellFaceComponent<1, NDIM, bf>(coords, cc, pv, c, d2);
          const Real b2 = CellFaceComponent<2, NDIM, bf>(coords, cc, pv, c, d3);
          const Real dbsq =
              0.5 * ((SQR(b0) + SQR(b1) + SQR(b2)) -
                     (SQR(pv(ccbulk::bfield(0), c)) + SQR(pv(ccbulk::bfield(1), c)) +
                      SQR(pv(ccbulk::bfield(2), c))));
          pv(energy(), c) += de;
          pv(eint(), c) += de - dbsq;
        });
      });
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Resistivity::UpdateResistiveEnergy
//! \brief Update the total energy with the divergence of the implicit Poynting flux, and
//!        with ionization deposit the Ohmic heating in the electrons
TaskStatus UpdateResistiveEnergy(MeshData<Real> *md, const Real dt) {
  using parthenon::PDOpt;
  using energy = ccbulk::total_material_energy;
  auto *pm = md->GetMeshPointer();
  if (pm->packages.Get("resistivity")->Param<bool>("heat_electrons")) {
    switch (pm->ndim) {
    case 1:
      UpdateResistiveEnergyElectrons<1>(md, dt);
      break;
    case 2:
      UpdateResistiveEnergyElectrons<2>(md, dt);
      break;
    default:
      UpdateResistiveEnergyElectrons<3>(md, dt);
    }
    return TaskStatus::complete;
  }
  auto v =
      riot::MakePack<energy>(md, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto c) {
          pv(energy(), c) -=
              dt * DiscreteOperators::Divergence<energy>(
                       coords, Index3(idx_range.GetKJI(c)), fv, c, d1, d2, d3);
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Resistivity::AddOhmicHeating
//! \brief The Ohmic heating of the explicit EMF as an electron energy source in dudt,
//!        sum_n 1/4 sum_e eta_e J_e^2 over the four E_n edges of each cell. Summed with
//!        the cell volumes, this is sum_e V_e J_e E_e over the edges, the loss of the
//!        magnetic energy of the faces, with V_e the mean volume of the four cells. Uses
//!        the edge eta that AddResistiveFluxes fills.
TaskStatus AddOhmicHeating(MeshData<Real> *md, MeshData<Real> *dudt) {
  using eint = ccbulk::electron_internal_energy;
  using bf = ffbulk::bfield;
  auto v = riot::MakePack<bf, eebulk::Deta>(md);
  auto dv = riot::MakePack<eint>(dudt);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto pdv = RiotLoop::make_pack_view(idx_range, dv);
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          pdv(eint(), c) = EdgeOhmicHeating<0, bf>(coords, cc, pv, c, d2, d3) +
                           EdgeOhmicHeating<1, bf>(coords, cc, pv, c, d3, d1) +
                           EdgeOhmicHeating<2, bf>(coords, cc, pv, c, d1, d2);
        });
      });
  return TaskStatus::complete;
}

namespace {
//----------------------------------------------------------------------------------------
// Action of A

//! \brief out = in + dt [curl E - eta_face grad div in] on the F_d faces, where E is
//!        the edge flux of in. Radial faces on the axis have zero area and are left
//!        unchanged.
template <int d, typename Pack_t, typename PackEta_t>
void ApplyResistiveDir(MeshData<Real> *md, const Pack_t &vin, const Pack_t &vout,
                       const PackEta_t &veta, const Real dt) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  constexpr TE te = FaceTE(d);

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
        auto bout = RiotLoop::make_var_view(idx_range, vout, te, rbfield());
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vin);
        auto eta_f = RiotLoop::make_var_view(idx_range, veta, te, ffbulk::Deta());
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          const Real rate =
              DiscreteOperators::Curl<d, rbfield>(coords, c, fv, f, dp, dq) -
              eta_f(f) * DiscreteOperators::GradDiv<d, rbfield>(coords, c, pv, f, d1, d2,
                                                                d3, dd);
          bout(f) = pv(te, rbfield(), f) + dt * rate;
        });
      });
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
  auto veta = riot::MakePack<ffbulk::Deta>(md_mat.get());
  if (vin.GetNBlocks() == 0) return TaskStatus::complete;
  const Real dt = md->GetMeshPointer()->packages.Get("resistivity")->Param<Real>("dt");
  ApplyResistiveDir<0>(md, vin, vout, veta, dt);
  ApplyResistiveDir<1>(md, vin, vout, veta, dt);
  ApplyResistiveDir<2>(md, vin, vout, veta, dt);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
// Diagonal of A

//! eta_e L_n^2 / V_e of the E_n edge of cell c, with e its index into eta_e and dp and dq
//! its transverse unit offsets
template <int n, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeStiffness(const Coords_t &coords, const Index3 &c,
                                               const View_t &eta_e, const Idx_t e,
                                               const Off_t dp, const Off_t dq) {
  const Real len = Measure<EdgeTE(n)>(coords, c);
  const Real vol = DiscreteOperators::EdgeControlVolume(coords, c, dp, dq);
  return (vol > 0.0) ? eta_e(e) * len * len / vol : 0.0;
}

//! Sum of eta_e L^2 / V_e over the four edges bounding the F_d face f of cell c, the two
//! E_q edges offset along p and the two E_p edges offset along q. An edge pair along a
//! collapsed direction is a single edge, whose two terms in the curl cancel.
template <int d, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceEdgeStiffness(const Coords_t &coords,
                                                   const Index3 &c, const View_t &eta_p,
                                                   const View_t &eta_q, const Idx_t f,
                                                   const Off_t dd, const Off_t dp,
                                                   const Off_t dq) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  Real curl = 0.0;
  if (!RiotUtils::IsZeroOffset(dp)) {
    curl += EdgeStiffness<q>(coords, c, eta_q, f, dd, dp) +
            EdgeStiffness<q>(coords, c + KJI(dp), eta_q, f + dp, dd, dp);
  }
  if (!RiotUtils::IsZeroOffset(dq)) {
    curl += EdgeStiffness<p>(coords, c, eta_p, f, dq, dd) +
            EdgeStiffness<p>(coords, c + KJI(dq), eta_p, f + dq, dq, dd);
  }
  return curl;
}

//! \brief Diagonal of A on the F_d faces. The curl curl part couples the face to the two
//!        E_q edges offset along p and the two E_p edges offset along q, each with weight
//!        h_d eta_e L^2 / (A_d V_e). The grad-div part has weight eta_f A_d / h_d (1 /
//!        V_lo + 1 / V_hi) if d is active. Both reduce to 2 eta / dx^2 per active
//!        direction on a uniform grid with constant eta.
template <int d, typename Pack_t, typename PackEta_t>
void SetResistiveDiagonalDir(MeshData<Real> *md, const Pack_t &v, const PackEta_t &veta,
                             const Real dt) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  constexpr TE te = FaceTE(d);

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, te, TE::NN);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  const bool d_active = !RiotUtils::IsZeroOffset(dd);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto diag = RiotLoop::make_var_view(idx_range, v, te, rbfield());
        auto eta_p = RiotLoop::make_var_view(idx_range, veta, EdgeTE(p), eebulk::Deta());
        auto eta_q = RiotLoop::make_var_view(idx_range, veta, EdgeTE(q), eebulk::Deta());
        auto eta_f = RiotLoop::make_var_view(idx_range, veta, te, ffbulk::Deta());
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          Real a = 1.0;
          const Real area = Measure<te>(coords, c);
          if (area > 0.0) {
            const Real h = DiscreteOperators::FaceDualLength<d>(coords, c, dd);
            Real stiffness =
                h / area * FaceEdgeStiffness<d>(coords, c, eta_p, eta_q, f, dd, dp, dq);
            if (d_active) {
              stiffness += eta_f(f) * area / h *
                           (1.0 / Measure<TE::CC>(coords, c) +
                            1.0 / Measure<TE::CC>(coords, c - KJI(dd)));
            }
            a += dt * stiffness;
          }
          diag(f) = a;
        });
      });
}

//----------------------------------------------------------------------------------------
// Copy between face fields

//! Copy the face field from_t on md_from to to_t on md_to, on the interior faces
template <int d, typename from_t, typename to_t, typename PackFrom_t, typename PackTo_t>
void CopyFaceFieldDir(MeshData<Real> *md, const PackFrom_t &vfrom, const PackTo_t &vto) {
  constexpr TE te = FaceTE(d);
  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vfrom.GetNBlocks(), md, te, TE::NN);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto from = RiotLoop::make_var_view(idx_range, vfrom, te, from_t());
        auto to = RiotLoop::make_var_view(idx_range, vto, te, to_t());
        RiotLoop::inner(idx_range, [&](const auto f) { to(f) = from(f); });
      });
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Resistivity::CopyBToResistiveSolve
//! \brief Set the initial guess and right hand side of the resistive solve to B^n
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

//----------------------------------------------------------------------------------------
//! \fn  TaskID Resistivity::ResistiveEquation::Ax
//! \brief The edge EMF eta curl md_in, corrected at fine-coarse boundaries on leaf
//!        grids (including the base_block_coarsenings multigrid levels), then the face
//!        update. Two-level composite multigrid levels skip the flux correction, as in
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
//! \fn  TaskStatus Resistivity::ResistiveEquation::SetDiagonal
TaskStatus ResistiveEquation::SetDiagonal(std::shared_ptr<MeshData<Real>> &md_mat,
                                          std::shared_ptr<MeshData<Real>> &md_diag) {
  auto *md = md_diag.get();
  auto v = riot::MakePack<rbfield>(md);
  auto veta = riot::MakePack<eebulk::Deta, ffbulk::Deta>(md_mat.get());
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  const Real dt = md->GetMeshPointer()->packages.Get("resistivity")->Param<Real>("dt");
  SetResistiveDiagonalDir<0>(md, v, veta, dt);
  SetResistiveDiagonalDir<1>(md, v, veta, dt);
  SetResistiveDiagonalDir<2>(md, v, veta, dt);
  return TaskStatus::complete;
}

} // namespace Resistivity
