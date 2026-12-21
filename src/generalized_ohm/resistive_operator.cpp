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

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <type_traits>
#include <vector>

#include <kokkos_abstraction.hpp>
#include <pack/sparse_pack/sparse_pack.hpp>
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "generalized_ohm.hpp"
#include "resistivity_equation.hpp"
#include "riot_utils/discrete_operators.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "transport_coefficients.hpp"
#include "variables.hpp"

namespace GeneralizedOhm {

namespace {
namespace DiscreteOperators = RiotUtils::DiscreteOperators;
using DiscreteOperators::CellCurrent;
using DiscreteOperators::CellFaceComponent;
using DiscreteOperators::CellGradient;
using DiscreteOperators::Dir;
using DiscreteOperators::EdgeCellMean;
using DiscreteOperators::EdgeTE;
using DiscreteOperators::FaceTE;
using DiscreteOperators::Index3;
using DiscreteOperators::KJI;
using DiscreteOperators::Measure;
using DiscreteOperators::Voigt;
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

//! Component m of the cell field at the F_d face f of cell c, the mean of the cells on
//! either side (CellFaceComponent), with dd and dm the unit offsets along d and m
template <int m, typename in_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceCellField(const Coords_t &coords, const Index3 &c,
                                               const View_t &pv, const Idx_t f,
                                               const Off_t dd, const Off_t dm) {
  return 0.5 * (CellFaceComponent<m, in_t>(coords, c, pv, f, dm) +
                CellFaceComponent<m, in_t>(coords, c - KJI(dd), pv, f - dd, dm));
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

  // The energy fluxes are of a cell variable, unlike the face and edge fields
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md, te, TE::CC);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, vin);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        auto eta_p = RiotLoop::make_var_view(idx_range, veta, EdgeTE(p), eebulk::Deta());
        auto eta_q = RiotLoop::make_var_view(idx_range, veta, EdgeTE(q), eebulk::Deta());
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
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
          const Real b_p = FaceCellField<p, in_t>(coords, c, pv, f, dd, dp);
          const Real b_q = FaceCellField<q, in_t>(coords, c, pv, f, dd, dq);
          Real &flux = fv(te, ccbulk::total_material_energy(), f);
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

//----------------------------------------------------------------------------------------
// Anisotropic part of the resistive EMF (braginskii model)
//
// The EMF (D_par I + W) J with W = (D_perp - D_par) (I - bhat bhat) splits into the
// isotropic edge EMF D_par J above and a correction from the cells: J_c, the mean of the
// four edge currents of each kind of the cell, gives the cell EMF W J_c, and each edge
// takes the volume-weighted mean of the cell EMF of its four cells,
//   E_e = sum_c V_c (W J_c)_n / (4 V_e).
// Then sum_e V_e J_e E_e = sum_c V_c J_c . W J_c >= 0, so the correction to A is
// positive semi-definite in the inner product in which the isotropic part is symmetric,
// and it adds the heating J_c . W J_c to the cells.

//! Set the cell EMF resistive_cell_emf in the cells of md_coef and one cell beyond,
//! which the edges of the interior need: with anisotropic, the correction W J_c of the
//! face field in_t of md_in, with W = ccbulk::Deta_aniso of md_coef, set over the whole
//! block by FillResistivity, and with seebeck the Seebeck EMF of the T_e of md_coef
//! (SeebeckCellEMF)
template <typename in_t, bool anisotropic, bool seebeck>
void SetCellEMF(MeshData<Real> *md_in, MeshData<Real> *md_coef) {
  using w = ccbulk::Deta_aniso;
  using emf = ccbulk::resistive_cell_emf;
  using tele = ccbulk::electron_temperature;
  using beta_perp = ccbulk::thermoelectric_perp;
  using s = ccbulk::thermoelectric_aniso;
  auto vin = riot::MakePack<in_t>(md_in);
  auto vc = riot::MakePack<w, tele, beta_perp, s, emf>(md_coef);
  if (vc.GetNBlocks() == 0) return;
  // The cell current reads the face field, of its own memory layout
  using lt = std::conditional_t<anisotropic,
                                RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>,
                                RiotUtils::LoopType<>>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 1, vc.GetNBlocks(), md_coef, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const typename lt::idx_range_t &idx_range, const int b) {
        auto &coords = vc.GetCoordinates(b);
        auto pc = RiotLoop::make_pack_view(idx_range, vc);
        // The face field is only viewed with the correction
        auto pv = [&]() {
          if constexpr (anisotropic) {
            return RiotLoop::make_pack_view(idx_range, vin);
          } else {
            return pc;
          }
        }();
        auto t = [&](const auto ci) -> Real { return pc(tele(), ci); };
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          if constexpr (anisotropic) {
            const Real j[3] = {CellCurrent<0, in_t>(coords, cc, pv, c, d2, d3),
                               CellCurrent<1, in_t>(coords, cc, pv, c, d3, d1),
                               CellCurrent<2, in_t>(coords, cc, pv, c, d1, d2)};
            for (int a = 0; a < 3; ++a) {
              pc(emf(a), c) = pc(w(Voigt(a, 0)), c) * j[0] +
                              pc(w(Voigt(a, 1)), c) * j[1] + pc(w(Voigt(a, 2)), c) * j[2];
            }
          }
          if constexpr (seebeck) {
            const Real g[3] = {CellGradient<0>(coords, cc, t, c, d1),
                               CellGradient<1>(coords, cc, t, c, d2),
                               CellGradient<2>(coords, cc, t, c, d3)};
            const Real s_g = pc(s(0), c) * g[0] + pc(s(1), c) * g[1] + pc(s(2), c) * g[2];
            for (int d = 0; d < 3; ++d) {
              const Real e = -(pc(beta_perp(), c) * g[d] + pc(s(d), c) * s_g);
              if constexpr (anisotropic) {
                pc(emf(d), c) += e;
              } else {
                pc(emf(d), c) = e;
              }
            }
          }
        });
      });
}

//! Set (or add, if add) the edge EMF of the cell EMF emf_t to the E_n edge fluxes of
//! out_t
template <int n, bool add, typename emf_t, typename out_t, typename PackC_t,
          typename PackOut_t>
void CellToEdgeEMFDir(MeshData<Real> *md, const PackC_t &vc, const PackOut_t &vout) {
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vc.GetNBlocks(), md, EdgeTE(n), TE::CC);
  const auto dp = idx_space.GetDelta(Dir((n + 1) % 3));
  const auto dq = idx_space.GetDelta(Dir((n + 2) % 3));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vc.GetCoordinates(b);
        auto emf_n = RiotLoop::make_var_view(idx_range, vc, TE::CC, emf_t(n));
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        RiotLoop::inner(idx_range, [&](const auto e) {
          const Real emf =
              EdgeCellMean(coords, Index3(idx_range.GetKJI(e)), emf_n, e, dp, dq);
          if constexpr (add) {
            fv(EdgeTE(n), out_t(), e) += emf;
          } else {
            fv(EdgeTE(n), out_t(), e) = emf;
          }
        });
      });
}

//! Set (or add) the edge EMF of the cell EMF emf_t of md_coef (SetCellEMF, or the
//! Righi-Leduc w) to the edge fluxes of out_t of md_out
template <bool add, typename emf_t, typename out_t>
void CellToEdgeEMF(MeshData<Real> *md_coef, MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  auto vc = riot::MakePack<emf_t>(md_coef);
  auto vout = riot::MakePack<out_t>(md_out, std::vector<int>{},
                                    std::set<PDOpt>{PDOpt::WithFluxes});
  if (vc.GetNBlocks() == 0) return;
  CellToEdgeEMFDir<0, add, emf_t, out_t>(md_coef, vc, vout);
  CellToEdgeEMFDir<1, add, emf_t, out_t>(md_coef, vc, vout);
  CellToEdgeEMFDir<2, add, emf_t, out_t>(md_coef, vc, vout);
}

//! Add the Poynting flux of the edge EMF of the cell EMF to the F_d energy fluxes, formed
//! from the edge EMF and the cell field as in SetPoyntingFluxDir
template <int d, typename in_t, typename PackIn_t, typename PackC_t, typename PackOut_t>
void AddCellEMFPoyntingFluxDir(MeshData<Real> *md, const PackIn_t &vin, const PackC_t &vc,
                               const PackOut_t &vout) {
  using emf = ccbulk::resistive_cell_emf;
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;

  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md,
                                     FaceTE(d), TE::CC);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, vin);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        auto emf_p = RiotLoop::make_var_view(idx_range, vc, TE::CC, emf(p));
        auto emf_q = RiotLoop::make_var_view(idx_range, vc, TE::CC, emf(q));
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          const Real e_p =
              0.5 * (EdgeCellMean(coords, c, emf_p, f, dq, dd) +
                     EdgeCellMean(coords, c + KJI(dq), emf_p, f + dq, dq, dd));
          const Real e_q =
              0.5 * (EdgeCellMean(coords, c, emf_q, f, dd, dp) +
                     EdgeCellMean(coords, c + KJI(dp), emf_q, f + dp, dd, dp));
          const Real b_p = FaceCellField<p, in_t>(coords, c, pv, f, dd, dp);
          const Real b_q = FaceCellField<q, in_t>(coords, c, pv, f, dd, dq);
          fv(FaceTE(d), ccbulk::total_material_energy(), f) += e_p * b_q - e_q * b_p;
        });
      });
}

//! Add the Poynting flux of the edge EMF of the cell EMF of md_out, with the cell field
//! of the face field in_t of md_in, to the energy fluxes of md_out
template <typename in_t>
void AddCellEMFPoyntingFlux(MeshData<Real> *md_in, MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  auto vin = riot::MakePack<in_t>(md_in);
  auto vc = riot::MakePack<ccbulk::resistive_cell_emf>(md_out);
  auto vout = riot::MakePack<ccbulk::total_material_energy>(
      md_out, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  if (vin.GetNBlocks() == 0) return;
  const int ndim = md_in->GetMeshPointer()->ndim;
  AddCellEMFPoyntingFluxDir<0, in_t>(md_in, vin, vc, vout);
  if (ndim > 1) AddCellEMFPoyntingFluxDir<1, in_t>(md_in, vin, vc, vout);
  if (ndim > 2) AddCellEMFPoyntingFluxDir<2, in_t>(md_in, vin, vc, vout);
}

//----------------------------------------------------------------------------------------
// Seebeck EMF (thermoelectric coupling)
//
// The thermal force adds the EMF -chi k_B beta . grad T_e, with T_e of the start of the
// step, to the implicit EMF. It is set in the cells, from the centred gradient of T_e,
// and taken to the edges as the anisotropic correction is (EdgeCellMean). With uniform
// beta its curl vanishes on a uniform grid, as the curl of a gradient does. Its work
// J . E on the current heats the electrons through the energy update, and the Peltier
// flux of the electron conduction, from the same beta and the adjoint of the same
// gradient, returns it (electron_conduction.cpp).

//----------------------------------------------------------------------------------------
// Biermann battery
//
// The EMF -chi k_B T_e grad ln n_e, the electron pressure EMF -chi grad p_e / n_e less
// the gradient -chi k_B grad T_e, which generates no field. With T_e and n_e of the start
// of the step it is a source, independent of B. It is set on the edges from T_e and
// ln n_e on the nodes, the means over the cells sharing each node: on the edge from node
// a to node b, of length L,
//   L E = -chi k_B (T_a + T_b) / 2 (ln n_b - ln n_a),
// so its circulation around a face telescopes, and the field it generates vanishes to
// round-off when T_e is uniform, when n_e is uniform, or when T_e is affine in ln n_e.

//! T_e and ln n_e (n_e floored at ne_floor) of the pack view pc at the node of index ni,
//! the means over the cells below it along each active direction, with d1, d2 and d3
//! the unit offsets
template <typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION void
NodeBiermannState(const View_t &pc, const Idx_t ni, const Off_t d1, const Off_t d2,
                  const Off_t d3, const int ndim, const Real ne_floor, Real &tele,
                  Real &log_ne) {
  using te = ccbulk::electron_temperature;
  using ne = ccbulk::electron_number_density;
  const int nk = (ndim > 2) ? 2 : 1;
  const int nj = (ndim > 1) ? 2 : 1;
  tele = 0.0;
  log_ne = 0.0;
  for (int ok = 0; ok < nk; ++ok) {
    for (int oj = 0; oj < nj; ++oj) {
      for (int oi = 0; oi < 2; ++oi) {
        const auto ci = ni - ok * d3 - oj * d2 - oi * d1;
        tele += pc(te(), ci);
        log_ne += std::log(std::max(pc(ne(), ci), ne_floor));
      }
    }
  }
  const Real w = 1.0 / (2 * nj * nk);
  tele *= w;
  log_ne *= w;
}

//! Biermann EMF of the E_n edge c of index e, from T_e and n_e of the pack view pc,
//! zero along inactive directions and on edges of zero length (the cylindrical axis)
template <int n, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeBiermannEMF(const Coords_t &coords, const View_t &pc,
                                                 const Index3 &c, const Idx_t e,
                                                 const Off_t d1, const Off_t d2,
                                                 const Off_t d3, const int ndim,
                                                 const Real ne_floor) {
  constexpr Real chi_kb = Transport::chi * Ionization::CouplingModelConstants::kberg;
  const Real len = Measure<EdgeTE(n)>(coords, c);
  if (n >= ndim || len <= 0.0) return 0.0;
  Real ta, la, tb, lb;
  const Off_t dn = (n == 0) ? d1 : ((n == 1) ? d2 : d3);
  NodeBiermannState(pc, e, d1, d2, d3, ndim, ne_floor, ta, la);
  NodeBiermannState(pc, e + dn, d1, d2, d3, ndim, ne_floor, tb, lb);
  return -chi_kb * 0.5 * (ta + tb) * (lb - la) / len;
}

//! The electron number density floor of the logarithm, that of the ion number density
//! and charge state of the ionization package
Real BiermannDensityFloor(MeshData<Real> *md) {
  auto &ionization = md->GetMeshPointer()->packages.Get("ionization");
  return ionization->Param<Real>("zbar_floor") *
         ionization->Param<Real>("ion_number_density_floor");
}

//! Set (or add, if add) the Biermann EMF of T_e and n_e of md_base to the E_n edge
//! fluxes of out_t
template <int n, bool add, typename out_t, typename Pack_t, typename PackOut_t>
void SetBiermannEMFDir(MeshData<Real> *md, const Pack_t &v, const PackOut_t &vout,
                       const Real ne_floor) {
  const int ndim = md->GetMeshPointer()->ndim;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, EdgeTE(n), TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pc = RiotLoop::make_pack_view(idx_range, v);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        RiotLoop::inner(idx_range, [&](const auto e) {
          const Real emf = EdgeBiermannEMF<n>(coords, pc, Index3(idx_range.GetKJI(e)), e,
                                              d1, d2, d3, ndim, ne_floor);
          if constexpr (add) {
            fv(EdgeTE(n), out_t(), e) += emf;
          } else {
            fv(EdgeTE(n), out_t(), e) = emf;
          }
        });
      });
}

//! Set (or add) the Biermann EMF of md_base to the edge fluxes of out_t of md_out
template <bool add, typename out_t>
void SetBiermannEMF(MeshData<Real> *md_base, MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  auto v = riot::MakePack<ccbulk::electron_temperature, ccbulk::electron_number_density>(
      md_base);
  auto vout = riot::MakePack<out_t>(md_out, std::vector<int>{},
                                    std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return;
  const Real ne_floor = BiermannDensityFloor(md_base);
  SetBiermannEMFDir<0, add, out_t>(md_base, v, vout, ne_floor);
  SetBiermannEMFDir<1, add, out_t>(md_base, v, vout, ne_floor);
  SetBiermannEMFDir<2, add, out_t>(md_base, v, vout, ne_floor);
}

//! Add the Poynting flux of the Biermann EMF to the F_d energy fluxes, formed from the
//! edge EMF and the cell field as in SetPoyntingFluxDir
template <int d, typename in_t, typename PackIn_t, typename Pack_t, typename PackOut_t>
void AddBiermannPoyntingFluxDir(MeshData<Real> *md, const PackIn_t &vin, const Pack_t &v,
                                const PackOut_t &vout, const Real ne_floor) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  const int ndim = md->GetMeshPointer()->ndim;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md,
                                     FaceTE(d), TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, vin);
        auto pc = RiotLoop::make_pack_view(idx_range, v);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          const Real e_p =
              0.5 * (EdgeBiermannEMF<p>(coords, pc, c, f, d1, d2, d3, ndim, ne_floor) +
                     EdgeBiermannEMF<p>(coords, pc, c + KJI(dq), f + dq, d1, d2, d3, ndim,
                                        ne_floor));
          const Real e_q =
              0.5 * (EdgeBiermannEMF<q>(coords, pc, c, f, d1, d2, d3, ndim, ne_floor) +
                     EdgeBiermannEMF<q>(coords, pc, c + KJI(dp), f + dp, d1, d2, d3, ndim,
                                        ne_floor));
          const Real b_p = FaceCellField<p, in_t>(coords, c, pv, f, dd, dp);
          const Real b_q = FaceCellField<q, in_t>(coords, c, pv, f, dd, dq);
          fv(FaceTE(d), ccbulk::total_material_energy(), f) += e_p * b_q - e_q * b_p;
        });
      });
}

//! Add the Poynting flux of the Biermann EMF of md_out, with the cell field of the face
//! field in_t of md_in, to the energy fluxes of md_out
template <typename in_t>
void AddBiermannPoyntingFlux(MeshData<Real> *md_in, MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  auto vin = riot::MakePack<in_t>(md_in);
  auto v = riot::MakePack<ccbulk::electron_temperature, ccbulk::electron_number_density>(
      md_out);
  auto vout = riot::MakePack<ccbulk::total_material_energy>(
      md_out, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  if (vin.GetNBlocks() == 0) return;
  const Real ne_floor = BiermannDensityFloor(md_out);
  const int ndim = md_in->GetMeshPointer()->ndim;
  AddBiermannPoyntingFluxDir<0, in_t>(md_in, vin, v, vout, ne_floor);
  if (ndim > 1) AddBiermannPoyntingFluxDir<1, in_t>(md_in, vin, v, vout, ne_floor);
  if (ndim > 2) AddBiermannPoyntingFluxDir<2, in_t>(md_in, vin, v, vout, ne_floor);
}

//----------------------------------------------------------------------------------------
// Nernst effect
//
// The EMF -chi k_B beta_wedge bhat x grad T_e = -u_N x B, with the Nernst velocity
// u_N = -nu grad_perp T_e and nu = (beta_wedge / x_e) k_B tau_e / m_e, finite at B = 0.
// It advects B down the gradient of T_e. With u_N and B of the start of the step it is
// explicit, a source on the right hand side of the B solve, stable for
// dt sum_d |u_N,d| / dx_d <= 1 (the timestep limit of the package). u_N is set in the
// cells, from the centred gradient of T_e of the Seebeck EMF, and taken to the edges as
// the volume weighted mean of the cells sharing them. On the E_n edges, (n, p, q) cyclic,
//   E_n = -(u_p B_q - u_q B_p),
// with B_q of the F_q face upwind along p and B_p of the F_p face upwind along q, the
// donor cell EMF of kinematic constrained transport. Its work J . E on the current heats
// the electrons through the energy update, as that of the other source EMFs does.

//! Nernst EMF of the E_n edge e of cell c, with dp and dq its transverse unit offsets,
//! from the velocity views u_p and u_q of the cells and the face field bf of pv
template <int n, typename bf, typename Coords_t, typename View_t, typename UView_t,
          typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeNernstEMF(const Coords_t &coords, const Index3 &c,
                                               const View_t &pv, const UView_t &u_p,
                                               const UView_t &u_q, const Idx_t e,
                                               const Off_t dp, const Off_t dq) {
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;
  const Real up = EdgeCellMean(coords, c, u_p, e, dp, dq);
  const Real uq = EdgeCellMean(coords, c, u_q, e, dp, dq);
  const Real b_q = (up > 0.0) ? pv(FaceTE(q), bf(), e - dp) : pv(FaceTE(q), bf(), e);
  const Real b_p = (uq > 0.0) ? pv(FaceTE(p), bf(), e - dq) : pv(FaceTE(p), bf(), e);
  return -(up * b_q - uq * b_p);
}

//! Set (or add, if add) the Nernst EMF of the face field and Nernst velocity of v to the
//! E_n edge fluxes of out_t
template <int n, bool add, typename out_t, typename Pack_t, typename PackOut_t>
void SetNernstEMFDir(MeshData<Real> *md, const Pack_t &v, const PackOut_t &vout) {
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;
  using u = ccbulk::nernst_velocity;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, EdgeTE(n), TE::CC);
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto u_p = RiotLoop::make_var_view(idx_range, v, TE::CC, u(p));
        auto u_q = RiotLoop::make_var_view(idx_range, v, TE::CC, u(q));
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        RiotLoop::inner(idx_range, [&](const auto e) {
          const Real emf = EdgeNernstEMF<n, ffbulk::bfield>(
              coords, Index3(idx_range.GetKJI(e)), pv, u_p, u_q, e, dp, dq);
          if constexpr (add) {
            fv(EdgeTE(n), out_t(), e) += emf;
          } else {
            fv(EdgeTE(n), out_t(), e) = emf;
          }
        });
      });
}

//! Set (or add) the Nernst EMF of B and the Nernst velocity (SetNernstCellVelocity) of
//! md_base to the edge fluxes of out_t of md_out
template <bool add, typename out_t>
void SetNernstEMF(MeshData<Real> *md_base, MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  auto v = riot::MakePack<ffbulk::bfield, ccbulk::nernst_velocity>(md_base);
  auto vout = riot::MakePack<out_t>(md_out, std::vector<int>{},
                                    std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return;
  SetNernstEMFDir<0, add, out_t>(md_base, v, vout);
  SetNernstEMFDir<1, add, out_t>(md_base, v, vout);
  SetNernstEMFDir<2, add, out_t>(md_base, v, vout);
}

//! Add the Poynting flux of the Nernst EMF of v to the F_d energy fluxes, formed from the
//! edge EMF and the cell field as in SetPoyntingFluxDir
template <int d, typename in_t, typename PackIn_t, typename Pack_t, typename PackOut_t>
void AddNernstPoyntingFluxDir(MeshData<Real> *md, const PackIn_t &vin, const Pack_t &v,
                              const PackOut_t &vout) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  using u = ccbulk::nernst_velocity;
  using bf = ffbulk::bfield;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, vin.GetNBlocks(), md,
                                     FaceTE(d), TE::CC);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vin.GetCoordinates(b);
        auto pin = RiotLoop::make_pack_view(idx_range, vin);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vout);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto u_d = RiotLoop::make_var_view(idx_range, v, TE::CC, u(d));
        auto u_p = RiotLoop::make_var_view(idx_range, v, TE::CC, u(p));
        auto u_q = RiotLoop::make_var_view(idx_range, v, TE::CC, u(q));
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          // The E_p edges have transverse directions (q, d) and the E_q edges (d, p)
          const Real e_p =
              0.5 *
              (EdgeNernstEMF<p, bf>(coords, c, pv, u_q, u_d, f, dq, dd) +
               EdgeNernstEMF<p, bf>(coords, c + KJI(dq), pv, u_q, u_d, f + dq, dq, dd));
          const Real e_q =
              0.5 *
              (EdgeNernstEMF<q, bf>(coords, c, pv, u_d, u_p, f, dd, dp) +
               EdgeNernstEMF<q, bf>(coords, c + KJI(dp), pv, u_d, u_p, f + dp, dd, dp));
          const Real b_p = FaceCellField<p, in_t>(coords, c, pin, f, dd, dp);
          const Real b_q = FaceCellField<q, in_t>(coords, c, pin, f, dd, dq);
          fv(FaceTE(d), ccbulk::total_material_energy(), f) += e_p * b_q - e_q * b_p;
        });
      });
}

//! Add the Poynting flux of the Nernst EMF of md_out, with the cell field of the face
//! field in_t of md_in, to the energy fluxes of md_out
template <typename in_t>
void AddNernstPoyntingFlux(MeshData<Real> *md_in, MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  auto vin = riot::MakePack<in_t>(md_in);
  auto v = riot::MakePack<ffbulk::bfield, ccbulk::nernst_velocity>(md_out);
  auto vout = riot::MakePack<ccbulk::total_material_energy>(
      md_out, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  if (vin.GetNBlocks() == 0) return;
  const int ndim = md_in->GetMeshPointer()->ndim;
  AddNernstPoyntingFluxDir<0, in_t>(md_in, vin, v, vout);
  if (ndim > 1) AddNernstPoyntingFluxDir<1, in_t>(md_in, vin, v, vout);
  if (ndim > 2) AddNernstPoyntingFluxDir<2, in_t>(md_in, vin, v, vout);
}

//! rhs -= dt curl E on the F_d faces, with E the edge fluxes of rhs
template <int d, typename Pack_t>
void SubtractCurlDir(MeshData<Real> *md, const Pack_t &v, const Real dt) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  constexpr TE te = FaceTE(d);
  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, te, TE::NN);
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto rhs = RiotLoop::make_var_view(idx_range, v, te, rbfield());
        auto fv = RiotLoop::make_flux_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto f) {
          rhs(f) -= dt * DiscreteOperators::Curl<d, rbfield>(
                             coords, Index3(idx_range.GetKJI(f)), fv, f, dp, dq);
        });
      });
}

//! Whether the grid of md_mat applies the anisotropic correction of the braginskii
//! model. Its cell EMF reads two ghost layers of faces, which blocks of a single cell
//! cannot fill, so the coarsest multigrid levels keep the isotropic operator.
bool AnisotropicGrid(MeshData<Real> *md_mat) {
  auto &pkg = md_mat->GetMeshPointer()->packages.Get("generalized_ohm");
  return pkg->Param<bool>("anisotropic") && RiotUtils::HasTwoGhostLayers(md_mat);
}

//! The EMF of A, eta curl md, in the edge fluxes of md. With the braginskii model, every
//! grid with blocks of more than one cell adds the anisotropic correction, with the
//! restricted Deta_aniso on the multigrid levels.
TaskStatus SetResistiveOperatorEMF(std::shared_ptr<MeshData<Real>> &md_mat,
                                   std::shared_ptr<MeshData<Real>> &md) {
  SetResistiveEMF<false, rbfield, rbfield>(md.get(), md.get(), md_mat.get());
  if (AnisotropicGrid(md_mat.get())) {
    SetCellEMF<rbfield, true, false>(md.get(), md_mat.get());
    CellToEdgeEMF<true, ccbulk::resistive_cell_emf, rbfield>(md_mat.get(), md.get());
  }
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
//! \fn  TaskStatus GeneralizedOhm::AddResistiveFluxes
//! \brief Add the explicit resistive EMF eta J to the edge fluxes of bfield, after
//!        CalculateCornerEMF has filled them with the ideal EMF, and the Poynting flux
//!        eta J x B to the energy fluxes, with the anisotropic correction of the
//!        braginskii model
TaskStatus AddResistiveFluxes(MeshData<Real> *md) {
  if (md->NumBlocks() == 0) return TaskStatus::complete;
  FillResistivity(md);
  SetResistiveEMF<true, ffbulk::bfield, ffbulk::bfield>(md, md, md);
  SetPoyntingFlux<true, ffbulk::bfield>(md, md);
  if (md->GetMeshPointer()->packages.Get("generalized_ohm")->Param<bool>("anisotropic")) {
    SetCellEMF<ffbulk::bfield, true, false>(md, md);
    CellToEdgeEMF<true, ccbulk::resistive_cell_emf, ffbulk::bfield>(md, md);
    AddCellEMFPoyntingFlux<ffbulk::bfield>(md, md);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::SetImplicitResistiveFluxes
//! \brief Set the bfield edge fluxes to the resistive EMF of the solution B* of the
//!        implicit solve, and the energy fluxes to its Poynting flux, with the
//!        anisotropic correction of the braginskii model, the Seebeck EMF of the
//!        thermoelectric coupling, the Biermann EMF and the Nernst EMF
TaskStatus SetImplicitResistiveFluxes(MeshData<Real> *md_u, MeshData<Real> *md_base) {
  SetResistiveEMF<false, rbfield, ffbulk::bfield>(md_u, md_base, md_base);
  SetPoyntingFlux<false, rbfield>(md_u, md_base);
  auto &pkg = md_u->GetMeshPointer()->packages.Get("generalized_ohm");
  // The anisotropic correction of B* and the Seebeck EMF, of the T_e of SetSourceEMF,
  // as one cell EMF (thermoelectric implies anisotropic)
  const bool anisotropic = pkg->Param<bool>("anisotropic");
  if (pkg->Param<bool>("thermoelectric")) {
    SetCellEMF<rbfield, true, true>(md_u, md_base);
  } else if (anisotropic) {
    SetCellEMF<rbfield, true, false>(md_u, md_base);
  }
  if (anisotropic) {
    CellToEdgeEMF<true, ccbulk::resistive_cell_emf, ffbulk::bfield>(md_base, md_base);
    AddCellEMFPoyntingFlux<rbfield>(md_u, md_base);
  }
  if (pkg->Param<bool>("biermann")) {
    SetBiermannEMF<true, ffbulk::bfield>(md_base, md_base);
    AddBiermannPoyntingFlux<rbfield>(md_u, md_base);
  }
  if (pkg->Param<bool>("nernst")) {
    // Of B^n, which the CT update has not changed yet, and u_N of SetSourceEMF
    SetNernstEMF<true, ffbulk::bfield>(md_base, md_base);
    AddNernstPoyntingFlux<rbfield>(md_u, md_base);
  }
  return TaskStatus::complete;
}

namespace {
//! \brief The energy update of UpdateResistiveEnergy. With heat_electrons it also heats
//!        the electrons with Q_e = dE - d(B^2/2), the change of the total energy less
//!        that of the magnetic energy of the cell field. B^n is ccbulk::bfield (set by
//!        Hydro::FaceToCellB before the CT update) and B^{n+1} the same interpolation of
//!        the updated faces, so the ion energy that FillSharedDerived forms,
//!        E - KE - B^2/2 - E_e, is unchanged by the step.
template <bool heat_electrons>
void UpdateResistiveEnergyImpl(MeshData<Real> *md, const Real dt) {
  using parthenon::PDOpt;
  using energy = ccbulk::total_material_energy;
  using eint = ccbulk::electron_internal_energy;
  using bf = ffbulk::bfield;
  const auto opts = std::set<PDOpt>{PDOpt::WithFluxes};
  auto v = [&]() {
    if constexpr (heat_electrons) {
      return riot::MakePack<energy, eint, bf, ccbulk::bfield>(md, std::vector<int>{},
                                                              opts);
    } else {
      return riot::MakePack<energy>(md, std::vector<int>{}, opts);
    }
  }();
  if (v.GetNBlocks() == 0) return;
  // The electron update mixes the cell and face memory layouts
  using lt = std::conditional_t<heat_electrons,
                                RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>,
                                RiotUtils::LoopType<>>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const typename lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          const Real de =
              -dt * DiscreteOperators::Divergence<energy>(coords, cc, fv, c, d1, d2, d3);
          pv(energy(), c) += de;
          if constexpr (heat_electrons) {
            const Real b0 = CellFaceComponent<0, bf>(coords, cc, pv, c, d1);
            const Real b1 = CellFaceComponent<1, bf>(coords, cc, pv, c, d2);
            const Real b2 = CellFaceComponent<2, bf>(coords, cc, pv, c, d3);
            const Real dbsq =
                0.5 * ((SQR(b0) + SQR(b1) + SQR(b2)) -
                       (SQR(pv(ccbulk::bfield(0), c)) + SQR(pv(ccbulk::bfield(1), c)) +
                        SQR(pv(ccbulk::bfield(2), c))));
            pv(eint(), c) += de - dbsq;
          }
        });
      });
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::UpdateResistiveEnergy
//! \brief Update the total energy with the divergence of the implicit Poynting flux, and
//!        with ionization deposit the Ohmic heating in the electrons
TaskStatus UpdateResistiveEnergy(MeshData<Real> *md, const Real dt) {
  auto &pkg = md->GetMeshPointer()->packages.Get("generalized_ohm");
  if (pkg->Param<bool>("heat_electrons")) {
    UpdateResistiveEnergyImpl<true>(md, dt);
  } else {
    UpdateResistiveEnergyImpl<false>(md, dt);
  }
  return TaskStatus::complete;
}

namespace {
//! Add the heating J_c . W J_c of the anisotropic correction to the electron energy
//! source, which summed with the cell volumes is sum_e V_e J_e E_e of the correction EMF
void AddAnisoOhmicHeating(MeshData<Real> *md, MeshData<Real> *dudt) {
  using eint = ccbulk::electron_internal_energy;
  using bf = ffbulk::bfield;
  using w = ccbulk::Deta_aniso;
  auto v = riot::MakePack<bf, w>(md);
  auto dv = riot::MakePack<eint>(dudt);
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
        auto qe = RiotLoop::make_var_view(idx_range, dv, TE::CC, eint());
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          const Real j[3] = {CellCurrent<0, bf>(coords, cc, pv, c, d2, d3),
                             CellCurrent<1, bf>(coords, cc, pv, c, d3, d1),
                             CellCurrent<2, bf>(coords, cc, pv, c, d1, d2)};
          Real q = 0.0;
          for (int m = 0; m < 3; ++m) {
            for (int n = 0; n < 3; ++n) {
              q += pv(w(Voigt(m, n)), c) * j[m] * j[n];
            }
          }
          qe(c) += q;
        });
      });
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::AddOhmicHeating
//! \brief The Ohmic heating of the explicit EMF as an electron energy source in dudt,
//!        sum_n 1/4 sum_e eta_e J_e^2 over the four E_n edges of each cell. Summed with
//!        the cell volumes, this is sum_e V_e J_e E_e over the edges, the loss of the
//!        magnetic energy of the faces, with V_e the mean volume of the four cells. Uses
//!        the edge eta that AddResistiveFluxes fills. The braginskii model adds the
//!        heating of its anisotropic correction.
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
        auto qe = RiotLoop::make_var_view(idx_range, dv, TE::CC, eint());
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          qe(c) = EdgeOhmicHeating<0, bf>(coords, cc, pv, c, d2, d3) +
                  EdgeOhmicHeating<1, bf>(coords, cc, pv, c, d3, d1) +
                  EdgeOhmicHeating<2, bf>(coords, cc, pv, c, d1, d2);
        });
      });
  if (md->GetMeshPointer()->packages.Get("generalized_ohm")->Param<bool>("anisotropic")) {
    AddAnisoOhmicHeating(md, dudt);
  }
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
  const Real dt =
      md->GetMeshPointer()->packages.Get("generalized_ohm")->Param<Real>("dt");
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
//!        direction on a uniform grid with constant eta. With anisotropic it adds the
//!        Jacobi diagonal (W_qq / dx_p^2 + W_pp / dx_q^2) / 4 of the anisotropic
//!        correction curl^T P^T W P curl, exact on a uniform grid with W = Deta_aniso of
//!        vw the mean of the two cells of the face in place of that of the cells the cell
//!        current of the face reaches, and without the terms of collapsed directions.
template <int d, bool anisotropic, typename Pack_t, typename PackEta_t, typename PackW_t>
void SetResistiveDiagonalDir(MeshData<Real> *md, const Pack_t &v, const PackEta_t &veta,
                             const PackW_t &vw, const Real dt) {
  using w = ccbulk::Deta_aniso;
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  constexpr TE te = FaceTE(d);

  // The correction reads W in the cells, of a memory layout other than the faces
  using lt = std::conditional_t<anisotropic,
                                RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>,
                                RiotUtils::LoopType<LoopConstraint::NoGhost>>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, te,
                                     anisotropic ? TE::CC : TE::NN);
  const auto dd = idx_space.GetDelta(Dir(d));
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  const bool d_active = !RiotUtils::IsZeroOffset(dd);
  const Real p_active = !RiotUtils::IsZeroOffset(dp);
  const Real q_active = !RiotUtils::IsZeroOffset(dq);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const typename lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto diag = RiotLoop::make_var_view(idx_range, v, te, rbfield());
        auto eta_p = RiotLoop::make_var_view(idx_range, veta, EdgeTE(p), eebulk::Deta());
        auto eta_q = RiotLoop::make_var_view(idx_range, veta, EdgeTE(q), eebulk::Deta());
        auto eta_f = RiotLoop::make_var_view(idx_range, veta, te, ffbulk::Deta());
        // W is only viewed with the correction
        auto w_view = [&](const int a) {
          if constexpr (anisotropic) {
            return RiotLoop::make_var_view(idx_range, vw, TE::CC, w(Voigt(a, a)));
          } else {
            return eta_f;
          }
        };
        auto wpp = w_view(p);
        auto wqq = w_view(q);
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
          if constexpr (anisotropic) {
            const Real idx2_p = p_active / SQR(coords.template Dxf<p + 1>(0, 0, 0));
            const Real idx2_q = q_active / SQR(coords.template Dxf<q + 1>(0, 0, 0));
            const Real w_pp = 0.5 * (wpp(f) + wpp(f - dd));
            const Real w_qq = 0.5 * (wqq(f) + wqq(f - dd));
            a += dt * 0.25 * (w_qq * idx2_p + w_pp * idx2_q);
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
//! \fn  TaskStatus GeneralizedOhm::SetSourceEMF
//! \brief Set the source EMF of the state of md_base, independent of B, in the edge
//!        fluxes of the resistive solve field of md_rhs: the Seebeck EMF of the
//!        thermoelectric coupling, set in the cells of md_base and from them on the
//!        edges, the Biermann EMF and the Nernst EMF of B^n, which is independent of the
//!        B of the solve
TaskStatus SetSourceEMF(MeshData<Real> *md_base, MeshData<Real> *md_rhs) {
  auto &pkg = md_base->GetMeshPointer()->packages.Get("generalized_ohm");
  // Whether an earlier source has set the edge fluxes, so that the next one adds to them
  bool set = false;
  if (pkg->Param<bool>("thermoelectric")) {
    SetCellEMF<rbfield, false, true>(md_base, md_base);
    CellToEdgeEMF<false, ccbulk::resistive_cell_emf, rbfield>(md_base, md_rhs);
    set = true;
  }
  if (pkg->Param<bool>("biermann")) {
    if (set) {
      SetBiermannEMF<true, rbfield>(md_base, md_rhs);
    } else {
      SetBiermannEMF<false, rbfield>(md_base, md_rhs);
    }
    set = true;
  }
  if (pkg->Param<bool>("nernst")) {
    SetNernstCellVelocity(md_base, 1);
    if (set) {
      SetNernstEMF<true, rbfield>(md_base, md_rhs);
    } else {
      SetNernstEMF<false, rbfield>(md_base, md_rhs);
    }
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::AddSourceRHS
//! \brief Subtract dt curl E from the right hand side B^n of the resistive solve, with E
//!        the (flux corrected) source EMF in the edge fluxes of md_rhs (SetSourceEMF)
TaskStatus AddSourceRHS(MeshData<Real> *md_rhs, const Real dt) {
  using parthenon::PDOpt;
  auto v = riot::MakePack<rbfield>(md_rhs, std::vector<int>{},
                                   std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  SubtractCurlDir<0>(md_rhs, v, dt);
  SubtractCurlDir<1>(md_rhs, v, dt);
  SubtractCurlDir<2>(md_rhs, v, dt);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
// Peltier and Ettingshausen heat fluxes
//
// The Peltier flux -chi k_B T_e beta . J of the electron conduction has the beta of the
// Seebeck and Nernst EMFs, -chi k_B beta . grad T_e (by the Onsager relations, the
// transpose at the reversed field, which is beta). The cross-field part of beta is
// beta_wedge bhat x, and chi k_B beta_wedge bhat = nu B, with nu the Nernst coefficient
// (SetNernstCellVelocity), so it adds the Ettingshausen flux -nu T_e B x J. The work of
// the symmetric part on the current and the heating of its flux cancel up to the Thomson
// heat; the cross-field parts produce no entropy, and their work and heating do not
// cancel.

//! Set p = chi k_B beta . J_c, with beta from FillResistivity and J_c the cell current of
//! the face field of md (CellCurrent), in the cells of md and one cell beyond. With
//! ettingshausen, p includes the cross-field part nu B_c x J_c, with nu of the start of
//! the resistive step and B_c the cell field of B^{n+1}.
template <bool ettingshausen>
void SetPeltierCellFlux(MeshData<Real> *md) {
  using bf = ffbulk::bfield;
  using bc = ccbulk::bfield;
  using beta_perp = ccbulk::thermoelectric_perp;
  using s = ccbulk::thermoelectric_aniso;
  using nu = ccbulk::nernst_coefficient;
  using p = ConductionVars::peltier;
  // nu is only registered, and the cell field only read, with the Nernst or
  // Ettingshausen effects
  auto v = riot::MakePack<bf, bc, beta_perp, s, nu, p>(md);
  if (v.GetNBlocks() == 0) return;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 1, v.GetNBlocks(), md, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          const Real j[3] = {CellCurrent<0, bf>(coords, cc, pv, c, d2, d3),
                             CellCurrent<1, bf>(coords, cc, pv, c, d3, d1),
                             CellCurrent<2, bf>(coords, cc, pv, c, d1, d2)};
          const Real s_j = pv(s(0), c) * j[0] + pv(s(1), c) * j[1] + pv(s(2), c) * j[2];
          for (int d = 0; d < 3; ++d) {
            pv(p(d), c) = pv(beta_perp(), c) * j[d] + pv(s(d), c) * s_j;
          }
          if constexpr (ettingshausen) {
            const Real nu_c = pv(nu(), c);
            for (int d = 0; d < 3; ++d) {
              const int e1 = (d + 1) % 3;
              const int e2 = (d + 2) % 3;
              pv(p(d), c) += nu_c * (pv(bc(e1), c) * j[e2] - pv(bc(e2), c) * j[e1]);
            }
          }
        });
      });
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::SetPeltierCellFlux
//! \brief Set p = chi k_B beta . J_c of the face field of md, with the Ettingshausen
//!        part if the package has it, so that the Peltier heat flux of the electron
//!        conduction is -T_e p
TaskStatus SetPeltierCellFlux(MeshData<Real> *md) {
  if (md->GetMeshPointer()
          ->packages.Get("generalized_ohm")
          ->Param<bool>("ettingshausen")) {
    SetPeltierCellFlux<true>(md);
  } else {
    SetPeltierCellFlux<false>(md);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
// Righi-Leduc heat flux
//
// The cross-field heat flux -kappa_wedge bhat x grad T_e of the braginskii conductivity
// is curl(T_e w) - T_e curl w with w = kappa_wedge bhat, so it has the divergence of the
// advective flux T_e u of u = -curl w, which carries heat along bhat x grad kappa_wedge.
// w on the edges is the volume weighted mean of the cells sharing them, corrected at
// fine-coarse boundaries like an EMF, so u on the faces, its discrete curl, has no
// discrete divergence on any level, and a uniform T_e is unchanged to round-off. T_e is
// that of the start of the step, upwinded, so the flux is explicit, stable for
// dt sum_f |u_f| A_f / (2 V rho c_ve) <= 1 (the timestep limit of the package), the
// outflow of the cell. The divergence-free part curl(T_e w) is left out, which changes
// the flux through the boundary of a non-periodic domain.

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::SetRighiLeducEdges
//! \brief The edge w of the cell righi_leduc of md in the edge fluxes of
//!        righi_leduc_velocity of md, to be corrected at fine-coarse boundaries
TaskStatus SetRighiLeducEdges(MeshData<Real> *md) {
  namespace cv = ConductionVars;
  CellToEdgeEMF<false, cv::righi_leduc, cv::righi_leduc_velocity>(md, md);
  return TaskStatus::complete;
}

namespace {
//! u = -(curl w)_d on the F_d faces, with w the edge fluxes of righi_leduc_velocity
template <int d, typename Pack_t>
void SetRighiLeducVelocityDir(MeshData<Real> *md, const Pack_t &v) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  constexpr TE te = FaceTE(d);
  using u_t = ConductionVars::righi_leduc_velocity;
  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, te, TE::NN);
  const auto dp = idx_space.GetDelta(Dir(p));
  const auto dq = idx_space.GetDelta(Dir(q));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto u = RiotLoop::make_var_view(idx_range, v, te, u_t());
        auto fv = RiotLoop::make_flux_pack_view(idx_range, v);
        RiotLoop::inner(idx_range, [&](const auto f) {
          u(f) = -DiscreteOperators::Curl<d, u_t>(coords, Index3(idx_range.GetKJI(f)), fv,
                                                  f, dp, dq);
        });
      });
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::SetRighiLeducVelocity
//! \brief righi_leduc_velocity u = -curl w on the faces of md, with w its edge fluxes
//!        (SetRighiLeducEdges)
TaskStatus SetRighiLeducVelocity(MeshData<Real> *md) {
  using parthenon::PDOpt;
  auto v = riot::MakePack<ConductionVars::righi_leduc_velocity>(
      md, std::vector<int>{}, std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  SetRighiLeducVelocityDir<0>(md, v);
  SetRighiLeducVelocityDir<1>(md, v);
  SetRighiLeducVelocityDir<2>(md, v);
  return TaskStatus::complete;
}

namespace {
//! sum |u_d| A_d over the two F_d faces of cell c of index ci, with dd the unit offset
//! along d
template <int d, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real RighiLeducOutflowDir(const Coords_t &coords,
                                                      const View_t &pv, const Index3 &c,
                                                      const Idx_t ci, const Off_t dd) {
  constexpr TE te = FaceTE(d);
  using u_t = ConductionVars::righi_leduc_velocity;
  return std::abs(pv(te, u_t(), ci)) * Measure<te>(coords, c) +
         std::abs(pv(te, u_t(), ci + dd)) * Measure<te>(coords, c + KJI(dd));
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  Real GeneralizedOhm::RighiLeducAdvectionTime
//! \brief min over the cells of 2 V rho c_ve / sum_f |u_f| A_f, with
//!        righi_leduc_velocity u (per unit time) and rho c_ve = diag_loc of md, the time
//!        in which the Righi-Leduc flux carries the heat of a cell out of it
Real RighiLeducAdvectionTime(MeshData<Real> *md) {
  namespace cv = ConductionVars;
  auto v = riot::MakePack<cv::righi_leduc_velocity, cv::diag_loc>(md);
  const int ndim = md->GetMeshPointer()->ndim;
  // The faces of the cells are of their own memory layout
  using rt =
      RiotUtils::ReductionType<Kokkos::Min<Real>, LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  return RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &ltime) {
          const Index3 c(idx_range.GetKJI(idx));
          Real outflow = RighiLeducOutflowDir<0>(coords, pv, c, idx, d1);
          if (ndim > 1) outflow += RighiLeducOutflowDir<1>(coords, pv, c, idx, d2);
          if (ndim > 2) outflow += RighiLeducOutflowDir<2>(coords, pv, c, idx, d3);
          const Real time =
              2.0 * Measure<TE::CC>(coords, c) * pv(cv::diag_loc(), idx) / outflow;
          ltime = std::min(ltime, outflow > 0.0 ? time : ltime);
        });
      });
}

//----------------------------------------------------------------------------------------
//! \fn  void GeneralizedOhm::SetNernstCellVelocity
//! \brief Set the Nernst velocity u_N = -nu (g - bhat (bhat . g)), with nu from
//!        FillResistivity, g the centred gradient of T_e of the Seebeck EMF and bhat the
//!        direction of the cell field (zero at B = 0), in the cells of md and nghost
//!        cells beyond
void SetNernstCellVelocity(MeshData<Real> *md, const int nghost) {
  using tele = ccbulk::electron_temperature;
  using nu = ccbulk::nernst_coefficient;
  using u = ccbulk::nernst_velocity;
  using bc = ccbulk::bfield;
  auto v = riot::MakePack<tele, nu, u, bc>(md);
  if (v.GetNBlocks() == 0) return;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, nghost, v.GetNBlocks(), md, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto t = RiotLoop::make_var_view(idx_range, v, tele());
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          const Real g[3] = {CellGradient<0>(coords, cc, t, c, d1),
                             CellGradient<1>(coords, cc, t, c, d2),
                             CellGradient<2>(coords, cc, t, c, d3)};
          const Real bh[3] = {pv(bc(0), c), pv(bc(1), c), pv(bc(2), c)};
          const Real bsq = SQR(bh[0]) + SQR(bh[1]) + SQR(bh[2]);
          // b_g = (bhat . g) / |B|, so that bhat (bhat . g) = B b_g
          const Real b_g =
              (bsq > 0.0) ? (bh[0] * g[0] + bh[1] * g[1] + bh[2] * g[2]) / bsq : 0.0;
          for (int d = 0; d < 3; ++d) {
            pv(u(d), c) = -pv(nu(), c) * (g[d] - bh[d] * b_g);
          }
        });
      });
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::CopyBToResistiveSolve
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
//! \fn  TaskID GeneralizedOhm::ResistiveEquation::Ax
//! \brief The ghosts of the restricted Deta_aniso on a multigrid level, which the
//!        anisotropic correction of Ax reads
parthenon::TaskID
ResistiveEquation::AddSetupTasks(parthenon::TaskList &tl, parthenon::TaskID dependence,
                                 std::shared_ptr<parthenon::MeshData<Real>> &md) {
  auto pmesh = md->GetMeshPointer();
  if (!pmesh->packages.Get("generalized_ohm")->Param<bool>("anisotropic")) {
    return dependence;
  }
  auto &md_w =
      pmesh->mesh_data.Add("resistivity_aniso", md, {ccbulk::Deta_aniso::name()});
  return parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::gmg_same>(
      dependence, tl, md_w, pmesh->multilevel);
}

//----------------------------------------------------------------------------------------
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
//! \fn  TaskStatus GeneralizedOhm::ResistiveEquation::SetDiagonal
TaskStatus ResistiveEquation::SetDiagonal(std::shared_ptr<MeshData<Real>> &md_mat,
                                          std::shared_ptr<MeshData<Real>> &md_diag) {
  auto *md = md_diag.get();
  auto v = riot::MakePack<rbfield>(md);
  auto veta = riot::MakePack<eebulk::Deta, ffbulk::Deta>(md_mat.get());
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  const Real dt =
      md->GetMeshPointer()->packages.Get("generalized_ohm")->Param<Real>("dt");
  if (AnisotropicGrid(md_mat.get())) {
    auto vw = riot::MakePack<ccbulk::Deta_aniso>(md_mat.get());
    SetResistiveDiagonalDir<0, true>(md, v, veta, vw, dt);
    SetResistiveDiagonalDir<1, true>(md, v, veta, vw, dt);
    SetResistiveDiagonalDir<2, true>(md, v, veta, vw, dt);
  } else {
    SetResistiveDiagonalDir<0, false>(md, v, veta, veta, dt);
    SetResistiveDiagonalDir<1, false>(md, v, veta, veta, dt);
    SetResistiveDiagonalDir<2, false>(md, v, veta, veta, dt);
  }
  return TaskStatus::complete;
}

} // namespace GeneralizedOhm
