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
#ifndef GENERALIZED_OHM_ELECTRON_CONDUCTION_EQUATION_HPP_
#define GENERALIZED_OHM_ELECTRON_CONDUCTION_EQUATION_HPP_
// This file was made in part with generative AI.
//
// The face heat fluxes of the electron conduction step and the linear operators of its
// iterations, with the face diffusion coefficient D = dt kappa and the heat capacity
// diag_loc of the iterate: the lagged-coefficient Jacobian, diag_loc delta - div(D grad
// delta), and the Newton Jacobian, which adds the derivative of D with respect to T_e,
// both with the anisotropic correction of the conductivity of a magnetized plasma. The
// correction is G^T W G, with G the cell gradient (CellGradient) and W the cell tensor
// Daniso, so it is symmetric and positive semi-definite.

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <type_traits>
#include <vector>

#include <bvals/comms/bvals_in_one.hpp>
#include <parthenon/package.hpp>

#include "riot_utils/discrete_operators.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace GeneralizedOhm {
namespace ConductionOperators {
using parthenon::IndexDomain;
using parthenon::MeshData;
using parthenon::Real;
using parthenon::TaskStatus;
using RiotUtils::DiscreteOperators::CellGradient;
using RiotUtils::DiscreteOperators::CellGradientAdjoint;
using RiotUtils::DiscreteOperators::Dir;
using RiotUtils::DiscreteOperators::FaceTE;
using RiotUtils::DiscreteOperators::Index3;
using RiotUtils::DiscreteOperators::KJI;
using RiotUtils::DiscreteOperators::Measure;
using RiotUtils::DiscreteOperators::NetFlux;
using RiotUtils::DiscreteOperators::Voigt;
using TE = parthenon::TopologicalElement;
using parthenon::X1DIR;
using parthenon::X2DIR;
using parthenon::X3DIR;

//! Component d of the cell flux W G v of the anisotropic correction in cell c, with W the
//! Daniso viewed by pv, v the cell field (called as v(ci)) and d1..d3 the unit offsets
template <int d, typename Coords_t, typename View_t, typename Var_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real AnisoCellFlux(const Coords_t &coords, const Index3 &c,
                                               const View_t &pv, const Var_t &v,
                                               const Idx_t ci, const Off_t d1,
                                               const Off_t d2, const Off_t d3) {
  namespace cv = ConductionVars;
  Real w = pv(cv::Daniso(Voigt(d, 0)), ci) * CellGradient<0>(coords, c, v, ci, d1);
  w += pv(cv::Daniso(Voigt(d, 1)), ci) * CellGradient<1>(coords, c, v, ci, d2);
  w += pv(cv::Daniso(Voigt(d, 2)), ci) * CellGradient<2>(coords, c, v, ci, d3);
  return w;
}

//! The correction flux G^T W G v on the F_d face f of cell c (see AnisoCellFlux), with
//! dd the unit offset along d
template <int d, typename Coords_t, typename View_t, typename Var_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real AnisoFaceFlux(const Coords_t &coords, const Index3 &c,
                                               const View_t &pv, const Var_t &v,
                                               const Idx_t f, const Off_t d1,
                                               const Off_t d2, const Off_t d3,
                                               const Off_t dd) {
  return CellGradientAdjoint<d>(
      coords, c, AnisoCellFlux<d>(coords, c, pv, v, f, d1, d2, d3),
      AnisoCellFlux<d>(coords, c - KJI(dd), pv, v, f - dd, d1, d2, d3), dd);
}

//----------------------------------------------------------------------------------------
//! \brief The fluxes of var_t on the F_d faces, in the fluxes of delta of vf: the
//!        isotropic -D (var_R - var_L) / dx between cells L and R, with
//!        - newton, -(dD/dT_L var_L + dD/dT_R var_R) (T_R - T_L) / dx, the linearization
//!          of D = (D_L + D_R) / 2, with dD/dT = dDcell_dT / 2 and T the T_e of vc,
//!        - anisotropic, the correction -G^T W G var (AnisoFaceFlux),
//!        - peltier, the Peltier heat flux dt q of the thermoelectric coupling, q = -T_e
//!        p
//!          with p = chi k_B beta . J (SetPeltierCellFlux, with the Ettingshausen part nu
//!          B x J if the package has it) of B^{n+1}, -dt G^T (T_e p), whose divergence is
//!          the adjoint of the cell gradient of the Seebeck EMF (SetCellEMF), and
//!        - righi_leduc, the Righi-Leduc heat flux T_e u, with the righi_leduc_velocity u
//!          and T_e = temperature_old of vrl of the cell upwind of the face.
//!        The coefficients and T_e are from vc. The Peltier and Righi-Leduc fluxes are
//!        explicit, not in the Jacobian. The Righi-Leduc velocity is a face field of its
//!        own memory layout, so with it this uses (k, j, i) coordinates.
template <int d, class var_t, bool newton, bool anisotropic, bool peltier,
          bool righi_leduc, typename PackC_t, typename PackV_t, typename PackF_t,
          typename PackRL_t>
void SetConductionFluxesDir(MeshData<Real> *md, const PackC_t &vc, const PackV_t &vv,
                            const PackF_t &vf, const PackRL_t &vrl, const Real dt) {
  namespace cv = ConductionVars;
  using tele = cell_variables::cell_averaged::bulk::electron_temperature;
  constexpr TE te = FaceTE(d);
  using lt = std::conditional_t<righi_leduc,
                                RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>,
                                RiotUtils::LoopType<LoopConstraint::NoGhost>>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vf.GetNBlocks(), md, te, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  const auto dd = idx_space.GetDelta(Dir(d));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const typename lt::idx_range_t &idx_range, const int b) {
        auto &coords = vf.GetCoordinates(b);
        auto pc = RiotLoop::make_pack_view(idx_range, vc);
        auto pv = RiotLoop::make_pack_view(idx_range, vv);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vf);
        // The pack of the Righi-Leduc flux is only viewed with it
        auto prl = [&]() {
          if constexpr (righi_leduc) {
            return RiotLoop::make_pack_view(idx_range, vrl);
          } else {
            return pc;
          }
        }();
        auto v = [&](const auto ci) -> Real { return pv(var_t(), ci); };
        RiotLoop::inner(idx_range, [&](const auto f) {
          const Index3 c(idx_range.GetKJI(f));
          const Real one_over_dx = 1.0 / coords.template Dxc<Dir(d)>(c.k, c.j, c.i);
          Real flux = -pc(te, cv::D(), f) * (v(f) - v(f - dd)) * one_over_dx;
          if constexpr (newton) {
            const Real grad = (pc(tele(), f) - pc(tele(), f - dd)) /
                              coords.template Dxc<Dir(d)>(c.k, c.j, c.i);
            flux -=
                0.5 * grad *
                (pc(cv::dDcell_dT(), f) * v(f) + pc(cv::dDcell_dT(), f - dd) * v(f - dd));
          }
          if constexpr (anisotropic) {
            flux -= AnisoFaceFlux<d>(coords, c, pc, v, f, d1, d2, d3, dd);
          }
          if constexpr (peltier) {
            flux -= dt * CellGradientAdjoint<d>(
                             coords, c, pc(tele(), f) * pc(cv::peltier(d), f),
                             pc(tele(), f - dd) * pc(cv::peltier(d), f - dd), dd);
          }
          if constexpr (righi_leduc) {
            const Real u = prl(te, cv::righi_leduc_velocity(), f);
            flux += u * (u > 0.0 ? prl(cv::temperature_old(), f - dd)
                                 : prl(cv::temperature_old(), f));
          }
          fv(te, cv::delta(), f) = flux;
        });
      });
}

//----------------------------------------------------------------------------------------
//! \brief The fluxes of var_t of md_var in the fluxes of delta of md_flux
//!        (SetConductionFluxesDir), with the coefficients and T_e of md_coef and the
//!        Righi-Leduc velocity and T_e^* of md_rl
template <class var_t, bool newton, bool anisotropic, bool peltier, bool righi_leduc>
TaskStatus SetConductionFluxes(MeshData<Real> *md_coef, MeshData<Real> *md_var,
                               MeshData<Real> *md_flux, MeshData<Real> *md_rl,
                               const Real dt) {
  using parthenon::PDOpt;
  namespace cv = ConductionVars;
  using tele = cell_variables::cell_averaged::bulk::electron_temperature;
  // The fields of the terms left out are not viewed, and need not be registered
  auto vc = riot::MakePack<tele, cv::D, cv::dDcell_dT, cv::Daniso, cv::peltier>(md_coef);
  auto vv = riot::MakePack<var_t>(md_var);
  auto vf = riot::MakePack<cv::delta>(md_flux, std::vector<int>{},
                                      std::set<PDOpt>{PDOpt::WithFluxes});
  auto vrl = riot::MakePack<cv::temperature_old, cv::righi_leduc_velocity>(md_rl);
  if (vf.GetNBlocks() == 0) return TaskStatus::complete;
  const int ndim = md_flux->GetMeshPointer()->ndim;
  SetConductionFluxesDir<0, var_t, newton, anisotropic, peltier, righi_leduc>(
      md_flux, vc, vv, vf, vrl, dt);
  if (ndim > 1) {
    SetConductionFluxesDir<1, var_t, newton, anisotropic, peltier, righi_leduc>(
        md_flux, vc, vv, vf, vrl, dt);
  }
  if (ndim > 2) {
    SetConductionFluxesDir<2, var_t, newton, anisotropic, peltier, righi_leduc>(
        md_flux, vc, vv, vf, vrl, dt);
  }
  return TaskStatus::complete;
}

using fluxes_t = TaskStatus (*)(MeshData<Real> *, MeshData<Real> *, MeshData<Real> *,
                                MeshData<Real> *, Real);

//! How the divergence of the fluxes enters delta of md_out (ConductionDivergence): added
//! to it, in place of it, or added to diag_loc times delta of the fluxes' container
enum class DivergenceInit { add, zero, local };

//----------------------------------------------------------------------------------------
//! \brief The divergence of the fluxes of delta of md_flux in delta of md_out, as set by
//!        init, with diag_loc from md_mat
template <DivergenceInit init>
TaskStatus ConductionDivergence(MeshData<Real> *md_mat, MeshData<Real> *md_flux,
                                MeshData<Real> *md_out) {
  using parthenon::PDOpt;
  namespace cv = ConductionVars;
  auto vm = riot::MakePack<cv::diag_loc>(md_mat);
  auto vf = riot::MakePack<cv::delta>(md_flux, std::vector<int>{},
                                      std::set<PDOpt>{PDOpt::WithFluxes});
  auto vo = riot::MakePack<cv::delta>(md_out);
  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vf.GetNBlocks(), md_flux, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vf.GetCoordinates(b);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, vf);
        auto out = RiotLoop::make_var_view(idx_range, vo, cv::delta());
        auto in = RiotLoop::make_var_view(idx_range, vf, cv::delta());
        auto diag = RiotLoop::make_var_view(idx_range, vm, cv::diag_loc());
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          const Real one_over_vol = 1.0 / Measure<TE::CC>(coords, cc);
          Real r;
          if constexpr (init == DivergenceInit::local) {
            r = diag(c) * in(c);
          } else if constexpr (init == DivergenceInit::zero) {
            r = 0.0;
          } else {
            r = out(c);
          }
          r += NetFlux<0, cv::delta>(coords, cc, fv, c, d1) * one_over_vol;
          r += NetFlux<1, cv::delta>(coords, cc, fv, c, d2) * one_over_vol;
          r += NetFlux<2, cv::delta>(coords, cc, fv, c, d3) * one_over_vol;
          out(c) = r;
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief The tasks of ConductionDivergence, after the flux corrections at fine-coarse
//!        boundaries, except on the two-level composite grids of the multigrid
//!        preconditioner
template <DivergenceInit init>
parthenon::TaskID AddConductionDivergence(parthenon::TaskList &tl,
                                          parthenon::TaskID depends_on,
                                          std::shared_ptr<MeshData<Real>> &md_mat,
                                          std::shared_ptr<MeshData<Real>> &md_flux,
                                          std::shared_ptr<MeshData<Real>> &md_out) {
  auto flux = depends_on;
  if (md_flux->grid.type() != parthenon::GridType::two_level_composite) {
    auto start = tl.AddTask(flux, parthenon::StartReceiveFluxCorrections, md_flux);
    auto send = tl.AddTask(flux, parthenon::LoadAndSendFluxCorrections, md_flux);
    auto recv = tl.AddTask(start, parthenon::ReceiveFluxCorrections, md_flux);
    // After both sides, so the next fluxes do not overwrite those still being sent
    flux = tl.AddTask(send | recv, parthenon::SetFluxCorrections, md_flux);
  }
  return tl.AddTask(flux, ConductionDivergence<init>, md_mat.get(), md_flux.get(),
                    md_out.get());
}

//! sum A D / dx over the two F_d faces of cell c, with the face D viewed by pv
template <int d, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceDiffusionSum(const Coords_t &coords, const Index3 &c,
                                                  const View_t &pv, const Idx_t ci,
                                                  const Off_t dd) {
  constexpr TE te = FaceTE(d);
  constexpr auto dir = Dir(d);
  const Index3 ch = c + KJI(dd);
  return pv(te, ConductionVars::D(), ci) * Measure<te>(coords, c) /
             coords.template Dxc<dir>(c.k, c.j, c.i) +
         pv(te, ConductionVars::D(), ci + dd) * Measure<te>(coords, ch) /
             coords.template Dxc<dir>(ch.k, ch.j, ch.i);
}

//----------------------------------------------------------------------------------------
//! \brief The Jacobi diagonal in delta of md_diag, diag_loc + sum_f A D / (V dx), exact
//!        for a uniform grid without flux corrections. With anisotropic, it adds the
//!        diagonal (sum_d sqrt(W_dd) / dx_d)^2 / 2 of the correction, W = Daniso of
//!        md_mat. Its symbol on a uniform grid, (sum_d a_d sin(theta_d) / dx_d)^2 for W =
//!        a a^T, is at most twice this, as that of the isotropic operator is at most
//!        twice its diagonal, so the Jacobi smoother stays stable for any direction of
//!        bhat. Along a grid direction it is the exact diagonal W_dd / (2 dx^2) for
//!        uniform W.
template <bool anisotropic>
void SetConductionDiagonal(MeshData<Real> *md_mat, MeshData<Real> *md_diag) {
  namespace cv = ConductionVars;
  const int ndim = md_mat->GetMeshPointer()->ndim;
  auto vm = riot::MakePack<cv::D, cv::diag_loc, cv::Daniso>(md_mat);
  auto vd = riot::MakePack<cv::delta>(md_diag);
  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, vd.GetNBlocks(), md_diag, TE::CC);
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = vd.GetCoordinates(b);
        auto pm = RiotLoop::make_pack_view(idx_range, vm);
        auto out = RiotLoop::make_var_view(idx_range, vd, cv::delta());
        RiotLoop::inner(idx_range, [&](const auto c) {
          const Index3 cc(idx_range.GetKJI(c));
          const Real vol = Measure<TE::CC>(coords, cc);
          // The faces of collapsed directions are left out
          Real diag_elem = FaceDiffusionSum<0>(coords, cc, pm, c, d1) / vol;
          diag_elem += (ndim > 1) * FaceDiffusionSum<1>(coords, cc, pm, c, d2) / vol;
          diag_elem += (ndim > 2) * FaceDiffusionSum<2>(coords, cc, pm, c, d3) / vol;
          Real r = pm(cv::diag_loc(), c) + diag_elem;
          if constexpr (anisotropic) {
            Real sum = 0.0;
            for (int d = 0; d < ndim; ++d) {
              const Index3 ch = cc + Index3(d == 2, d == 1, d == 0);
              const Real inv_dx = 0.5 * (1.0 / coords.Dxc(d + 1, cc.k, cc.j, cc.i) +
                                         1.0 / coords.Dxc(d + 1, ch.k, ch.j, ch.i));
              sum += std::sqrt(std::max(pm(cv::Daniso(Voigt(d, d)), c), 0.0)) * inv_dx;
            }
            r += 0.5 * sum * sum;
          }
          out(c) = r;
        });
      });
}
} // namespace ConductionOperators

//! Whether grid is a level of the multigrid preconditioner rather than the leaf grid of
//! the outer solver. The leaf grid is a multigrid level as well with base block
//! coarsenings, whose coarser leaf levels are levels of the preconditioner, so this tests
//! for the leaf grid by its grid type and its block coarsenings.
inline bool IsPreconditionerGrid(const parthenon::GridIdentifier &grid) {
  return grid.type() == parthenon::GridType::two_level_composite ||
         grid.block_coarsenings() > 0;
}

//! The electron conduction Jacobian, diag_loc delta + div(-D grad delta), with the
//! anisotropic correction of the conductivity (anisotropic) on every grid, with the
//! restricted W on the multigrid levels, and on the leaf grid of the outer solver the
//! derivative of the face diffusion coefficients with respect to the electron
//! temperature (newton), which makes it non-symmetric. The multigrid levels whose blocks
//! are a single cell wide leave out the correction, since its cell flux reads two ghost
//! layers.
template <bool newton, bool anisotropic>
class ConductionOperator {
 public:
  using IndependentVars = parthenon::TypeList<ConductionVars::delta>;

  parthenon::TaskID Ax(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
    namespace co = ConductionOperators;
    using delta = ConductionVars::delta;
    const bool leaf = !IsPreconditionerGrid(md_mat->grid);
    const bool n = newton && leaf;
    const bool a = anisotropic && (leaf || RiotUtils::HasTwoGhostLayers(md_mat.get()));
    co::fluxes_t fluxes = co::SetConductionFluxes<delta, false, false, false, false>;
    if (n && a) {
      fluxes = co::SetConductionFluxes<delta, newton, anisotropic, false, false>;
    } else if (n) {
      fluxes = co::SetConductionFluxes<delta, newton, false, false, false>;
    } else if (a) {
      fluxes = co::SetConductionFluxes<delta, false, anisotropic, false, false>;
    }
    auto flux = tl.AddTask(depends_on, fluxes, md_mat.get(), md_in.get(), md_in.get(),
                           md_in.get(), Real(0.0));
    return co::AddConductionDivergence<co::DivergenceInit::local>(tl, flux, md_mat, md_in,
                                                                  md_out);
  }

  parthenon::TaskStatus SetDiagonal(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> &md_diag) {
    namespace co = ConductionOperators;
    if constexpr (anisotropic) {
      if (RiotUtils::HasTwoGhostLayers(md_mat.get())) {
        co::SetConductionDiagonal<true>(md_mat.get(), md_diag.get());
        return parthenon::TaskStatus::complete;
      }
    }
    co::SetConductionDiagonal<false>(md_mat.get(), md_diag.get());
    return parthenon::TaskStatus::complete;
  }

  //! The multigrid setup of each level: the ghosts of the restricted W, which the
  //! correction reads
  parthenon::TaskID AddSetupTasks(parthenon::TaskList &tl, parthenon::TaskID dependence,
                                  std::shared_ptr<parthenon::MeshData<Real>> &md) {
    if constexpr (anisotropic) {
      auto pmesh = md->GetMeshPointer();
      auto &md_w =
          pmesh->mesh_data.Add("conduction_aniso", md, {ConductionVars::Daniso::name()});
      return parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::gmg_same>(
          dependence, tl, md_w, pmesh->multilevel);
    }
    return dependence;
  }
};

//! The lagged-coefficient Jacobian of the electron conduction residual
using ConductionEquation = ConductionOperator<false, false>;

} // namespace GeneralizedOhm

#endif // GENERALIZED_OHM_ELECTRON_CONDUCTION_EQUATION_HPP_
