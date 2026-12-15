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
// Linear operators of the iterations of the electron conduction step, with the face
// diffusion coefficient D = dt kappa and the heat capacity diag_loc of the iterate: the
// lagged-coefficient Jacobian, diag_loc delta - div(D grad delta), which is the
// linearized diffusion operator of the ionization package, and the Newton Jacobian, which
// adds the derivative of D with respect to T_e, and the anisotropic correction of the
// conductivity of a magnetized plasma.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include <parthenon/package.hpp>

#include "ionization/conduction_equation.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace GeneralizedOhm {

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskStatus AddNewtonFluxes
//! \brief Add the linearization of the face diffusion coefficients to the fluxes of md,
//!        -phi (dD/dT_L var_L + dD/dT_R var_R) (T_R - T_L) / dx, with D = (D_L + D_R) / 2
//!        on the face of cells L and R from the cell coefficients Dcell, dD/dT =
//!        dDcell_dT / 2 and T the electron temperature of md_mat. phi, the face
//!        coefficient D over (D_L + D_R) / 2 (1 but for the flux limiter), is lagged.
template <class var_t>
inline parthenon::TaskStatus
AddNewtonFluxes(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                std::shared_ptr<parthenon::MeshData<Real>> &md) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;
  namespace cv = ConductionVars;
  using temp_t = cell_variables::cell_averaged::bulk::electron_temperature;

  const int ndim = md->GetMeshPointer()->ndim;

  static auto desc =
      parthenon::MakePackDescriptor<var_t>(md.get(), {}, {PDOpt::WithFluxes});
  static auto desc_mat =
      parthenon::MakePackDescriptor<temp_t, cv::Dcell, cv::dDcell_dT, cv::D>(
          md_mat.get());
  auto pack = desc.GetPack(md.get());
  auto pack_mat = desc_mat.GetPack(md_mat.get());

  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    const int ioff = dim == 0;
    const int joff = dim == 1;
    const int koff = dim == 2;
    const int dir = dim + 1;
    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    auto idx_space =
        lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(), md.get(), te);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = pack.GetCoordinates(b);
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            const Real grad = (pack_mat(b, temp_t(), k, j, i) -
                               pack_mat(b, temp_t(), k - koff, j - joff, i - ioff)) /
                              coords.Dxc(dim + 1, k, j, i);
            const Real d_mean =
                0.5 * (pack_mat(b, cv::Dcell(), k, j, i) +
                       pack_mat(b, cv::Dcell(), k - koff, j - joff, i - ioff));
            // D = 0 where the conductivities of both cells vanish
            const Real phi = pack_mat(b, te, cv::D(), k, j, i) /
                             std::max(d_mean, std::numeric_limits<Real>::min());
            pack.flux(b, dir, var_t(), k, j, i) -=
                0.5 * phi * grad *
                (pack_mat(b, cv::dDcell_dT(), k, j, i) * pack(b, var_t(), k, j, i) +
                 pack_mat(b, cv::dDcell_dT(), k - koff, j - joff, i - ioff) *
                     pack(b, var_t(), k - koff, j - joff, i - ioff));
          });
        });
  }
  return TaskStatus::complete;
}

//! Index of the component (a, b) of a symmetric tensor stored as (xx, yy, zz, yz, zx, xy)
KOKKOS_FORCEINLINE_FUNCTION constexpr int Voigt(const int a, const int b) {
  return (a == b) ? a : 6 - a - b;
}

//----------------------------------------------------------------------------------------
//! \fn  void SetAnisoCellFlux
//! \brief The cell flux w = W grad var of the anisotropic correction of the
//!        conductivity, W = dt (kappa_par - kappa_perp) bhat bhat the Daniso of md_coef,
//!        in aniso_flux of md_coef, in the cells of md_in and one cell beyond, which the
//!        faces of the interior need. grad var is the mean of the one-sided differences
//!        of var of md_in across the two faces of the cell in each direction.
template <class var_t>
inline void SetAnisoCellFlux(parthenon::MeshData<Real> *md_in,
                             parthenon::MeshData<Real> *md_coef) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;
  namespace cv = ConductionVars;
  const int ndim = md_in->GetMeshPointer()->ndim;

  static auto desc = parthenon::MakePackDescriptor<var_t>(md_in);
  static auto desc_coef =
      parthenon::MakePackDescriptor<cv::Daniso, cv::aniso_flux>(md_coef);
  auto pack = desc.GetPack(md_in);
  auto pack_coef = desc_coef.GetPack(md_coef);

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 1, pack.GetNBlocks(), md_in, TE::CC);
  // The gradient reaches both neighbors in each direction, so this uses (k, j, i)
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto &coords = pack.GetCoordinates(b);
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real vc = pack(b, var_t(), k, j, i);
          Real grad[3] = {0.0, 0.0, 0.0};
          for (int t = 0; t < ndim; ++t) {
            const int io = t == 0;
            const int jo = t == 1;
            const int ko = t == 2;
            grad[t] = 0.5 * ((pack(b, var_t(), k + ko, j + jo, i + io) - vc) /
                                 coords.Dxc(t + 1, k + ko, j + jo, i + io) +
                             (vc - pack(b, var_t(), k - ko, j - jo, i - io)) /
                                 coords.Dxc(t + 1, k, j, i));
          }
          for (int d = 0; d < 3; ++d) {
            Real w = 0.0;
            for (int t = 0; t < ndim; ++t) {
              w += pack_coef(b, cv::Daniso(Voigt(d, t)), k, j, i) * grad[t];
            }
            pack_coef(b, cv::aniso_flux(d), k, j, i) = w;
          }
        });
      });
}

//! The correction flux (V_L w_L + V_R w_R) / (2 A dx) of the face (k, j, i) normal to
//! dim, with w the normal component of aniso_flux of pack, of cells L and R at the low
//! and high side (see AddAnisoFluxes). It vanishes where the face area does, as on the
//! axis.
template <class Coords_t, class Pack_t>
KOKKOS_FORCEINLINE_FUNCTION Real AnisoFaceFlux(const Coords_t &coords, const Pack_t &pack,
                                               const int b, const int dim, const int k,
                                               const int j, const int i, const int koff,
                                               const int joff, const int ioff) {
  namespace cv = ConductionVars;
  const Real area = coords.FaceArea(dim + 1, k, j, i);
  const Real sum = coords.CellVolume(k, j, i) * pack(b, cv::aniso_flux(dim), k, j, i) +
                   coords.CellVolume(k - koff, j - joff, i - ioff) *
                       pack(b, cv::aniso_flux(dim), k - koff, j - joff, i - ioff);
  return (area > 0.0) ? 0.5 * sum / (area * coords.Dxc(dim + 1, k, j, i)) : 0.0;
}

//----------------------------------------------------------------------------------------
//! \fn  void AddAnisoFluxes
//! \brief Add the anisotropic correction to the fluxes of var_t of md_out, -phi (V_L w_L
//!        + V_R w_R) / (2 A dx) on the face of area A between cells L and R of volumes V
//!        and centers dx apart, with w the normal component of aniso_flux of md_coef
//!        (SetAnisoCellFlux). The divergence of these fluxes is the adjoint of the cell
//!        gradient of SetAnisoCellFlux, so without the flux limiter (phi = 1) the
//!        correction operator is symmetric and positive semi-definite. With limited,
//!        phi is the face coefficient D of md_coef over (Dcell_L + Dcell_R) / 2, else
//!        phi = 1, as on the multigrid levels, which do not hold Dcell.
template <class var_t, bool limited = true>
inline void AddAnisoFluxes(parthenon::MeshData<Real> *md_coef,
                           parthenon::MeshData<Real> *md_out) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;
  namespace cv = ConductionVars;
  const int ndim = md_out->GetMeshPointer()->ndim;

  static auto desc =
      parthenon::MakePackDescriptor<var_t>(md_out, {}, {PDOpt::WithFluxes});
  static auto desc_coef = [&]() {
    if constexpr (limited) {
      return parthenon::MakePackDescriptor<cv::aniso_flux, cv::Dcell, cv::D>(md_coef);
    } else {
      return parthenon::MakePackDescriptor<cv::aniso_flux>(md_coef);
    }
  }();
  auto pack = desc.GetPack(md_out);
  auto pack_coef = desc_coef.GetPack(md_coef);

  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    const int ioff = dim == 0;
    const int joff = dim == 1;
    const int koff = dim == 2;
    const int dir = dim + 1;
    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    auto idx_space =
        lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(), md_out, te);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = pack.GetCoordinates(b);
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            Real phi = 1.0;
            if constexpr (limited) {
              const Real d_mean =
                  0.5 * (pack_coef(b, cv::Dcell(), k, j, i) +
                         pack_coef(b, cv::Dcell(), k - koff, j - joff, i - ioff));
              // D = 0 where the conductivities of both cells vanish
              phi = pack_coef(b, te, cv::D(), k, j, i) /
                    std::max(d_mean, std::numeric_limits<Real>::min());
            }
            pack.flux(b, dir, var_t(), k, j, i) -=
                phi * AnisoFaceFlux(coords, pack_coef, b, dim, k, j, i, koff, joff, ioff);
          });
        });
  }
}

//! The lagged-coefficient Jacobian of the electron conduction residual
using ConductionEquation =
    Ionization::LinearizedDiffusionEquation<ConductionVars::delta, ConductionVars::D,
                                            ConductionVars::diag_loc>;

//----------------------------------------------------------------------------------------
//! \fn  void AddAnisoDiagonal
//! \brief Add to var_t of md_diag the Jacobi diagonal (sum_d sqrt(W_dd) / dx_d)^2 / 2 of
//!        the anisotropic correction, W = Daniso of md_mat. Its symbol on a uniform grid,
//!        (sum_d a_d sin(theta_d) / dx_d)^2 for W = a a^T, is at most twice this, as
//!        that of the isotropic operator is at most twice its diagonal, so the Jacobi
//!        smoother stays stable for any direction of bhat. Along a grid direction it is
//!        the exact diagonal W_dd / (2 dx^2) for uniform W.
template <class var_t>
inline void AddAnisoDiagonal(parthenon::MeshData<Real> *md_mat,
                             parthenon::MeshData<Real> *md_diag) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;
  namespace cv = ConductionVars;
  const int ndim = md_mat->GetMeshPointer()->ndim;

  static auto desc = parthenon::MakePackDescriptor<var_t>(md_diag);
  static auto desc_mat = parthenon::MakePackDescriptor<cv::Daniso>(md_mat);
  auto pack = desc.GetPack(md_diag);
  auto pack_mat = desc_mat.GetPack(md_mat);

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(), md_diag, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto &coords = pack.GetCoordinates(b);
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          Real sum = 0.0;
          for (int d = 0; d < ndim; ++d) {
            const int io = d == 0;
            const int jo = d == 1;
            const int ko = d == 2;
            const Real inv_dx = 0.5 * (1.0 / coords.Dxc(d + 1, k, j, i) +
                                       1.0 / coords.Dxc(d + 1, k + ko, j + jo, i + io));
            sum +=
                std::sqrt(std::max(pack_mat(b, cv::Daniso(Voigt(d, d)), k, j, i), 0.0)) *
                inv_dx;
          }
          pack(b, var_t(), k, j, i) += 0.5 * sum * sum;
        });
      });
}

//! Whether grid is a level of the multigrid preconditioner rather than the leaf grid of
//! the outer solver. The leaf grid is a multigrid level as well with base block
//! coarsenings, whose coarser leaf levels are levels of the preconditioner, so this tests
//! for the leaf grid by its grid type and its block coarsenings.
inline bool IsPreconditionerGrid(const parthenon::GridIdentifier &grid) {
  return grid.type() == parthenon::GridType::two_level_composite ||
         grid.block_coarsenings() > 0;
}

//! The lagged-coefficient Jacobian of the electron conduction residual
using ConductionEquation =
    Ionization::LinearizedDiffusionEquation<ConductionVars::delta, ConductionVars::D,
                                            ConductionVars::diag_loc>;

//! The electron conduction Jacobian with the anisotropic correction of the conductivity
//! (anisotropic, AddAnisoFluxes) on every grid, with the restricted W on the multigrid
//! levels, and on the leaf grid of the outer solver the derivative of the face diffusion
//! coefficients with respect to the electron temperature (newton, AddNewtonFluxes),
//! which makes it non-symmetric. The multigrid levels leave out the flux limiter of the
//! correction, and those whose blocks are a single cell wide the correction, since its
//! cell flux reads two ghost layers.
template <bool newton, bool anisotropic>
class ConductionOperator : public ConductionEquation {
 public:
  parthenon::TaskID Ax(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
    namespace cv = ConductionVars;
    const bool leaf = !IsPreconditionerGrid(md_mat->grid);
    auto diag =
        tl.AddTask(depends_on, Ionization::CalculateLocalLinear<cv::delta, cv::diag_loc>,
                   md_mat, md_in, md_out);
    auto flux = tl.AddTask(depends_on, Ionization::CalculateFluxes<cv::delta, cv::D>,
                           md_mat, md_in);
    if constexpr (newton) {
      if (leaf) flux = tl.AddTask(flux, AddNewtonFluxes<cv::delta>, md_mat, md_in);
    }
    if constexpr (anisotropic) {
      if (leaf) {
        flux = tl.AddTask(flux, AddAnisoOperatorFluxes<true>, md_mat.get(), md_in.get());
      } else if (RiotUtils::HasTwoGhostLayers(md_mat.get())) {
        flux = tl.AddTask(flux, AddAnisoOperatorFluxes<false>, md_mat.get(), md_in.get());
      }
    }
    return Ionization::AddFluxContribution<cv::delta>(tl, diag | flux, md_in, md_out);
  }

  parthenon::TaskStatus SetDiagonal(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> &md_diag) {
    ConductionEquation::SetDiagonal(md_mat, md_diag);
    if constexpr (anisotropic) {
      if (RiotUtils::HasTwoGhostLayers(md_mat.get())) {
        AddAnisoDiagonal<ConductionVars::delta>(md_mat.get(), md_diag.get());
      }
    }
    return parthenon::TaskStatus::complete;
  }

 private:
  //! The correction fluxes of delta of md_in, with the flux limiter if limited
  template <bool limited>
  static parthenon::TaskStatus AddAnisoOperatorFluxes(parthenon::MeshData<Real> *md_mat,
                                                      parthenon::MeshData<Real> *md_in) {
    SetAnisoCellFlux<ConductionVars::delta>(md_in, md_mat);
    AddAnisoFluxes<ConductionVars::delta, limited>(md_mat, md_in);
    return parthenon::TaskStatus::complete;
  }
};

} // namespace GeneralizedOhm

#endif // GENERALIZED_OHM_ELECTRON_CONDUCTION_EQUATION_HPP_
