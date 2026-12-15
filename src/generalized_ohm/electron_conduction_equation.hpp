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
// adds the derivative of D with respect to T_e.

#include <algorithm>
#include <limits>
#include <memory>

#include <parthenon/package.hpp>

#include "ionization/conduction_equation.hpp"
#include "riot_utils/riot_loops.hpp"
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

//! The lagged-coefficient Jacobian of the electron conduction residual
using ConductionEquation =
    Ionization::LinearizedDiffusionEquation<ConductionVars::delta, ConductionVars::D,
                                            ConductionVars::diag_loc>;

//! The Newton Jacobian of the electron conduction residual: the lagged-coefficient
//! operator plus, on the leaf grid of the outer solver, the derivative of the face
//! diffusion coefficients with respect to the electron temperature (AddNewtonFluxes),
//! which makes it non-symmetric. The multigrid preconditioner, whose levels hold only the
//! restricted D, keeps the lagged-coefficient operator.
class NewtonConductionEquation : public ConductionEquation {
 public:
  parthenon::TaskID Ax(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
    namespace cv = ConductionVars;
    if (md_mat->grid.IsMultigrid()) {
      return ConductionEquation::Ax(tl, depends_on, md_mat, md_in, md_out);
    }
    auto diag =
        tl.AddTask(depends_on, Ionization::CalculateLocalLinear<cv::delta, cv::diag_loc>,
                   md_mat, md_in, md_out);
    auto flux = tl.AddTask(depends_on, Ionization::CalculateFluxes<cv::delta, cv::D>,
                           md_mat, md_in);
    auto newton = tl.AddTask(flux, AddNewtonFluxes<cv::delta>, md_mat, md_in);
    return Ionization::AddFluxContribution<cv::delta>(tl, diag | newton, md_in, md_out);
  }
};

} // namespace GeneralizedOhm

#endif // GENERALIZED_OHM_ELECTRON_CONDUCTION_EQUATION_HPP_
