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
#ifndef IONIZATION_CONDUCTION_EQUATION_HPP_
#define IONIZATION_CONDUCTION_EQUATION_HPP_
// This file was made in part with generative AI.

#include <parthenon/package.hpp>
#include <singularity-eos/eos/eos.hpp>
#include <utils/constants.hpp>

#include "microphysics/eos_riot.hpp"
#include "microphysics/pte_closure.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Ionization {
//----------------------------------------------------------------------------------------
//! \brief Apply the conductivity-aware Jacobian flux
//!
//! For F = -D(T) grad(T), the linearized face flux is
//!   dF = -D grad(dT) - 0.5 (D'_R dT_R + D'_L dT_L) grad(T).
//! Dresponse_high/low store the two coefficients multiplying dT_R/dT_L.
template <class var_t, class D_t, class response_low_t, class response_high_t>
inline parthenon::TaskStatus
CalculateLinearizedConductionFluxes(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> &md) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;

  const int ndim = md->GetMeshPointer()->ndim;
  static auto desc =
      parthenon::MakePackDescriptor<var_t>(md.get(), {}, {PDOpt::WithFluxes});
  static auto desc_mat =
      parthenon::MakePackDescriptor<D_t, response_low_t, response_high_t>(md_mat.get());
  auto pack = desc.GetPack(md.get());
  auto pack_mat = desc_mat.GetPack(md_mat.get());

  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    const int dir = dim + 1;
    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    auto idx_space =
        lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(), md.get(), te);
    const auto dd = idx_space.GetDelta(static_cast<parthenon::CoordinateDirection>(dir));
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = pack.GetCoordinates(b);
          auto fv = RiotLoop::make_flux_pack_view(idx_range, pack, dir);
          auto var = RiotLoop::make_var_view(idx_range, pack, var_t());
          auto Dface = RiotLoop::make_var_view(idx_range, pack_mat, te, D_t());
          auto resp_low =
              RiotLoop::make_var_view(idx_range, pack_mat, te, response_low_t());
          auto resp_high =
              RiotLoop::make_var_view(idx_range, pack_mat, te, response_high_t());
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real correction_high = var(kji);
            const Real correction_low = var(kji - dd);
            fv(var_t(), kji) = -Dface(kji) * (correction_high - correction_low) /
                                   coords.Dxc(dir, k, j, i) -
                               resp_high(kji) * correction_high -
                               resp_low(kji) * correction_low;
          });
        });
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskStatus CalculateLocalLinear
//! \brief Local (EOS heat-capacity) part of the linearized operator:
//! out = diag_loc * in, where diag_loc = sum_m f_m rho_m c_v,m (see SetLocal).
template <class var_t, class diag_loc_t>
inline parthenon::TaskStatus
CalculateLocalLinear(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                     std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                     std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;

  static auto desc_mat = parthenon::MakePackDescriptor<diag_loc_t>(md_mat.get());
  static auto desc = parthenon::MakePackDescriptor<var_t>(md_in.get());
  auto pack_mat = desc_mat.GetPack(md_mat.get());
  auto pack_in = desc.GetPack(md_in.get());
  auto pack_out = desc.GetPack(md_out.get());

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack_in.GetNBlocks(),
                                     md_in.get(), TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pmat = RiotLoop::make_pack_view(idx_range, pack_mat);
        auto pin = RiotLoop::make_pack_view(idx_range, pack_in);
        auto pout = RiotLoop::make_pack_view(idx_range, pack_out);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pout(var_t(), kji) = pmat(diag_loc_t(), kji) * pin(var_t(), kji);
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskStatus FluxMultiplyMatrix
//! \brief Calculate A in_t = out_t (in the region covered by md_in) for a given set of
//! fluxes calculated with in_t (which have possibly been corrected at coarse fine
//! boundaries)
template <class var_t>
inline parthenon::TaskStatus
FluxMultiplyMatrix(std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                   std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
  using namespace parthenon;
  const int ndim = md_in->GetMeshPointer()->ndim;

  static auto desc =
      parthenon::MakePackDescriptor<var_t>(md_in.get(), {}, {PDOpt::WithFluxes});
  auto pack_in = desc.GetPack(md_in.get());
  auto pack_out = desc.GetPack(md_out.get());

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  using TE = parthenon::TopologicalElement;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack_in.GetNBlocks(),
                                     md_in.get(), TE::CC);
  // The flux arrays of collapsed directions are not allocated, so only the active
  // directions are touched.
  const auto d1 = idx_space.GetDelta(X1DIR);
  const auto d2 = idx_space.GetDelta(X2DIR);
  const auto d3 = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto &coords = pack_in.GetCoordinates(b);
        auto fv = RiotLoop::make_flux_pack_view(idx_range, pack_in);
        auto out = RiotLoop::make_var_view(idx_range, pack_out, var_t());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          const Real one_over_vol = 1.0 / coords.CellVolume(k, j, i);
          out(kji) +=
              (coords.template FaceArea<X1DIR>(k + d1.dk, j + d1.dj, i + d1.di) *
                   fv(TE::F1, var_t(), kji + d1) -
               coords.template FaceArea<X1DIR>(k, j, i) * fv(TE::F1, var_t(), kji)) *
              one_over_vol;
          if (ndim > 1) {
            out(kji) +=
                (coords.template FaceArea<X2DIR>(k + d2.dk, j + d2.dj, i + d2.di) *
                     fv(TE::F2, var_t(), kji + d2) -
                 coords.template FaceArea<X2DIR>(k, j, i) * fv(TE::F2, var_t(), kji)) *
                one_over_vol;
          }
          if (ndim > 2) {
            out(kji) +=
                (coords.template FaceArea<X3DIR>(k + d3.dk, j + d3.dj, i + d3.di) *
                     fv(TE::F3, var_t(), kji + d3) -
                 coords.template FaceArea<X3DIR>(k, j, i) * fv(TE::F3, var_t(), kji)) *
                one_over_vol;
          }
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskID AddFluxContribution
//! \brief Exchange coarse/fine flux corrections for the face fluxes of md_in, then add
//! their divergence to md_out (FluxMultiplyMatrix). The exchange replaces the coarse-side
//! flux at refinement boundaries by the restricted fine fluxes, which makes the update
//! conservative across levels.
template <class var_t>
inline parthenon::TaskID
AddFluxContribution(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                    std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                    std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
  auto flux_res = depends_on;
  if (!(md_in->grid.type() == parthenon::GridType::two_level_composite)) {
    auto start_flxcor =
        tl.AddTask(flux_res, parthenon::StartReceiveFluxCorrections, md_in);
    auto send_flxcor = tl.AddTask(flux_res, parthenon::LoadAndSendFluxCorrections, md_in);
    auto recv_flxcor = tl.AddTask(start_flxcor, parthenon::ReceiveFluxCorrections, md_in);
    // Do not allow a subsequent matrix application to overwrite the face fluxes until
    // both sides of the correction exchange have finished using their buffers.
    flux_res =
        tl.AddTask(recv_flxcor | send_flxcor, parthenon::SetFluxCorrections, md_in);
  }
  return tl.AddTask(flux_res, FluxMultiplyMatrix<var_t>, md_in, md_out);
}

//----------------------------------------------------------------------------------------
//! \brief Contribution of the two faces of a cell along direction DIR to the diagonal of
//! the linearized conduction operator (before division by the cell volume): the diffusive
//! part D A / dx at each face plus the exact cell-diagonal part of the response
//! -0.5 (D'_R dT_R + D'_L dT_L) grad(T). The full nonsymmetric response remains in Ax;
//! including its diagonal improves the multigrid/Jacobi preconditioner when the
//! conductivity is strongly nonlinear. d is the unit offset to the high-side face.
template <parthenon::CoordinateDirection DIR, parthenon::TopologicalElement te,
          typename Coords, typename PackView, typename Idx, typename Off>
KOKKOS_FORCEINLINE_FUNCTION Real FaceDiagonalContribution(const Coords &coords,
                                                          const PackView &pm,
                                                          const Idx kji, const Off d,
                                                          const int k, const int j,
                                                          const int i) {
  const int kh = k + d.dk;
  const int jh = j + d.dj;
  const int ih = i + d.di;
  const Real area_low = coords.template FaceArea<DIR>(k, j, i);
  const Real area_high = coords.template FaceArea<DIR>(kh, jh, ih);
  return pm(te, D(), kji) * area_low / coords.template Dxc<DIR>(k, j, i) +
         pm(te, D(), kji + d) * area_high / coords.template Dxc<DIR>(kh, jh, ih) +
         pm(te, Dresponse_high(), kji) * area_low -
         pm(te, Dresponse_low(), kji + d) * area_high;
}

template <class var_t>
class LinearizedDiffusionEquation {
 public:
  using IndependentVars = parthenon::TypeList<var_t>;

  // Add tasks to calculate the result of the matrix A (which is implicitly defined by
  // this class) being applied to md_in and stored in md_out
  parthenon::TaskID Ax(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
    auto diag = tl.AddTask(depends_on, CalculateLocalLinear<var_t, diag_loc>, md_mat,
                           md_in, md_out);
    auto flux = tl.AddTask(
        depends_on,
        CalculateLinearizedConductionFluxes<var_t, D, Dresponse_low, Dresponse_high>,
        md_mat, md_in);
    // At refinement boundaries delta's fine ghost cells hold the coarse value
    // (piecewise-constant prolongation) and the flux uses the fine-grid spacing, as the
    // residual does with its (linearly prolongated) temperature ghosts. This drops the
    // slope term of the exact linearization there, but keeps the operator monotone; a
    // rescale to the coarse-centroid distance, or linear prolongation of delta, made the
    // Newton iteration converge more slowly or less robustly.
    return AddFluxContribution<var_t>(tl, diag | flux, md_in, md_out);
  }

  // Diagonal of the operator A (local heat-capacity term plus the diffusive and
  // conductivity-response face terms) for the Jacobi smoother of the multigrid
  // preconditioner. It ignores the flux-correction exchange, so it is exact only on a
  // uniform grid; an approximate diagonal suffices for a smoother.
  parthenon::TaskStatus SetDiagonal(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> &md_diag) {
    using namespace parthenon;
    const int ndim = md_mat->GetMeshPointer()->ndim;

    static auto desc_mat =
        parthenon::MakePackDescriptor<D, Dresponse_low, Dresponse_high, diag_loc>(
            md_mat.get());
    static auto desc = parthenon::MakePackDescriptor<var_t>(md_diag.get());
    auto pack = desc.GetPack(md_diag.get());
    auto pack_mat = desc_mat.GetPack(md_mat.get());

    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    using TE = parthenon::TopologicalElement;
    auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(),
                                       md_diag.get(), TE::CC);
    const auto d1 = idx_space.GetDelta(X1DIR);
    const auto d2 = idx_space.GetDelta(X2DIR);
    const auto d3 = idx_space.GetDelta(X3DIR);
    // Combines face-centered diffusion coefficients with per-direction face areas and
    // cell size across the two faces of each cell.
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = pack.GetCoordinates(b);
          auto pm = RiotLoop::make_pack_view(idx_range, pack_mat);
          auto out = RiotLoop::make_var_view(idx_range, pack, var_t());
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real one_over_vol = 1.0 / coords.CellVolume(k, j, i);
            Real diag_elem =
                FaceDiagonalContribution<X1DIR, TE::F1>(coords, pm, kji, d1, k, j, i) *
                one_over_vol;
            if (ndim > 1) {
              diag_elem +=
                  FaceDiagonalContribution<X2DIR, TE::F2>(coords, pm, kji, d2, k, j, i) *
                  one_over_vol;
            }
            if (ndim > 2) {
              diag_elem +=
                  FaceDiagonalContribution<X3DIR, TE::F3>(coords, pm, kji, d3, k, j, i) *
                  one_over_vol;
            }
            out(kji) = pm(diag_loc(), kji) + diag_elem;
          });
        });

    return TaskStatus::complete;
  }
};

} // namespace Ionization

#endif // IONIZATION_CONDUCTION_EQUATION_HPP_
