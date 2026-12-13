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
//! \fn  parthenon::TaskStatus CalculateFluxes
//! \brief
template <class var_t, class D_t>
inline parthenon::TaskStatus
CalculateFluxes(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                std::shared_ptr<parthenon::MeshData<Real>> &md) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;

  const int ndim = md->GetMeshPointer()->ndim;

  static auto desc =
      parthenon::MakePackDescriptor<var_t>(md.get(), {}, {PDOpt::WithFluxes});
  static auto desc_mat = parthenon::MakePackDescriptor<D_t>(md_mat.get());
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
            const Real one_over_dx = 1.0 / coords.Dxc(dim + 1, k, j, i);
            pack.flux(b, dir, var_t(), k, j, i) =
                -pack_mat(b, te, D_t(), k, j, i) *
                (pack(b, var_t(), k, j, i) -
                 pack(b, var_t(), k - koff, j - joff, i - ioff)) *
                one_over_dx;
          });
        });
  }
  return TaskStatus::complete;
}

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
            const int kl = k - koff;
            const int jl = j - joff;
            const int il = i - ioff;
            const Real correction_high = pack(b, var_t(), k, j, i);
            const Real correction_low = pack(b, var_t(), kl, jl, il);
            pack.flux(b, dir, var_t(), k, j, i) =
                -pack_mat(b, te, D_t(), k, j, i) * (correction_high - correction_low) /
                    coords.Dxc(dim + 1, k, j, i) -
                pack_mat(b, te, response_high_t(), k, j, i) * correction_high -
                pack_mat(b, te, response_low_t(), k, j, i) * correction_low;
          });
        });
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskStatus CalculateLocalLinear
//! \brief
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

template <class var_t, class diag_loc_t, class pseudo_diag_t>
inline parthenon::TaskStatus
CalculateAugmentedLocalLinear(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                              std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                              std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
  using namespace parthenon;
  using TE = parthenon::TopologicalElement;
  static auto desc_mat = MakePackDescriptor<diag_loc_t, pseudo_diag_t>(md_mat.get());
  static auto desc = MakePackDescriptor<var_t>(md_in.get());
  auto mat = desc_mat.GetPack(md_mat.get());
  auto in = desc.GetPack(md_in.get());
  auto out = desc.GetPack(md_out.get());
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, in.GetNBlocks(), md_in.get(), TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          out(b, var_t(), k, j, i) =
              (mat(b, diag_loc_t(), k, j, i) + mat(b, pseudo_diag_t(), k, j, i)) *
              in(b, var_t(), k, j, i);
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
  // Flux divergence combines face-centered fluxes with face areas and cell volume, and
  // reaches the high-side neighbor faces, so this uses (k, j, i).
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto &coords = pack_in.GetCoordinates(b);
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real one_over_vol = 1.0 / coords.CellVolume(k, j, i);
          pack_out(b, var_t(), k, j, i) +=
              (coords.template FaceArea<X1DIR>(k, j, i + 1) *
                   pack_in.flux(b, X1DIR, var_t(), k, j, i + 1) -
               coords.template FaceArea<X1DIR>(k, j, i) *
                   pack_in.flux(b, X1DIR, var_t(), k, j, i)) *
              one_over_vol;
          pack_out(b, var_t(), k, j, i) +=
              (coords.template FaceArea<X2DIR>(k, j + (ndim > 1), i) *
                   pack_in.flux(b, X2DIR, var_t(), k, j + (ndim > 1), i) -
               coords.template FaceArea<X2DIR>(k, j, i) *
                   pack_in.flux(b, X2DIR, var_t(), k, j, i)) *
              one_over_vol;
          pack_out(b, var_t(), k, j, i) +=
              (coords.template FaceArea<X3DIR>(k + (ndim > 2), j, i) *
                   pack_in.flux(b, X3DIR, var_t(), k + (ndim > 2), j, i) -
               coords.template FaceArea<X3DIR>(k, j, i) *
                   pack_in.flux(b, X3DIR, var_t(), k, j, i)) *
              one_over_vol;
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskID AddFluxContribution
//! \brief
KOKKOS_FORCEINLINE_FUNCTION
Real CellCenterCoordinate(const parthenon::Coordinates_t &coords, const int dir,
                          const int k, const int j, const int i) {
  if (dir == X1DIR) return coords.template Xc<X1DIR>(k, j, i);
  if (dir == X2DIR) return coords.template Xc<X2DIR>(k, j, i);
  return coords.template Xc<X3DIR>(k, j, i);
}

KOKKOS_FORCEINLINE_FUNCTION
Real RefinementBoundaryFluxScale(const parthenon::Coordinates_t &coords, const int dir,
                                 const int k, const int j, const int i,
                                 const bool coarse_on_low_side) {
  const int ioff = dir == X1DIR;
  const int joff = dir == X2DIR;
  const int koff = dir == X3DIR;
  const int fine_offset = coarse_on_low_side ? 0 : -1;
  const int coarse_offset_1 = coarse_on_low_side ? -1 : 0;
  const int coarse_offset_2 = coarse_on_low_side ? -2 : 1;

  const int fine_k = k + fine_offset * koff;
  const int fine_j = j + fine_offset * joff;
  const int fine_i = i + fine_offset * ioff;
  const int coarse_k_1 = k + coarse_offset_1 * koff;
  const int coarse_j_1 = j + coarse_offset_1 * joff;
  const int coarse_i_1 = i + coarse_offset_1 * ioff;
  const int coarse_k_2 = k + coarse_offset_2 * koff;
  const int coarse_j_2 = j + coarse_offset_2 * joff;
  const int coarse_i_2 = i + coarse_offset_2 * ioff;

  const Real fine_center = CellCenterCoordinate(coords, dir, fine_k, fine_j, fine_i);
  const Real center_1 =
      CellCenterCoordinate(coords, dir, coarse_k_1, coarse_j_1, coarse_i_1);
  const Real center_2 =
      CellCenterCoordinate(coords, dir, coarse_k_2, coarse_j_2, coarse_i_2);
  const Real volume_1 = coords.CellVolume(coarse_k_1, coarse_j_1, coarse_i_1);
  const Real volume_2 = coords.CellVolume(coarse_k_2, coarse_j_2, coarse_i_2);
  const Real coarse_center =
      (volume_1 * center_1 + volume_2 * center_2) / (volume_1 + volume_2);
  const Real center_distance = std::abs(fine_center - coarse_center);
  return coords.Dxc(dir, k, j, i) / center_distance;
}

template <class var_t>
inline parthenon::TaskStatus
CorrectRefinementBoundaryFluxes(std::shared_ptr<parthenon::MeshData<Real>> &md) {
  using namespace parthenon;
  const int ndim = md->GetMeshPointer()->ndim;
  const IndexRange ib = md->GetBoundsI(IndexDomain::interior);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::interior);
  const IndexRange kb = md->GetBoundsK(IndexDomain::interior);

  static const auto desc = MakePackDescriptor<var_t>(md.get(), {}, {PDOpt::WithFluxes});
  auto pack = desc.GetPack(md.get());
  if (pack.GetNBlocks() == 0) return TaskStatus::complete;

  const Indexer3D idxers[6]{
      Indexer3D(kb, jb, {ib.s, ib.s}), Indexer3D(kb, jb, {ib.e + 1, ib.e + 1}),
      Indexer3D(kb, {jb.s, jb.s}, ib), Indexer3D(kb, {jb.e + 1, jb.e + 1}, ib),
      Indexer3D({kb.s, kb.s}, jb, ib), Indexer3D({kb.e + 1, kb.e + 1}, jb, ib)};
  constexpr int x1off[6]{-1, 1, 0, 0, 0, 0};
  constexpr int x2off[6]{0, 0, -1, 1, 0, 0};
  constexpr int x3off[6]{0, 0, 0, 0, -1, 1};
  constexpr int dirs[6]{X1DIR, X1DIR, X2DIR, X2DIR, X3DIR, X3DIR};

  par_for_outer(
      DEFAULT_OUTER_LOOP_PATTERN, "CorrectConductionRefinementBoundaryFluxes",
      DevExecSpace(), 0, 1, 0, pack.GetNBlocks() - 1,
      KOKKOS_LAMBDA(team_mbr_t member, const int b) {
        const auto &coords = pack.GetCoordinates(b);
        const int level = pack.GetLevel(b, 0, 0, 0);
        for (int face = 0; face < ndim * 2; ++face) {
          if (pack.GetLevel(b, x3off[face], x2off[face], x1off[face]) == level - 1) {
            const auto &idxer = idxers[face];
            const int dir = dirs[face];
            par_for_inner(DEFAULT_INNER_LOOP_PATTERN, member, 0, idxer.size() - 1,
                          [&](const int idx) {
                            const auto [k, j, i] = idxer(idx);
                            // Piecewise-constant prolongation places the coarse cell
                            // value in the fine ghost cell. Rescale the flux from the
                            // fine-grid ghost spacing to the actual distance between the
                            // fine cell center and the volume centroid of the coarse
                            // cell.
                            pack.flux(b, dir, var_t(), k, j, i) *=
                                RefinementBoundaryFluxScale(coords, dir, k, j, i,
                                                            face % 2 == 0);
                          });
          }
        }
      });
  return TaskStatus::complete;
}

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
    auto diag = tl.AddTask(
        depends_on, CalculateAugmentedLocalLinear<var_t, diag_loc, pseudo_transient_diag>,
        md_mat, md_in, md_out);
    auto flux = tl.AddTask(
        depends_on,
        CalculateLinearizedConductionFluxes<var_t, D, Dresponse_low, Dresponse_high>,
        md_mat, md_in);
    flux = tl.AddTask(flux, CorrectRefinementBoundaryFluxes<var_t>, md_in);
    return AddFluxContribution<var_t>(tl, diag | flux, md_in, md_out);
  }

  // Calculate an approximation to the diagonal of the matrix A and store it in diag_t.
  // For a uniform grid or when flux correction is ignored, this diagonal calculation
  // is exact. Exactness is (probably) not required since it is just used in Jacobi
  // iterations.
  parthenon::TaskStatus SetDiagonal(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> &md_diag) {
    using namespace parthenon;
    const int ndim = md_mat->GetMeshPointer()->ndim;

    static auto desc_mat =
        parthenon::MakePackDescriptor<D, Dresponse_low, Dresponse_high, diag_loc,
                                      pseudo_transient_diag>(md_mat.get());
    static auto desc = parthenon::MakePackDescriptor<var_t>(md_diag.get());
    auto pack = desc.GetPack(md_diag.get());
    auto pack_mat = desc_mat.GetPack(md_mat.get());

    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    using TE = parthenon::TopologicalElement;
    auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(),
                                       md_diag.get(), TE::CC);
    // Combines face-centered diffusion coefficients with per-direction face areas and
    // cell size across a neighbor stencil, so this uses (k, j, i).
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = pack.GetCoordinates(b);
          auto pout = RiotLoop::make_pack_view(idx_range, pack);
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            Real diag_elem = (pack_mat(b, TE::F1, D(), k, j, i) *
                                  coords.template FaceArea<X1DIR>(k, j, i) /
                                  coords.template Dxc<X1DIR>(k, j, i) +
                              pack_mat(b, TE::F1, D(), k, j, i + 1) *
                                  coords.template FaceArea<X1DIR>(k, j, i + 1) /
                                  coords.template Dxc<X1DIR>(k, j, i + 1)) /
                             coords.CellVolume(k, j, i);
            // Add the exact cell-diagonal contribution from
            // -0.5 (D'_R dT_R + D'_L dT_L) grad(T). The full nonsymmetric
            // response remains in Ax; including its diagonal here improves the
            // multigrid/Jacobi preconditioner when conductivity is strongly nonlinear.
            diag_elem += (pack_mat(b, TE::F1, Dresponse_high(), k, j, i) *
                              coords.template FaceArea<X1DIR>(k, j, i) -
                          pack_mat(b, TE::F1, Dresponse_low(), k, j, i + 1) *
                              coords.template FaceArea<X1DIR>(k, j, i + 1)) /
                         coords.CellVolume(k, j, i);

            if (ndim > 1) {
              diag_elem += (pack_mat(b, TE::F2, D(), k, j, i) *
                                coords.template FaceArea<X2DIR>(k, j, i) /
                                coords.template Dxc<X2DIR>(k, j, i) +
                            pack_mat(b, TE::F2, D(), k, j + (ndim > 1), i) *
                                coords.template FaceArea<X2DIR>(k, j + (ndim > 1), i) /
                                coords.template Dxc<X2DIR>(k, j + (ndim > 1), i)) /
                           coords.CellVolume(k, j, i);
              diag_elem += (ndim > 1) *
                           (pack_mat(b, TE::F2, Dresponse_high(), k, j, i) *
                                coords.template FaceArea<X2DIR>(k, j, i) -
                            pack_mat(b, TE::F2, Dresponse_low(), k, j + 1, i) *
                                coords.template FaceArea<X2DIR>(k, j + 1, i)) /
                           coords.CellVolume(k, j, i);
            }

            if (ndim > 2) {
              diag_elem += (pack_mat(b, TE::F3, D(), k, j, i) *
                                coords.template FaceArea<X3DIR>(k, j, i) /
                                coords.template Dxc<X3DIR>(k, j, i) +
                            pack_mat(b, TE::F3, D(), k + (ndim > 2), j, i) *
                                coords.template FaceArea<X3DIR>(k + (ndim > 2), j, i) /
                                coords.template Dxc<X3DIR>(k + (ndim > 2), j, i)) /
                           coords.CellVolume(k, j, i);
              diag_elem += (pack_mat(b, TE::F3, Dresponse_high(), k, j, i) *
                                coords.template FaceArea<X3DIR>(k, j, i) -
                            pack_mat(b, TE::F3, Dresponse_low(), k + 1, j, i) *
                                coords.template FaceArea<X3DIR>(k + 1, j, i)) /
                           coords.CellVolume(k, j, i);
            }
            pout(var_t(), k, j, i) = pack_mat(b, diag_loc(), k, j, i) +
                                     pack_mat(b, pseudo_transient_diag(), k, j, i) +
                                     diag_elem;
          });
        });

    return TaskStatus::complete;
  }
};

} // namespace Ionization

#endif // IONIZATION_CONDUCTION_EQUATION_HPP_
