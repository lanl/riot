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
#ifndef HYDRO_HYDRO_HPP_
#define HYDRO_HYDRO_HPP_
// This file was made in part with generative AI.

#include <limits>
#include <memory>
#include <set>
#include <string>
#include <tuple>

#include "hydro/advection.hpp"
#include <kokkos_abstraction.hpp>
#include <parthenon/package.hpp>
#include <utils/concepts_lite.hpp>

using namespace parthenon::package::prelude;
using parthenon::MetadataFlag;
using parthenon::ScratchPad1D;
using parthenon::ScratchPad2D;
using parthenon::ScratchPad3D;
using parthenon::ScratchPad4D;

#include "reconstruction/reconstruction.hpp"
#include "riemann.hpp"
#include "riot_utils/discrete_operators.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace Hydro {
//----------------------------------------------------------------------------------------
//! \brief  Bulk quantities reconstructed directly to faces (set each pass by ReconCells).
using set_bulk_recon_types =
    RiotLoop::IndexedVarTypeList<cell_variables::cell_averaged::bulk::pressure,
                                 cell_variables::cell_averaged::bulk::velocity>;

//! \brief  Bulk quantities accumulated (+=) on faces by summing vfrac-weighted
//!         per-material face states; these are the scratch slots that must be zeroed
//!         before the material loop.
using sum_bulk_recon_types = RiotLoop::IndexedVarTypeList<
    cell_variables::cell_averaged::bulk::rho,
    cell_variables::cell_averaged::bulk::internal_energy,
    cell_variables::cell_averaged::bulk::bulk_modulus,
    cell_variables::cell_averaged::bulk::electron_internal_energy>;

//! \brief  Cell-centered magnetic field reconstructed to faces (MHD only; the normal
//!         component is replaced by the face-centered field in the Riemann solve).
using mhd_recon_types =
    RiotLoop::IndexedVarTypeList<cell_variables::cell_averaged::bulk::bfield>;

//! \brief  Per-material quantities reconstructed to faces and kept for every material.
using mat_recon_types =
    RiotLoop::IndexedVarTypeList<cell_variables::cell_averaged::mat::volume_fraction,
                                 cell_variables::material_averaged::rho,
                                 cell_variables::material_averaged::internal_energy>;

//! \brief  Per-material quantities reconstructed to faces one material at a time and
//!         accumulated directly into the summed bulk quantities.
using mat_sum_recon_types = RiotLoop::IndexedVarTypeList<
    cell_variables::material_averaged::bulk_modulus,
    cell_variables::material_averaged::electron_internal_energy>;

//! \brief  Per-(strong-)material quantities reconstructed to faces on the strength path.
//!         The same list types the summed (vfrac-weighted) bulk strength face states.
using strength_mat_recon_types =
    RiotLoop::IndexedVarTypeList<cell_variables::material_averaged::deviatoric_stress,
                                 cell_variables::material_averaged::shear_modulus>;

static constexpr Real THETA = 1.99;

//! \brief PLM slope limits (<hydro>/plm_slope_limit*) of the bulk flow variables and
//!         magnetic field, the material density and internal energy, and the volume
//!         fractions.
struct SlopeLimits {
  Real bulk = THETA;
  Real mat = RiotReconstruction::MATERIAL_SLOPE_LIMIT;
  Real vfrac = THETA;
};

//----------------------------------------------------------------------------------------
//! \fn  void Hydro::ReconCells
//! \brief Reconstruct variable(s) VARS on the minus and plus faces of cells in the
//!        direction defined by the offset delta in halo_range. The reconstruction
//!        *input* stencil width (1 cell for PLM, 2 for the 5-point methods) is
//!        independent of the loop bounds / halo, which are unchanged; the wider stencils
//!        simply read further into the pack's ghost zones (sized by stencil_width /
//!        nghost). plus/minus receive the l/r face states respectively (l = plus, r =
//!        minus), matching the (..., l, r) convention of the reconstruction routines.
template <typename... VARS, typename Pack_t, typename IdxRange_t, typename delta_t,
          typename scratch_t>
KOKKOS_INLINE_FUNCTION void
ReconCells(const Pack_t &v, const IdxRange_t &halo_range, delta_t delta, scratch_t &minus,
           scratch_t &plus, const RiotReconstruction::Type t, const int mat_idx = 0,
           const Real slope_limit = THETA) {
  namespace RR = RiotReconstruction;
  // Manual loop unswitching: pick the reconstruction method ONCE (this switch), then
  // run a branch-free inner loop for it. The per-cell stencil `op` is applied over
  // every VAR/component. Keeping the switch outside RiotLoop::inner is essential --
  // a switch inside the innermost loop would block vectorization on CPU and be a
  // per-cell branch on GPU.
  auto for_all = [&](auto op) {
    (
        [&] {                                      // Unroll over all variables in VARS...
          for (int c = 0; c < VARS::size(); c++) { // Loop over components of variable
            auto var = VARS(c);
            RiotLoop::inner(halo_range, [&](auto kji) {
              op(var, kji, plus(var, mat_idx, kji), minus(var, mat_idx, kji));
            });
          }
        }(),
        ...);
  };

  switch (t) {
  case RR::Type::CONSTANT:
    for_all([&](auto var, auto kji, Real &pl, Real &mn) {
      RR::PiecewiseConstant(v(var, kji), pl, mn);
    });
    break;
  case RR::Type::PLM:
    for_all([&](auto var, auto kji, Real &pl, Real &mn) {
      RR::PiecewiseLinear(v(var, kji - delta), v(var, kji), v(var, kji + delta), pl, mn,
                          slope_limit);
    });
    break;
  case RR::Type::PPM4:
    for_all([&](auto var, auto kji, Real &pl, Real &mn) {
      RR::PPM4(v(var, kji - 2 * delta), v(var, kji - delta), v(var, kji),
               v(var, kji + delta), v(var, kji + 2 * delta), pl, mn);
    });
    break;
  case RR::Type::WENO5:
    for_all([&](auto var, auto kji, Real &pl, Real &mn) {
      RR::WENO5(v(var, kji - 2 * delta), v(var, kji - delta), v(var, kji),
                v(var, kji + delta), v(var, kji + 2 * delta), pl, mn);
    });
    break;
  case RR::Type::MP5:
    for_all([&](auto var, auto kji, Real &pl, Real &mn) {
      RR::MP5(v(var, kji - 2 * delta), v(var, kji - delta), v(var, kji),
              v(var, kji + delta), v(var, kji + 2 * delta), pl, mn);
    });
    break;
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void Hydro::ReconVar
//! \brief Reconstruct a *single* anonymous variable (viewed through a var_view_t) onto
//!        the minus and plus faces, writing plain per-point scratch. The single-variable
//!        analog of ReconCells, for passive/advected scalars that are not typed pack
//!        members. Same reconstruction methods and (l=plus, r=minus) face convention; the
//!        manual unswitching (switch outside RiotLoop::inner) mirrors ReconCells so CPU
//!        vectorization is unaffected.
template <typename VarView_t, typename IdxRange_t, typename delta_t, typename scratch_t>
KOKKOS_INLINE_FUNCTION void ReconVar(const VarView_t &q, const IdxRange_t &halo_range,
                                     delta_t delta, scratch_t &minus, scratch_t &plus,
                                     const RiotReconstruction::Type t,
                                     const Real slope_limit = THETA) {
  namespace RR = RiotReconstruction;
  auto for_all = [&](auto op) {
    RiotLoop::inner(halo_range, [&](auto kji) { op(kji, plus(kji), minus(kji)); });
  };

  switch (t) {
  case RR::Type::CONSTANT:
    for_all([&](auto kji, Real &pl, Real &mn) { RR::PiecewiseConstant(q(kji), pl, mn); });
    break;
  case RR::Type::PLM:
    for_all([&](auto kji, Real &pl, Real &mn) {
      RR::PiecewiseLinear(q(kji - delta), q(kji), q(kji + delta), pl, mn, slope_limit);
    });
    break;
  case RR::Type::PPM4:
    for_all([&](auto kji, Real &pl, Real &mn) {
      RR::PPM4(q(kji - 2 * delta), q(kji - delta), q(kji), q(kji + delta),
               q(kji + 2 * delta), pl, mn);
    });
    break;
  case RR::Type::WENO5:
    for_all([&](auto kji, Real &pl, Real &mn) {
      RR::WENO5(q(kji - 2 * delta), q(kji - delta), q(kji), q(kji + delta),
                q(kji + 2 * delta), pl, mn);
    });
    break;
  case RR::Type::MP5:
    for_all([&](auto kji, Real &pl, Real &mn) {
      RR::MP5(q(kji - 2 * delta), q(kji - delta), q(kji), q(kji + delta),
              q(kji + 2 * delta), pl, mn);
    });
    break;
  }
}

//----------------------------------------------------------------------------------------
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin);
TaskStatus CalculateStrainRate(MeshData<Real> *state, bool do_plasma_viscosity);
TaskStatus CalculateGeometricSource(MeshData<Real> *state, MeshData<Real> *src);
TaskStatus CalculateFluxes(MeshData<Real> *rc);
TaskStatus GuessCellVolumeFractions(MeshData<Real> *rc);
AmrTag CheckRefinement(MeshBlockData<Real> *rc);
TaskStatus CalculateMaxSignalSpeed(MeshData<Real> *state);
Real EstimateTimestepMesh(MeshData<Real> *rc);
PrimFluxPack MakeAdvectionPack(MeshData<Real> *md);
Real total_kinetic_energy(MeshData<Real> *md);

//! \brief Linearly interpolate a face field to the cell centroid.
template <int d, typename Coords, typename View>
KOKKOS_FORCEINLINE_FUNCTION Real CellBComponent(const Coords &coords, const View &pv,
                                                RiotLoop::Index3 c, RiotLoop::Index3 dd) {
  using face_variables::face_averaged::bulk::bfield;
  constexpr auto te = RiotUtils::DiscreteOperators::FaceTE(d);
  const Real lo = pv(te, bfield(), c);
  if (RiotUtils::IsZeroOffset(dd)) return lo;
  const Real hi = pv(te, bfield(), c + dd);
  if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
    return 0.5 * (lo + hi);
  } else {
    constexpr auto dir = RiotUtils::DiscreteOperators::Dir(d);
    const int n = (d == 0) ? c.i : ((d == 1) ? c.j : c.k);
    const Real xlo = coords.template Xf<dir>(n);
    const Real xhi = coords.template Xf<dir>(n + 1);
    const Real xc = coords.template Xc<dir>(n);
    return ((xhi - xc) * lo + (xc - xlo) * hi) / (xhi - xlo);
  }
}

//! \brief The stage's change in magnetic energy relative to the RK combination of the two
//! input states, which advances e_B to the next stage. CT has advanced the faces, and the
//! cell field still holds the incoming stage value. e_B differs from |B|^2/2 only after
//! remesh; the change includes the difference, so that e_B follows the field.
template <typename Coords, typename View, typename InitialView>
KOKKOS_FORCEINLINE_FUNCTION Real StageMagneticEnergy(
    const Coords &coords, const View &pv, const InitialView &pv0, RiotLoop::Index3 c,
    RiotLoop::Index3 di, RiotLoop::Index3 dj, RiotLoop::Index3 dk, Real gam0, Real gam1) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  // initial stays zero in the first stage, where gam1 = 0
  Real next[3], initial[3] = {0.0, 0.0, 0.0};
  auto change = [&](auto d_tag, RiotLoop::Index3 dd) {
    constexpr int d = decltype(d_tag)::value;
    next[d] = CellBComponent<d>(coords, pv, c, dd);
    const Real stage = pv(ccbulk::bfield(d), c);
    if (gam1 == 0.0) return 0.5 * (next[d] - stage) * (next[d] + stage);
    initial[d] = CellBComponent<d>(coords, pv0, c, dd);
    return 0.5 * (gam0 * (next[d] - stage) * (next[d] + stage) +
                  gam1 * (next[d] - initial[d]) * (next[d] + initial[d]));
  };
  Real dmag = change(std::integral_constant<int, 0>{}, di) +
              change(std::integral_constant<int, 1>{}, dj) +
              change(std::integral_constant<int, 2>{}, dk);
  const Real stage =
      0.5 * (SQR(pv(ccbulk::bfield(0), c)) + SQR(pv(ccbulk::bfield(1), c)) +
             SQR(pv(ccbulk::bfield(2), c)));
  dmag += gam0 * (stage - pv(ccbulk::magnetic_energy(), c));
  dmag += gam1 * (0.5 * (SQR(initial[0]) + SQR(initial[1]) + SQR(initial[2])) -
                  pv0(ccbulk::magnetic_energy(), c));
  pv(ccbulk::magnetic_energy(), c) = 0.5 * (SQR(next[0]) + SQR(next[1]) + SQR(next[2]));
  return dmag;
}

// Constrained transport (ct.cpp)
void CopyFaceBToAligned(MeshData<Real> *md);
TaskStatus CalculateCornerEMF(MeshData<Real> *md, const Real dt);
TaskStatus UpdateFaceFields(MeshData<Real> *mu0, MeshData<Real> *mu1, const Real gam0,
                            const Real gam1, const Real beta_dt);
void FaceToCellB(MeshData<Real> *md, IndexDomain domain);
void CalculateDivB(MeshData<Real> *md);
void CalculateDivBMesh(Mesh *pm, ParameterInput *pin, parthenon::SimTime &tm);
void SeedMagneticEnergy(Mesh *pm, ParameterInput *pin, MeshData<Real> *md);
Real total_magnetic_energy(MeshData<Real> *md);
Real max_divb(MeshData<Real> *md);
} // namespace Hydro
#endif // HYDRO_HYDRO_HPP_
