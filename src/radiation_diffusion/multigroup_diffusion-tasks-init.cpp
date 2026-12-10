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
// This file was made in part with generative AI.

#include <chrono>
#include <cmath>

#include <parthenon/package.hpp>
#include <singularity-eos/eos/eos.hpp>
#include <utils/constants.hpp>

#include "diffusion_equation.hpp"
#include "material_helpers.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/opacity_models.hpp"
#include "microphysics/pte_closure.hpp"
#include "multigroup_diffusion.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace RadiationDiffusion {

namespace {
//----------------------------------------------------------------------------------------
// relaxation mode: the local part of InitializeRadiationQuantities.  Each material
// absorbs and emits at its own temperature T_m, so the linearized energy equation of
// material m,
//   (C_m + sum_g dS_mg/dT_m) dT_m - sum_g dtcl a_mg dE_g = -R_m,
// with R_m = rhobar_m [e_m(T_m) - e_m(T_m^*)] + sum_g S_mg, involves no other material,
// and dT_m = rad_dT_m + sum_g rad_sigma_mg dE_g is eliminated cell by cell.  Group g then
// sees the local diagonal 1 + dtcl a_g - sum_m dS_mg/dT_m rad_sigma_mg (the couplings
// between groups are left out of the operator, as in pte) and the full right-hand side
// -(E_g - E_g^* - sum_m S_mg) + sum_m dS_mg/dT_m rad_dT_m.
void InitializeMaterialQuantities(std::shared_ptr<parthenon::MeshData<Real>> md_base,
                                  std::shared_ptr<parthenon::MeshData<Real>> md_star,
                                  std::shared_ptr<parthenon::MeshData<Real>> md_matrix,
                                  std::shared_ptr<parthenon::MeshData<Real>> md_rhs,
                                  const Real dt) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pmesh = md_base->GetMeshPointer();
  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  const int ngroup = pkg->Param<int>("ngroup");
  const bool update_temperature = pkg->Param<bool>("update_temperature");
  const Real dtcl = dt * pkg->Param<Real>("c_light");

  MaterialHelpers mat_helpers(pmesh, "multigroup_diffusion_package",
                              ccbulk::temperature());
  BlackBodyHelper bb_helper(pmesh);

  static const auto desc_matrix =
      parthenon::MakePackDescriptor<diag_loc, sigma, dSdT>(md_matrix.get());
  auto pack_matrix = desc_matrix.GetPack(md_matrix.get());
  static const auto desc_rhs = parthenon::MakePackDescriptor<Egroup>(md_rhs.get());
  auto pack_rhs = desc_rhs.GetPack(md_rhs.get());
  static const auto desc_base =
      parthenon::MakePackDescriptor<ccmat::rho, cm::rho, ccmat::volume_fraction,
                                    cm::temperature, cm::rad_temperature,
                                    ccmat::rad_sigma, cm::rad_dT, cm::ionization_zbar,
                                    cm::lr_cache, cm::lT_cache, Egroup, kappa_cell, dTc>(
          md_base.get());
  auto pack_base = desc_base.GetPack(md_base.get());
  static const auto desc_star = parthenon::MakePackDescriptor<Egroup>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());

  // Interior plus one ghost layer, as in pte (kappa_cell is used in the ghost layer)
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 1, pack_base.GetNBlocks(),
                                     md_base.get(), TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = pack_base.GetSize(b, ccmat::rho());
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          // The radiation alone, then the contribution of every material
          for (int g = 0; g < ngroup; ++g) {
            pack_matrix(b, diag_loc(g), k, j, i) = 1.0;
            pack_matrix(b, sigma(g), k, j, i) = 0.0;
            pack_matrix(b, dSdT(g), k, j, i) = 0.0;
            pack_base(b, kappa_cell(g), k, j, i) = 0.0;
            pack_rhs(b, Egroup(g), k, j, i) =
                -(pack_base(b, Egroup(g), k, j, i) - pack_star(b, Egroup(g), k, j, i));
          }
          pack_base(b, dTc(), k, j, i) = 0.0;
          for (int m = 0; m < nmat; ++m) {
            pack_base(b, cm::rad_dT(m), k, j, i) = 0.0;
            for (int g = 0; g < ngroup; ++g) {
              pack_base(b, ccmat::rad_sigma(ngroup * m + g), k, j, i) = 0.0;
            }
            if (pack_base(b, ccmat::rho(m), k, j, i) <= 0.0) continue;
            const Real tm = pack_base(b, cm::rad_temperature(m), k, j, i);
            const Real tm0 = pack_base(b, cm::temperature(m), k, j, i);
            Real ee, cc, ee0, cc0;
            mat_helpers.MaterialEnergy(pack_base, b, m, k, j, i, tm, ee, cc);
            mat_helpers.MaterialEnergy(pack_base, b, m, k, j, i, tm0, ee0, cc0);

            // R_m and dR_m/dT_m
            Real rr = ee - ee0;
            Real denom = cc;
            Real aa[MAX_GROUPS], dsdt[MAX_GROUPS];
            for (int g = 0; g < ngroup; ++g) {
              Real daadT;
              aa[g] =
                  mat_helpers.MaterialAbsorption(pack_base, b, m, k, j, i, tm, g, daadT);
              const auto [B, dBdT] = bb_helper.GetBB(g, tm);
              const Real Eg = pack_base(b, Egroup(g), k, j, i);
              const Real S = dtcl * aa[g] * (B - Eg);
              dsdt[g] = dtcl * daadT * (B - Eg) + dtcl * aa[g] * dBdT;
              rr += S;
              denom += dsdt[g];
              pack_rhs(b, Egroup(g), k, j, i) += S;
              pack_matrix(b, diag_loc(g), k, j, i) += dtcl * aa[g];
              pack_matrix(b, dSdT(g), k, j, i) += dsdt[g];
              pack_base(b, kappa_cell(g), k, j, i) +=
                  mat_helpers.MaterialTotalOpacity(pack_base, b, m, k, j, i, tm0, g);
            }
            if (!update_temperature) continue;

            // Eliminate dT_m
            const Real dtc = -rr / denom;
            pack_base(b, cm::rad_dT(m), k, j, i) = dtc;
            for (int g = 0; g < ngroup; ++g) {
              const Real sig = dtcl * aa[g] / denom;
              pack_base(b, ccmat::rad_sigma(ngroup * m + g), k, j, i) = sig;
              pack_matrix(b, diag_loc(g), k, j, i) -= dsdt[g] * sig;
              pack_rhs(b, Egroup(g), k, j, i) += dsdt[g] * dtc;
            }
          }
        });
      });
}
} // namespace

// Set the matrix and the rhs
// Containers md_base and md_star are inputs
// Containers md_matrix and md_rhs are outputs
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::InitializeRadiationQuantities(
    std::shared_ptr<parthenon::MeshData<Real>> md_base,
    std::shared_ptr<parthenon::MeshData<Real>> md_star,
    std::shared_ptr<parthenon::MeshData<Real>> md_matrix,
    std::shared_ptr<parthenon::MeshData<Real>> md_rhs, Real dt) {
  using namespace parthenon;

  using namespace MultiGroupVars;
  using TE = parthenon::TopologicalElement;

  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pmesh = md_base->GetMeshPointer();
  const int ndim = pmesh->ndim;

  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  const bool flux_limit = pkg->Param<bool>("flux_limit");
  const Real a = pkg->Param<Real>("a_radiation");
  const Real c_light = pkg->Param<Real>("c_light");
  const int ngroup = pkg->Param<int>("ngroup");
  const bool update_temperature = pkg->Param<bool>("update_temperature");
  const auto group_energies_in_K = pkg->Param<ParArray1D<Real>>("group_energies_in_K");

  MaterialHelpers mat_helpers(pmesh, "multigroup_diffusion_package", temperature());
  SourceHelper source_helper(pmesh, dt);

  static const auto desc_matrix =
      parthenon::MakePackDescriptor<diag_loc, sigma, D, dSdT>(md_matrix.get());
  auto pack_matrix = desc_matrix.GetPack(md_matrix.get());

  static const auto desc_rhs = parthenon::MakePackDescriptor<Egroup>(md_rhs.get());
  auto pack_rhs = desc_rhs.GetPack(md_rhs.get());

  static const auto desc_base =
      parthenon::MakePackDescriptor<temperature, ccbulk::internal_energy, ccbulk::rho,
                                    ccmat::rho, cm::rho, ccmat::volume_fraction, Egroup,
                                    Fgroup, kappa_cell, kappa_face, dTc, dSdT,
                                    cm::ionization_zbar, cm::lr_cache, cm::lT_cache>(
          md_base.get());
  auto pack_base = desc_base.GetPack(md_base.get());

  static const auto desc_star =
      parthenon::MakePackDescriptor<temperature0, Egroup, Fgroup>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());

  const Real dtcl = dt * c_light;

  // Interior plus one ghost layer (kappa_cell is consumed in the ghost layer by the
  // face-coefficient stencil below), matching the old RawMemoryIndexer halo of 1.
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 1, pack_base.GetNBlocks(),
                                     md_base.get(), TE::CC);
  idx_space.template AddPerPointScratch<Real, MAX_GROUPS>(5); // aa, daadT, atot, S, dSdt
  idx_space.template AddPerPointScratch<Real>(5); // denom, RT, cv, Egas, Egas0
  if (pkg->Param<bool>("material_temperatures")) {
    InitializeMaterialQuantities(md_base, md_star, md_matrix, md_rhs, dt);
  } else {
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto aa = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          auto daadT = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          auto atot = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          mat_helpers.CalculateMultiGroupOpacities<temperature>(
              idx_range, pack_base, pack_base, b, MaterialHelpers::AlphaAbsMGScratch(aa),
              MaterialHelpers::dAlphaAbsMGdTScratch(daadT));
          mat_helpers.CalculateMultiGroupOpacities<temperature0>(
              idx_range, pack_base, pack_star, b,
              MaterialHelpers::AlphaTotMGScratch(atot));

          auto S = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          auto dSdt = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          source_helper.CalculateSource<temperature>(idx_range, pack_base, pack_base, aa,
                                                     daadT, b, S, dSdt);

          auto denom = RiotLoop::GetPerPointScratch<Real>(idx_range);
          auto RT = RiotLoop::GetPerPointScratch<Real>(idx_range);
          auto cv = RiotLoop::GetPerPointScratch<Real>(idx_range);
          auto Egas = RiotLoop::GetPerPointScratch<Real>(idx_range);
          mat_helpers.CalculateEos<temperature>(idx_range, pack_base, pack_base, b,
                                                MaterialHelpers::CvScratch(cv),
                                                MaterialHelpers::EgasScratch(Egas));

          auto Egas0 = RiotLoop::GetPerPointScratch<Real>(idx_range);
          mat_helpers.CalculateEos<temperature0>(idx_range, pack_base, pack_star, b,
                                                 MaterialHelpers::EgasScratch(Egas0));

          idx_range.TeamBarrier();
          RiotLoop::inner(idx_range, [&](const auto kji) {
            denom(kji) = cv(kji);
            RT(kji) = Egas(kji) - Egas0(kji);
          });

          for (int g = 0; g < ngroup; ++g) {
            idx_range.TeamBarrier();
            auto dsdtv = make_var_view(idx_range, pack_base, dSdT(g));
            RiotLoop::inner(idx_range, [&](const auto kji) {
              dsdtv(kji) = dSdt(g, kji);
              denom(kji) += dSdt(g, kji);
              RT(kji) += S(g, kji);
            });
          }

          idx_range.TeamBarrier();
          auto dtcv = make_var_view(idx_range, pack_base, dTc());
          RiotLoop::inner(idx_range,
                          [&](const auto kji) { dtcv(kji) = -RT(kji) / denom(kji); });

          // Caculate the RHS and the local part of the matrix diagonal
          idx_range.TeamBarrier();
          for (int g = 0; g < ngroup; ++g) {
            auto Eg0v = make_var_view(idx_range, pack_star, Egroup(g));
            auto Egv = make_var_view(idx_range, pack_base, Egroup(g));
            auto sigmav = make_var_view(idx_range, pack_matrix, sigma(g));
            auto kapv = make_var_view(idx_range, pack_base, kappa_cell(g));
            auto dsdtv = make_var_view(idx_range, pack_matrix, dSdT(g));
            auto diagv = make_var_view(idx_range, pack_matrix, diag_loc(g));
            auto rhsv = make_var_view(idx_range, pack_rhs, Egroup(g));
            if (update_temperature) {
              RiotLoop::inner(idx_range, [&](const auto kji) {
                rhsv(kji) = -(Egv(kji) - Eg0v(kji) +
                              dSdt(g, kji) / denom(kji) * (Egas(kji) - Egas0(kji)) -
                              cv(kji) / denom(kji) * S(g, kji));
                diagv(kji) =
                    1.0 + dtcl * aa(g, kji) * ((denom(kji) - dSdt(g, kji)) / denom(kji));
                sigmav(kji) = dtcl * aa(g, kji) / denom(kji);
                kapv(kji) = atot(g, kji);
                dsdtv(kji) = dSdt(g, kji);
              });
              for (int gp = 0; gp < ngroup; ++gp) {
                if (gp != g) {
                  RiotLoop::inner(idx_range, [&](const auto kji) {
                    rhsv(kji) -= (dSdt(g, kji) * S(gp, kji) - dSdt(gp, kji) * S(g, kji)) /
                                 denom(kji);
                  });
                }
              }
            } else {
              RiotLoop::inner(idx_range, [&](const auto kji) {
                rhsv(kji) = -(Egv(kji) - Eg0v(kji) - S(g, kji));
                diagv(kji) = 1.0 + dtcl * aa(g, kji);
                sigmav(kji) = dtcl * aa(g, kji) / denom(kji);
                kapv(kji) = atot(g, kji);
                dsdtv(kji) = dSdt(g, kji);
              });
            }
          }
        });
  }

  // Set the diffusion coefficients on the cell faces
  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    // The diffusion coefficient arrays are cell mem aligned
    using ltf = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    auto idx_space_f = ltf::GetIndexSpace(IndexDomain::interior, 0,
                                          pack_base.GetNBlocks(), md_base.get(), te);
    auto dir = static_cast<parthenon::CoordinateDirection>(dim + 1);
    const auto offset = idx_space_f.GetDelta(dir);
    RiotLoop::outer(
        idx_space_f, KOKKOS_LAMBDA(const ltf::idx_range_t &idx_range, const int b) {
          for (int g = 0; g < ngroup; ++g) {
            auto kappa_c = make_var_view(idx_range, pack_base, kappa_cell(g));
            auto kappa_f = make_var_view(idx_range, pack_base, te, kappa_face(g));
            auto Dv = make_var_view(idx_range, pack_matrix, te, D(g));
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real kf = 2.0 / (1.0 / kappa_c(kji - offset) + 1.0 / kappa_c(kji));
              kappa_f(kji) = kf;
              Dv(kji) = dtcl * dtcl / (3.0 * (1.0 + dtcl * kf));
            });
          }
        });
  }
  return TaskStatus::complete;
}

template struct MultiGroupTasks<cell_variables::cell_averaged::bulk::temperature>;
template struct MultiGroupTasks<
    cell_variables::cell_averaged::bulk::electron_temperature>;

} // namespace RadiationDiffusion
