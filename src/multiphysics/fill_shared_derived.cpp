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

#include "fill_shared_derived.hpp"

#include <array>
#include <string>

#include <parthenon/package.hpp>
#include <utils/index_split.hpp>
using namespace parthenon::package::prelude;
using parthenon::IndexSplit;

#include <singularity-eos/closure/mixed_cell_models.hpp>
#include <singularity-eos/eos/eos.hpp>

// RIOT includes
#include "closure/closure.hpp"
#include "closure/pte_closure.hpp"
#include "hydro/hydro.hpp"
#include "ionization/ionization.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/strength_models.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace Multiphysics {

// The bulk density, velocity and energies from the material state over the interior.
// Problem generators supply E_m, so this also holds after problem generation.
void FillInteriorFields(MeshData<Real> *md) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto riot = pm->packages.Get("riot");
  const bool do_ionization = riot->Param<bool>("do_ionization");
  const bool ion_energies = Closure::IonMaterialEnergies(pm);
  const bool do_mhd =
      riot->Param<bool>("do_hydro") && pm->packages.Get("hydro")->Param<bool>("do_mhd");

  // ccbulk::bfield is only registered with MHD; it is only accessed when do_mhd
  auto v =
      riot::MakePack<ccmat::rho, ccmat::total_material_energy, ccbulk::rho,
                     ccbulk::momentum, ccbulk::velocity, ccbulk::total_energy,
                     ccbulk::internal_energy, ccbulk::electron_internal_energy,
                     ccbulk::pressure, ccbulk::electron_pressure, ccmat::ionization_zbar,
                     cm::ionization_zbar, ccbulk::bfield>(md);

  if (v.GetNBlocks() == 0) return;

  // Cell-centered magnetic field from the (updated) face field
  if (do_mhd) Hydro::FaceToCellB(md, IndexDomain::interior);

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        [[maybe_unused]] const bool do_mhd_ = do_mhd;
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        const int nummat = v.GetSize(b, ccmat::rho());

        // Sum the nonnegative partial densities and the material energies.
        for (int m = 0; m < nummat; ++m) {
          auto pv_sp = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            pv(ccbulk::rho(), kji) =
                (m == 0)
                    ? std::max(pv_sp(ccmat::rho(), kji), 0.0)
                    : pv(ccbulk::rho(), kji) + std::max(pv_sp(ccmat::rho(), kji), 0.0);
            Real &E = pv(ccbulk::total_energy(), kji);
            E = (m == 0 ? Real(0) : E) + pv_sp(ccmat::total_material_energy(), kji);
          });
          idx_range.TeamBarrier();
        }
        // The electrons belong to the cell rather than to the E_m
        if (ion_energies) {
          RiotLoop::inner(idx_range, [&](const auto kji) {
            pv(ccbulk::total_energy(), kji) += pv(ccbulk::electron_internal_energy(), kji);
          });
          idx_range.TeamBarrier();
        }

        // Calculate bulk velocity from conserved bulk momentum and bulk internal energy
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real irho = 1.0 / (pv(ccbulk::rho(), kji) + 1.e-100);
          pv(ccbulk::velocity(0), kji) = pv(ccbulk::momentum(0), kji) * irho;
          pv(ccbulk::velocity(1), kji) = pv(ccbulk::momentum(1), kji) * irho;
          pv(ccbulk::velocity(2), kji) = pv(ccbulk::momentum(2), kji) * irho;
          const Real velocity_sq_x = Kokkos::fma(pv(ccbulk::velocity(0), kji),
                                                 pv(ccbulk::velocity(0), kji), Real(0.0));
          const Real velocity_sq_y = Kokkos::fma(pv(ccbulk::velocity(1), kji),
                                                 pv(ccbulk::velocity(1), kji), Real(0.0));
          const Real velocity_sq_z = Kokkos::fma(pv(ccbulk::velocity(2), kji),
                                                 pv(ccbulk::velocity(2), kji), Real(0.0));
          const Real velocity_sq = velocity_sq_x + velocity_sq_y + velocity_sq_z;
          pv(ccbulk::internal_energy(), kji) = pv(ccbulk::total_energy(), kji) -
                                               0.5 * pv(ccbulk::rho(), kji) * velocity_sq;
          if (do_mhd_) {
            const Real magnetic =
                0.5 * (SQR(pv(ccbulk::bfield(0), kji)) + SQR(pv(ccbulk::bfield(1), kji)) +
                       SQR(pv(ccbulk::bfield(2), kji)));
            pv(ccbulk::total_energy(), kji) += magnetic;
          }
        });

        if (do_ionization) {
          idx_range.TeamBarrier();
          // Need to use ion energy and pressure for PTE
          Ionization::ConvertEnergyPressureBulkIon<Ionization::ToIon>(idx_range, v, b);
          for (int m = 0; m < nummat; m++) {
            auto pv_sp = RiotLoop::make_sparse_pack_view(idx_range, v, m);
            RiotLoop::inner(idx_range, [&](const auto kji) {
              pv_sp(cm::ionization_zbar(), kji) = (pv_sp(ccmat::rho(), kji) > 0.0) *
                                                  pv_sp(ccmat::ionization_zbar(), kji) /
                                                  (pv_sp(ccmat::rho(), kji) + 1.e-100);
            });
          }
        }
      });
}

// Fill the interior before communication. The closure of each mode sets the masked
// material densities and volume fractions and the temperature and ion pressure of every
// allocated material, which is all the modes differ by. With relax, relaxation mode first
// relaxes over zero duration, which the fills Parthenon runs at initialization, restart
// and remesh need. The stage and split tasks have already relaxed.
template <bool relax>
TaskStatus FillInteriorDerived(MeshData<Real> *md) {
  if constexpr (relax) {
    if (Closure::RelaxationMode(md->GetParentPointer())) {
      Closure::Relax(md, Closure::Stage{});
    }
  }
  FillInteriorFields(md);
  Closure::FillInteriorDerived(md);
  return TaskStatus::complete;
}
template TaskStatus FillInteriorDerived<true>(MeshData<Real> *md);
template TaskStatus FillInteriorDerived<false>(MeshData<Real> *md);

//----------------------------------------------------------------------------------------
//! \fn  void Multiphysics::PostCommsFillDerived
//! \brief The second step of setting the derived fields after a stage or remesh.
//! Communication and the boundary conditions supplied the material densities, volume
//! fractions, temperatures and ion pressures and the bulk velocity in the ghosts, which
//! may be prolongated or restricted at fine/coarse boundaries. Every mode then sets the
//! state from them over the entire domain: the material energies at the material
//! temperatures, and E_m. The bulk temperature is the heat capacity weighted material
//! temperature and the bulk pressure the volume weighted one, which masked materials
//! take. Fine/coarse ghosts need not be equilibrium states in pte mode; they only enter
//! the reconstruction stencils. Also seeds E_m after problem generation.
void PostCommsFillDerived(MeshData<Real> *md) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  using RiotEOS::EOS_Array_t;

  auto pm = md->GetParentPointer();
  auto &riot = pm->packages.Get("riot");

  auto &materials = pm->packages.Get("materials");
  const auto &eos = materials->Param<EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");

  const bool do_ionization = riot->Param<bool>("do_ionization");
  const bool ion_energies = Closure::IonMaterialEnergies(pm);
  EOS_Array_t electron_eos;
  Real Te_root_tol;
  if (do_ionization) {
    const auto &ion_pkg = pm->packages.Get("ionization");
    Te_root_tol = ion_pkg->Param<Real>("Te_root_tol");
    electron_eos = materials->Param<EOS_Array_t>("d.d.electron_EOS");
  }

  auto &hydro = pm->packages.Get("hydro");
  const Real mass_frac_thresh = hydro->Param<Real>("mass_frac_thresh");
  const Real vol_frac_thresh = hydro->Param<Real>("vol_frac_thresh");
  const bool do_mhd = hydro->Param<bool>("do_mhd");

  // Cell-centered magnetic field from the face field
  if (do_mhd) Hydro::FaceToCellB(md, IndexDomain::entire);

  auto v = riot::MakePack<
      ccmat::rho, ccmat::volume_fraction, ccmat::internal_energy,
      ccmat::total_material_energy, ccmat::electron_internal_energy, cm::ionization_zbar,
      cm::rho, cm::sie, cm::internal_energy, cm::temperature, cm::pressure,
      cm::bulk_modulus, cm::specific_heat, cm::electron_sie, cm::electron_internal_energy,
      cm::electron_pressure,
      cm::lT_cache, cm::lr_cache, ccbulk::rho, ccbulk::momentum, ccbulk::total_energy,
      ccbulk::velocity, ccbulk::internal_energy, ccbulk::pressure, ccbulk::bulk_modulus,
      ccbulk::temperature, ccbulk::electron_internal_energy, ccbulk::electron_temperature,
      ccbulk::electron_pressure, ccbulk::electron_number_density,
      ccbulk::electron_bulk_modulus, ccbulk::electron_gruneisen_parameter,
      ccbulk::bfield>(md);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto body = KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
    auto pv = RiotLoop::make_pack_view(idx_range, v);
    auto vfrac_sum = RiotLoop::GetPerPointScratch<Real>(idx_range);
    auto heat_sum = RiotLoop::GetPerPointScratch<Real>(idx_range);
    const int nmat = v.GetSize(b, ccmat::rho());

    // Renormalize vfrac and recompute bulk density
    derived::RenormalizeVolumeFractions(idx_range, v, b, nmat, vol_frac_thresh,
                                        vfrac_sum);
    RiotLoop::inner(idx_range, [&](const auto kji) {
      pv(ccbulk::temperature(), kji) = 0.0;
      pv(ccbulk::pressure(), kji) = 0.0;
      heat_sum(kji) = 0.0;
    });
    idx_range.TeamBarrier();

    // Mask, then the ion state of each material at its temperature, the heat capacity
    // weighted temperature and the ion pressure
    for (int n = 0; n < nmat; n++) {
      auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
      const int mat_id = v(b, ccmat::rho(n)).sparse_id;
      const int phase_id = v(b, ccmat::rho(n)).v;
      auto &eosm = eos(eos_from_matid(mat_id) + phase_id);
      RiotLoop::inner(idx_range, [&](const auto kji) {
        const Real mask =
            derived::MaterialMask(pv, pv_n, kji, mass_frac_thresh, vol_frac_thresh);
        Real &rhobar = pv_n(ccmat::rho(), kji);
        Real &alpha = pv_n(ccmat::volume_fraction(), kji);
        rhobar *= mask;
        alpha *= mask;
        pv_n(cm::rho(), kji) = (mask > 0.0) ? rhobar / alpha : 0.0;
      });
      idx_range.TeamBarrier();

      auto eosmloop = [&](const auto &eosm_c) {
        RiotLoop::inner(idx_range, [&](const auto kji) {
          RiotEOS::LambdaIndexerSingle lambda(pv_n, kji);
          const Real rho_val = pv_n(cm::rho(), kji);
          const Real T = pv_n(cm::temperature(), kji);
          Real sie = 0.0, K = 0.0, cv = 0.0;
          if (rho_val > 0.0) {
            sie = eosm_c.InternalEnergyFromDensityTemperature(rho_val, T, lambda);
            K = eosm_c.BulkModulusFromDensityTemperature(rho_val, T, lambda);
            cv = eosm_c.SpecificHeatFromDensityTemperature(rho_val, T, lambda);
          }
          pv_n(cm::sie(), kji) = sie;
          pv_n(cm::bulk_modulus(), kji) = K;
          pv_n(cm::specific_heat(), kji) = cv;
          pv_n(ccmat::internal_energy(), kji) = pv_n(ccmat::rho(), kji) * sie;
          pv_n(cm::internal_energy(), kji) = rho_val * sie;
          const Real heat = pv_n(ccmat::rho(), kji) * cv;
          pv(ccbulk::temperature(), kji) += heat * T;
          heat_sum(kji) += heat;
          pv(ccbulk::pressure(), kji) +=
              pv_n(ccmat::volume_fraction(), kji) * pv_n(cm::pressure(), kji);
        });
      };
      eosm.EvaluateDevice(eosmloop);
      idx_range.TeamBarrier();
    }
    RiotLoop::inner(idx_range, [&](const auto kji) {
      pv(ccbulk::temperature(), kji) /= heat_sum(kji);
    });
    idx_range.TeamBarrier();

    if (do_ionization) {
      // The electron temperature falls back to the bulk temperature set above
      Ionization::ComputeElectronTemperature(idx_range, v, electron_eos, eos_from_matid,
                                             Te_root_tol, b, nmat);
      idx_range.TeamBarrier();

      // Updates per-mat electron energy and pressure, total pressure, and total bmod
      Ionization::PerMaterialEnergyPressureBmod(idx_range, v, eos, electron_eos,
                                                eos_from_matid, b, nmat);
      idx_range.TeamBarrier();
    }

    // Recompute bulk quantities
    derived::SumBulk(idx_range, v, nmat);

    if (do_ionization) {
      // Resets bulk pressure and energy to totals, rather than ion-only
      Ionization::ConvertEnergyPressureBulkIon<Ionization::ToTotal>(idx_range, v, b);

      // E_m holds the electron shares, which must sum to u_e. The residual of the
      // electron temperature goes to the materials by mass.
      if (!ion_energies) {
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          Real usum = 0.0;
          for (int n = 0; n < nmat; ++n)
            usum += v(b, ccmat::electron_internal_energy(n), k, j, i);
          const Real de = (pv(ccbulk::electron_internal_energy(), kji) - usum) /
                          pv(ccbulk::rho(), kji);
          for (int n = 0; n < nmat; ++n) {
            if (!(v(b, ccmat::rho(n), k, j, i) > 0.0)) continue;
            v(b, ccmat::electron_internal_energy(n), k, j, i) +=
                v(b, ccmat::rho(n), k, j, i) * de;
            v(b, cm::electron_sie(n), k, j, i) += de;
            v(b, cm::electron_internal_energy(n), k, j, i) =
                v(b, cm::rho(n), k, j, i) * v(b, cm::electron_sie(n), k, j, i);
          }
        });
        idx_range.TeamBarrier();
      }

      // Set per-material internal energy by volume to be total, unless the electrons
      // belong to the cell and E_m holds the ion energy alone
      for (int n = 0; n < nmat && !ion_energies; ++n) {
        auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv_n(ccmat::internal_energy(), kji) +=
              pv_n(ccmat::electron_internal_energy(), kji);
          pv_n(cm::sie(), kji) += pv_n(cm::electron_sie(), kji);
          pv_n(cm::internal_energy(), kji) = pv_n(cm::rho(), kji) * pv_n(cm::sie(), kji);
        });
      }
      idx_range.TeamBarrier();
    }

    // Masked materials take the bulk temperature and pressure
    for (int n = 0; n < nmat; n++) {
      auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
      RiotLoop::inner(idx_range, [&](const auto kji) {
        if (pv_n(ccmat::rho(), kji) == 0.0) {
          pv_n(cm::temperature(), kji) = pv(ccbulk::temperature(), kji);
          pv_n(cm::pressure(), kji) = pv(ccbulk::pressure(), kji);
        }
      });
    }
    idx_range.TeamBarrier();

    // The momentum and energies of the masked state
    RiotLoop::inner(idx_range, [&](const auto kji) {
      const Real rho_val = pv(ccbulk::rho(), kji);
      derived::SyncBulkMomentum(pv, kji);
      const Real velocity_sq_x = Kokkos::fma(pv(ccbulk::velocity(0), kji),
                                             pv(ccbulk::velocity(0), kji), Real(0.0));
      const Real velocity_sq_y = Kokkos::fma(pv(ccbulk::velocity(1), kji),
                                             pv(ccbulk::velocity(1), kji), Real(0.0));
      const Real velocity_sq_z = Kokkos::fma(pv(ccbulk::velocity(2), kji),
                                             pv(ccbulk::velocity(2), kji), Real(0.0));
      const Real velocity_sq = velocity_sq_x + velocity_sq_y + velocity_sq_z;
      const auto [k, j, i] = idx_range.GetKJI(kji);
      for (int m = 0; m < nmat; ++m) {
        v(b, ccmat::total_material_energy(m), k, j, i) =
            v(b, ccmat::internal_energy(m), k, j, i) +
            0.5 * v(b, ccmat::rho(m), k, j, i) * velocity_sq;
      }
      pv(ccbulk::total_energy(), kji) =
          pv(ccbulk::internal_energy(), kji) + 0.5 * rho_val * velocity_sq;
      if (do_mhd) {
        pv(ccbulk::total_energy(), kji) +=
            0.5 * (SQR(pv(ccbulk::bfield(0), kji)) + SQR(pv(ccbulk::bfield(1), kji)) +
                   SQR(pv(ccbulk::bfield(2), kji)));
      }
    });
  };

  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(2);
  RiotLoop::outer(idx_space, body);

  // Recompute electron pseudo-entropy from electron internal energy or pressure
  Ionization::ConvertElectronEnergyEntropyWork(
      md, Ionization::EntropyDirection::ToEntropy, IndexDomain::entire);
}

} // namespace Multiphysics
