//========================================================================================
// (C) (or copyright) 2024-2026. Triad National Security, LLC. All rights reserved.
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

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>

#include <ports-of-call/robust_utils.hpp>

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>
#include <solvers/bicgstab_solver.hpp>
#include <utils/error_checking.hpp>

#include <singularity-eos/eos/eos.hpp>

#include "hydro/hydro.hpp"
#include "ionization/conduction_solver.hpp"
#include "ionization.hpp"
#include "ionization_base.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "riot_driver.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "strength/strength.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Ionization {

using RiotLimits::MAX_MATERIALS;

//! Face coefficients of the conduction operator from the cell coefficients: the
//! arithmetic mean D_face = 0.5 (Dcell_low + Dcell_high) and the conductivity-response
//! terms Dresponse_{low,high} = 0.5 Dcell_dT * grad(T) of the Jacobian. Shared by the
//! electron and ion conduction; only the temperature differs.
template <TransportSpecies Species>
void ComputeConductionFaceCoefficients(MeshData<Real> *md, MeshData<Real> *md_out) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using temperature_t =
      std::conditional_t<Species == TransportSpecies::Electron,
                         ccbulk::electron_temperature, ccbulk::temperature>;

  auto v = riot::MakePack<temperature_t, Ionization::Dcell, Ionization::Dcell_dT>(md);
  auto v_out = riot::MakePack<Ionization::D, Ionization::Dresponse_low,
                              Ionization::Dresponse_high>(md_out);
  const int nblocks = v.GetNBlocks();
  const int ndim = md->GetParentPointer()->ndim;

  // Dcell and the temperature are cell-centered while D and its responses live on faces;
  // they share the cell memory layout, so one flat index addresses them all and the
  // low-side cell of a face is a unit offset.
  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    using lt = RiotUtils::LoopType<>;
    auto idx_space_face = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, md, te);
    const auto dd =
        idx_space_face.GetDelta(static_cast<parthenon::CoordinateDirection>(dim + 1));
    RiotLoop::outer(
        idx_space_face, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = v_out.GetCoordinates(b);
          auto temperature = RiotLoop::make_var_view(idx_range, v, temperature_t());
          auto d_cell = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell());
          auto d_cell_dt = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell_dT());
          auto d_face = RiotLoop::make_var_view(idx_range, v_out, te, Ionization::D());
          auto response_low =
              RiotLoop::make_var_view(idx_range, v_out, te, Ionization::Dresponse_low());
          auto response_high =
              RiotLoop::make_var_view(idx_range, v_out, te, Ionization::Dresponse_high());
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            d_face(kji) = 0.5 * (d_cell(kji) + d_cell(kji - dd));
            const Real temperature_gradient =
                (temperature(kji) - temperature(kji - dd)) / coords.Dxc(dim + 1, k, j, i);
            response_high(kji) = 0.5 * d_cell_dt(kji) * temperature_gradient;
            response_low(kji) = 0.5 * d_cell_dt(kji - dd) * temperature_gradient;
          });
        });
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateElectronThermalDiffusionCoefficient
//! \brief Electron thermal diffusion coefficient
TaskStatus CalculateElectronThermalDiffusionCoefficient(MeshData<Real> *md,
                                                        MeshData<Real> *md_out,
                                                        const Real dt) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const Real k_e_const = options->Param<Real>("electron_conductivity");
  const std::string electron_conductivity_model =
      options->Param<std::string>("electron_conductivity_model");
  const ElectronThermalConductivityModel electron_model =
      ElectronConductivityModelEnumFromString(electron_conductivity_model);
  const std::string coulomb_logarithm = options->Param<std::string>("coulomb_logarithm");
  const Real zbar_floor = options->Param<Real>("zbar_floor");
  const Real ion_number_density_floor = options->Param<Real>("ion_number_density_floor");
  const bool fully_ionized = options->Param<bool>("fully_ionized");

  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                     ccbulk::electron_temperature, ccbulk::temperature,
                     cm::ionization_zbar, ccmat::volume_fraction,
                     ccbulk::electron_number_density, Ionization::Dcell,
                     Ionization::Dcell_dT, Ionization::conduction_temperature_star>(md);
  auto v_out = riot::MakePack<Ionization::D, Ionization::Dresponse_low,
                              Ionization::Dresponse_high>(md_out);
  const int nblocks = v.GetNBlocks();
  const int ndim = pm->ndim;

  CoulombLogarithmKind logKind = ParseCoulombLogarithmKind(coulomb_logarithm);

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto d_cell = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell());
        auto d_cell_dt = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell_dT());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        auto tstar = RiotLoop::make_var_view(idx_range, v,
                                             Ionization::conduction_temperature_star());
        auto ccbulk_ne =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_number_density());

        // Compute conductivity for each material and accumulate
        for (int m = 0; m < nmat; ++m) {
          auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          // Leave the ionization state at the current (trial) electron temperature in the
          // per-material zbar field, exactly as FillDerived would, so the residual
          // evaluated at the same temperature can reuse it.
          auto zbar_m = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          const Real mu_m = ion_eos(eos_map[m]).MeanAtomicMass();
          const Real znuc_m = ion_eos(eos_map[m]).MeanAtomicNumber();
          const Real mi = CouplingModelConstants::amu * mu_m;

          if (electron_model ==
              ElectronThermalConductivityModel::SpitzerVolumeAverageHarmonic) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              Real zbar = znuc_m;
              ComputeIonizationState(mu_m, znuc_m, rhom(kji), tele(kji), zbar,
                                     fully_ionized);
              zbar_m(kji) = zbar;
              const Real nem = rhom(kji) * zbar;
              const Real k_mat =
                  SpitzerHarmConductivity(tele(kji), tion(kji), nem, ni, mi, zbar,
                                          logKind, zbar_floor, ion_number_density_floor);
              Real tB, zB;
              OneSidedDifferencePoint(mu_m, znuc_m, rhom(kji), tele(kji), tstar(kji),
                                      zbar, fully_ionized, tB, zB);
              const Real kB =
                  SpitzerHarmConductivity(tB, tion(kji), rhom(kji) * zB, ni, mi, zB,
                                          logKind, zbar_floor, ion_number_density_floor);
              d_cell(kji) =
                  (m == 0) ? (fvm(kji) / k_mat) : (d_cell(kji) + fvm(kji) / k_mat);
              const Real inverse_k_derivative =
                  (1.0 / kB - 1.0 / k_mat) / (tB - tele(kji));
              d_cell_dt(kji) = (m == 0)
                                   ? fvm(kji) * inverse_k_derivative
                                   : d_cell_dt(kji) + fvm(kji) * inverse_k_derivative;
            });
          } else if (electron_model ==
                     ElectronThermalConductivityModel::SpitzerVolumeAverageArithmetic) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              Real zbar = znuc_m;
              ComputeIonizationState(mu_m, znuc_m, rhom(kji), tele(kji), zbar,
                                     fully_ionized);
              zbar_m(kji) = zbar;
              const Real nem = zbar * ni;
              const Real k_mat =
                  SpitzerHarmConductivity(tele(kji), tion(kji), nem, ni, mi, zbar,
                                          logKind, zbar_floor, ion_number_density_floor);
              Real tB, zB;
              OneSidedDifferencePoint(mu_m, znuc_m, rhom(kji), tele(kji), tstar(kji),
                                      zbar, fully_ionized, tB, zB);
              const Real kB =
                  SpitzerHarmConductivity(tB, tion(kji), zB * ni, ni, mi, zB, logKind,
                                          zbar_floor, ion_number_density_floor);
              const Real k_derivative = (kB - k_mat) / (tB - tele(kji));
              d_cell(kji) = (m == 0) ? (dt * fvm(kji) * k_mat)
                                     : (d_cell(kji) + dt * fvm(kji) * k_mat);
              d_cell_dt(kji) = (m == 0) ? dt * fvm(kji) * k_derivative
                                        : d_cell_dt(kji) + dt * fvm(kji) * k_derivative;
            });
          } else if (electron_model == ElectronThermalConductivityModel::
                                           SpitzerElectronNumberDensityAverage) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              Real zbar = znuc_m;
              ComputeIonizationState(mu_m, znuc_m, rhom(kji), tele(kji), zbar,
                                     fully_ionized);
              zbar_m(kji) = zbar;
              const Real nem = zbar * ni;
              const Real k_mat =
                  SpitzerHarmConductivity(tele(kji), tion(kji), nem, ni, mi, zbar,
                                          logKind, zbar_floor, ion_number_density_floor);
              Real tB, zB;
              OneSidedDifferencePoint(mu_m, znuc_m, rhom(kji), tele(kji), tstar(kji),
                                      zbar, fully_ionized, tB, zB);
              const Real nem_B = zB * ni;
              const Real kB =
                  SpitzerHarmConductivity(tB, tion(kji), nem_B, ni, mi, zB, logKind,
                                          zbar_floor, ion_number_density_floor);
              const Real weighted_derivative =
                  (nem_B * kB - nem * k_mat) / (tB - tele(kji));
              d_cell(kji) =
                  (m == 0) ? (dt * fvm(kji) * nem * k_mat / ccbulk_ne(kji))
                           : (d_cell(kji) + dt * fvm(kji) * nem * k_mat / ccbulk_ne(kji));
              d_cell_dt(kji) =
                  (m == 0) ? dt * fvm(kji) * weighted_derivative / ccbulk_ne(kji)
                           : d_cell_dt(kji) +
                                 dt * fvm(kji) * weighted_derivative / ccbulk_ne(kji);
            });
          } else { // constant
            RiotLoop::inner(idx_range, [&](const auto kji) {
              d_cell(kji) = (m == 0) ? (dt * fvm(kji) * k_e_const) // folding dt in here
                                     : (d_cell(kji) + dt * fvm(kji) * k_e_const);
              d_cell_dt(kji) = 0.0;
            });
          } // electron conductivity model
          idx_range.TeamBarrier();
        } // nmat

        // Finalize harmonic average
        if (electron_model ==
            ElectronThermalConductivityModel::SpitzerVolumeAverageHarmonic) {
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real inverse_average = d_cell(kji);
            d_cell(kji) = dt / inverse_average;
            d_cell_dt(kji) = -dt * d_cell_dt(kji) / (inverse_average * inverse_average);
          });
        }
      });

  ComputeConductionFaceCoefficients<TransportSpecies::Electron>(md, md_out);
  return TaskStatus::complete;
} // CalculateElectronThermalDiffusionCoefficient

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateIonThermalDiffusionCoefficient
//! \brief Sets the local diagonal for the solve and stores the old temperature
//! for the timestep control.
//! Ion thermal diffusion coefficient
TaskStatus CalculateIonThermalDiffusionCoefficient(MeshData<Real> *md,
                                                   MeshData<Real> *md_out,
                                                   const Real dt) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const Real k_i_const = options->Param<Real>("ion_conductivity");
  const std::string ion_conductivity_model =
      options->Param<std::string>("ion_conductivity_model");
  const IonThermalConductivityModel ion_model =
      IonConductivityModelEnumFromString(ion_conductivity_model);
  const std::string coulomb_logarithm = options->Param<std::string>("coulomb_logarithm");
  const Real zbar_floor = options->Param<Real>("zbar_floor");
  const Real ion_number_density_floor = options->Param<Real>("ion_number_density_floor");

  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                     ccbulk::electron_temperature, ccbulk::temperature,
                     cm::ionization_zbar, ccmat::volume_fraction,
                     ccbulk::electron_number_density, Ionization::Dcell,
                     Ionization::Dcell_dT, Ionization::conduction_temperature_star>(md);
  const int nblocks = v.GetNBlocks();

  CoulombLogarithmKind logKind = ParseCoulombLogarithmKind(coulomb_logarithm);

  // ion thermal conductivities
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        auto d_cell = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell());
        auto d_cell_dt = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell_dT());
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        auto tstar = RiotLoop::make_var_view(idx_range, v,
                                             Ionization::conduction_temperature_star());

        for (int m = 0; m < nmat; ++m) {
          auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          auto zbarm = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          const Real mu_m = ion_eos(eos_map[m]).MeanAtomicMass();
          const Real mi = CouplingModelConstants::amu * mu_m;

          if (ion_model == IonThermalConductivityModel::Braginskii) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              const Real nem = zbarm(kji) * ni;
              const Real k_mat =
                  BraginskiiConductivity(tele(kji), nem, tion(kji), ni, mi, zbarm(kji),
                                         zbar_floor, ion_number_density_floor);
              // One-sided difference, as for the electrons. zbar is fixed (it follows the
              // electron temperature), so there is no ionization state to resolve and the
              // step is just the shared direction and size.
              const Real tB =
                  tion(kji) + OneSidedDifferenceStep(tion(kji), tstar(kji), 1.e-3);
              const Real kB =
                  BraginskiiConductivity(tele(kji), nem, tB, ni, mi, zbarm(kji),
                                         zbar_floor, ion_number_density_floor);
              const Real k_derivative = (kB - k_mat) / (tB - tion(kji));
              d_cell(kji) = (m == 0) ? (fvm(kji) * dt * k_mat) // folding dt in here
                                     : (d_cell(kji) + fvm(kji) * dt * k_mat);
              d_cell_dt(kji) = (m == 0) ? fvm(kji) * dt * k_derivative
                                        : d_cell_dt(kji) + fvm(kji) * dt * k_derivative;
            });
          } else { // constant
            RiotLoop::inner(idx_range, [&](const auto kji) {
              d_cell(kji) = (m == 0) ? (fvm(kji) * dt * k_i_const) // folding dt in here
                                     : (d_cell(kji) + fvm(kji) * dt * k_i_const);
              d_cell_dt(kji) = 0.0;
            });
          }
          idx_range.TeamBarrier();
        }
      });

  ComputeConductionFaceCoefficients<TransportSpecies::Ion>(md, md_out);
  return TaskStatus::complete;
} // CalculateIonThermalDiffusionCoefficient

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::SetLocal
//! \brief
template <TransportSpecies Species>
TaskStatus SetLocal(MeshData<Real> *md, MeshData<Real> *md_out) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const bool fully_ionized = options->Param<bool>("fully_ionized");
  // The conductivity kernel run at this same temperature immediately before (the task
  // graph orders it so) has left the ionization state at T in cm::ionization_zbar. The
  // constant conductivity model never evaluates it, so compute it here in that case.
  const bool use_cached_zbar =
      (Species == TransportSpecies::Electron) &&
      (ElectronConductivityModelEnumFromString(options->Param<std::string>(
           "electron_conductivity_model")) != ElectronThermalConductivityModel::Constant);

  auto &materials = pm->packages.Get("materials");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v = riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                          ccbulk::electron_temperature, ccbulk::temperature,
                          cm::ionization_zbar, ccmat::volume_fraction,
                          Ionization::temperature_old,
                          Ionization::conduction_temperature_star>(md);
  auto v_out = riot::MakePack<Ionization::diag_loc>(md_out);
  const int nblocks = v.GetNBlocks();

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md, TE::CC);
  if (Species == TransportSpecies::Electron) {
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const int nmat = v.GetSize(b, ccmat::rho());
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

          auto tele_v =
              RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
          auto tstar_v = RiotLoop::make_var_view(
              idx_range, v, Ionization::conduction_temperature_star());
          auto told_v =
              RiotLoop::make_var_view(idx_range, v, Ionization::temperature_old());
          auto diag_v = RiotLoop::make_var_view(idx_range, v_out, Ionization::diag_loc());
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real tele = tele_v(kji);
            const Real tele_start = tstar_v(kji);
            Real rhocve_sum = 0.0;
            RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
            for (int m = 0; m < nmat; ++m) {
              auto &eose = electron_eos(eos_map[m]);
              auto &eosi = ion_eos(eos_map[m]);
              auto rho_v = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
              auto fv_v =
                  RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
              auto zbar_v = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
              const Real rhom = rho_v(kji);
              const Real fvm = fv_v(kji);
              const Real anuc = eosi.MeanAtomicMass();
              const Real znuc = eosi.MeanAtomicNumber();
              Real zA = znuc;
              if (use_cached_zbar) {
                zA = zbar_v(kji);
              } else {
                ComputeIonizationState(anuc, znuc, rhom, tele, zA, fully_ionized);
              }
              Real tB, zB;
              OneSidedDifferencePoint(anuc, znuc, rhom, tele, tele_start, zA,
                                      fully_ionized, tB, zB);
              RiotEOS::LambdaIndexerSimple lambda_A(zA);
              RiotEOS::LambdaIndexerSimple lambda_B(zB);
              const Real eA =
                  eose.InternalEnergyFromDensityTemperature(rhom, tele, lambda_A);
              const Real eB =
                  eose.InternalEnergyFromDensityTemperature(rhom, tB, lambda_B);
              Real cvem = (eB - eA) / (tB - tele);
              if (!(cvem > 0.0) || !std::isfinite(cvem)) {
                cvem = eose.SpecificHeatFromDensityTemperature(rhom, tele, lambda[m]);
              }

              rhocve_sum += rhom * cvem * fvm;
            }
            diag_v(kji) = rhocve_sum;
            told_v(kji) = tele;
          });
        });
  } else {
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const int nmat = v.GetSize(b, ccmat::rho());
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

          auto tion_v = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
          auto diag_v = RiotLoop::make_var_view(idx_range, v_out, Ionization::diag_loc());
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real tion = tion_v(kji);
            Real rhocvi_sum = 0.0;
            RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
            for (int m = 0; m < nmat; ++m) {
              auto &eosi = ion_eos(eos_map[m]);
              auto rho_v = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
              auto fv_v =
                  RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
              const Real rhom = rho_v(kji);
              const Real fvm = fv_v(kji);
              const Real dT = 1.e-4 * std::max(std::abs(tion), Real(1.0));
              const Real tlo = std::max(tion - dT, std::numeric_limits<Real>::min());
              const Real thi = tion + dT;
              const Real elo =
                  eosi.InternalEnergyFromDensityTemperature(rhom, tlo, lambda[m]);
              const Real ehi =
                  eosi.InternalEnergyFromDensityTemperature(rhom, thi, lambda[m]);
              Real cvim = (ehi - elo) / (thi - tlo);
              if (!(cvim > 0.0) || !std::isfinite(cvim)) {
                cvim = eosi.SpecificHeatFromDensityTemperature(rhom, tion, lambda[m]);
              }

              rhocvi_sum += rhom * cvim * fvm;
            }
            diag_v(kji) = rhocvi_sum;
          });
        });
  }
  return TaskStatus::complete;
} // SetLocal

template TaskStatus SetLocal<TransportSpecies::Electron>(MeshData<Real> *md,
                                                         MeshData<Real> *md_out);
template TaskStatus SetLocal<TransportSpecies::Ion>(MeshData<Real> *md,
                                                    MeshData<Real> *md_out);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::InitializeConductionQuantities
//! \brief
TaskStatus InitializeConductionQuantities(MeshData<Real> *md_base, MeshData<Real> *md) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto pm = md->GetParentPointer();

  auto v_base = riot::MakePack<ccbulk::electron_temperature>(md_base);
  auto v = riot::MakePack<ccbulk::electron_temperature>(md);
  const int nblocks = v.GetNBlocks();

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto tele_base =
            RiotLoop::make_var_view(idx_range, v_base, ccbulk::electron_temperature());
        auto tele_out =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        RiotLoop::inner(idx_range,
                        [&](const auto kji) { tele_out(kji) = tele_base(kji); });
      });
  return TaskStatus::complete;
} // InitializeConductionQuantities

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::SaveConductionNewtonState
//! \brief Save the beginning-of-step state and initialize the Newton iterate.
template <TransportSpecies Species>
TaskStatus SaveConductionNewtonState(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto state =
      riot::MakePack<ConductionTemperatureVar<Species>, ccbulk::electron_internal_energy,
                     ccbulk::internal_energy>(md_base);
  auto newton = riot::MakePack<Ionization::conduction_energy_star,
                               Ionization::conduction_temperature_star,
                               Ionization::conduction_temperature_iterate>(md);

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, newton.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, state);
        auto energy_star = RiotLoop::make_var_view(idx_range, newton,
                                                   Ionization::conduction_energy_star());
        auto temperature_star = RiotLoop::make_var_view(
            idx_range, newton, Ionization::conduction_temperature_star());
        auto temperature_iterate = RiotLoop::make_var_view(
            idx_range, newton, Ionization::conduction_temperature_iterate());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real temperature = pv(ConductionTemperatureVar<Species>(), kji);
          temperature_star(kji) = temperature;
          temperature_iterate(kji) = temperature;
          energy_star(kji) = ConductionEnergy<Species>(pv, kji);
        });
      });

  return TaskStatus::complete;
}

template TaskStatus
SaveConductionNewtonState<TransportSpecies::Electron>(MeshData<Real> *md_base,
                                                      MeshData<Real> *md);
template TaskStatus
SaveConductionNewtonState<TransportSpecies::Ion>(MeshData<Real> *md_base,
                                                 MeshData<Real> *md);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::RestoreConductionStarTemperature
//! \brief Restore the start-of-step temperature (used before retrying a failed solve).
template <TransportSpecies Species>
TaskStatus RestoreConductionStarTemperature(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;

  auto state = riot::MakePack<ConductionTemperatureVar<Species>>(md_base);
  auto newton = riot::MakePack<Ionization::conduction_temperature_star>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, newton.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature = RiotLoop::make_var_view(idx_range, state,
                                                   ConductionTemperatureVar<Species>());
        auto temperature_star = RiotLoop::make_var_view(
            idx_range, newton, Ionization::conduction_temperature_star());
        RiotLoop::inner(
            idx_range, [&](const auto kji) { temperature(kji) = temperature_star(kji); });
      });
  return TaskStatus::complete;
}

template TaskStatus
RestoreConductionStarTemperature<TransportSpecies::Electron>(MeshData<Real> *md_base,
                                                             MeshData<Real> *md);
template TaskStatus
RestoreConductionStarTemperature<TransportSpecies::Ion>(MeshData<Real> *md_base,
                                                        MeshData<Real> *md);

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Ionization::CalculateConductionPositiveStep
//! \brief Reject non-finite solver corrections before applying the temperature floor.
template <TransportSpecies Species>
TaskStatus CalculateConductionPositiveStep(MeshData<Real> *md_base, MeshData<Real> *md,
                                           MeshData<Real> *md_u,
                                           parthenon::AllReduce<Real> *positive_step) {
  using TE = parthenon::TopologicalElement;
  (void)md_base;
  (void)md;
  auto update = riot::MakePack<Ionization::delta>(md_u);
  using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
  auto idx_space =
      rt::GetIndexSpace(IndexDomain::interior, 0, update.GetNBlocks(), md_u, TE::CC);
  const Real local_positive_step = RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        auto delta_view = RiotLoop::make_var_view(idx_range, update, Ionization::delta());
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &minimum_step) {
          const Real correction = delta_view(idx);
          const Real admissible_step = std::isfinite(correction) ? 1.0 : 0.0;
          minimum_step = std::min(minimum_step, admissible_step);
        });
      });
  positive_step->val = std::min(positive_step->val, local_positive_step);
  return TaskStatus::complete;
}

template TaskStatus CalculateConductionPositiveStep<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    parthenon::AllReduce<Real> *positive_step);
template TaskStatus CalculateConductionPositiveStep<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    parthenon::AllReduce<Real> *positive_step);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::ApplyConductionNewtonTemperature
//! \brief Apply a correction projected onto the global start-of-step temperature floor.
template <TransportSpecies Species>
TaskStatus
ApplyConductionNewtonTemperature(MeshData<Real> *md_base, MeshData<Real> *md,
                                 MeshData<Real> *md_u,
                                 std::shared_ptr<ConductionNewtonControl> control) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto update = riot::MakePack<Ionization::delta>(md_u);
  auto state = riot::MakePack<ConductionTemperatureVar<Species>>(md_base);
  auto iterate = riot::MakePack<Ionization::conduction_temperature_iterate>(md);
  const Real step = control->step;
  const Real temperature_floor = control->temperature_floor;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, update.GetNBlocks(), md_u, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature_view = RiotLoop::make_var_view(
            idx_range, state, ConductionTemperatureVar<Species>());
        auto iterate_view = RiotLoop::make_var_view(
            idx_range, iterate, Ionization::conduction_temperature_iterate());
        auto delta_view = RiotLoop::make_var_view(idx_range, update, Ionization::delta());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          Real &temperature = temperature_view(kji);
          const Real old_temperature = iterate_view(kji);
          // A zero step means the correction was rejected (non-finite) or the iterate is
          // already converged; the trial is then the iterate itself. Do not multiply
          // by the correction: 0 * NaN is NaN and would poison the trial state.
          const Real proposed_temperature =
              (step == 0.0) ? old_temperature : old_temperature - step * delta_view(kji);
          temperature = std::isfinite(proposed_temperature)
                            ? std::max(temperature_floor, proposed_temperature)
                            : proposed_temperature;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus ApplyConductionNewtonTemperature<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    std::shared_ptr<ConductionNewtonControl> control);
template TaskStatus ApplyConductionNewtonTemperature<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    std::shared_ptr<ConductionNewtonControl> control);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::ReplaceEnergyFromConductionFlux
//! \brief Conservatively replace the Newton energy iterate by E* - div(F).
template <TransportSpecies Species>
TaskStatus ReplaceEnergyFromConductionFlux(MeshData<Real> *md_base, MeshData<Real> *md,
                                           MeshData<Real> *md_flux_divergence) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto flux_divergence = riot::MakePack<Ionization::delta>(md_flux_divergence);
  auto newton = riot::MakePack<Ionization::conduction_energy_star>(md);
  auto state =
      riot::MakePack<ccbulk::total_material_energy, ccbulk::electron_internal_energy>(
          md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(
      IndexDomain::interior, 0, flux_divergence.GetNBlocks(), md_flux_divergence, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto energy_star = RiotLoop::make_var_view(idx_range, newton,
                                                   Ionization::conduction_energy_star());
        auto divergence =
            RiotLoop::make_var_view(idx_range, flux_divergence, Ionization::delta());
        auto electron_energy =
            RiotLoop::make_var_view(idx_range, state, ccbulk::electron_internal_energy());
        auto total_energy =
            RiotLoop::make_var_view(idx_range, state, ccbulk::total_material_energy());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real old_energy = energy_star(kji);
          const Real new_energy = old_energy - divergence(kji);
          // The conserved energies are untouched during the solve, so the update is the
          // change in the conducting species' energy.
          if constexpr (Species == TransportSpecies::Electron) {
            electron_energy(kji) = new_energy;
          }
          total_energy(kji) += new_energy - old_energy;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus ReplaceEnergyFromConductionFlux<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_flux_divergence);
template TaskStatus ReplaceEnergyFromConductionFlux<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_flux_divergence);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::AddConductionEnergyResidual
//! \brief Complete the nonlinear residual R(T) = E(T) - E* + dt div(F(T)), F = -k grad T.
//!
//! On entry md_rhs (delta) already holds the flux term dt div(F(T)) (the face
//! conductivities carry the factor dt, and the divergence includes the refinement
//! boundary flux correction); this kernel adds the local part E(T) - E* from the EOS
//! and overwrites md_rhs with the full residual R, which is the right-hand side of the
//! Newton linear system. It also stores the normalized residual R / scale used for the
//! convergence test and line search.
template <TransportSpecies Species>
TaskStatus AddConductionEnergyResidual(MeshData<Real> *md_base, MeshData<Real> *md,
                                       MeshData<Real> *md_rhs) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  auto pm = md_base->GetParentPointer();
  const auto &options = pm->packages.Get("ionization");
  const bool fully_ionized = options->Param<bool>("fully_ionized");
  // The ionization state used by the residual is in cm::ionization_zbar:
  //  * electron conduction with a Spitzer model: the conductivity kernel that always runs
  //    at the same temperature immediately before this residual (initial iterate, every
  //    line search trial) has just stored it there;
  //  * ion conduction: it is fixed by the electron temperature, which does not change
  //    during the ion step, and FillDerived has already computed it from that
  //    temperature.
  // Only electron conduction with the constant conductivity model, which never evaluates
  // it, has to compute it here.
  const ElectronThermalConductivityModel electron_model =
      ElectronConductivityModelEnumFromString(
          options->Param<std::string>("electron_conductivity_model"));
  const bool use_cached_zbar =
      (Species == TransportSpecies::Ion) ||
      (electron_model != ElectronThermalConductivityModel::Constant);
  auto &materials = pm->packages.Get("materials");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
  auto state = riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho,
                              ccmat::volume_fraction, ConductionTemperatureVar<Species>,
                              cm::ionization_zbar>(md_base);
  auto nonlinear =
      riot::MakePack<Ionization::conduction_energy_star,
                     Ionization::conduction_nonlinear_residual, Ionization::diag_loc>(md);
  auto rhs = riot::MakePack<Ionization::delta>(md_rhs);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, rhs.GetNBlocks(), md_rhs, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = state.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(state, b, nmat, eos_from_matid, nphase, eos_map);
        auto temperature_view = RiotLoop::make_var_view(
            idx_range, state, ConductionTemperatureVar<Species>());
        auto rhs_view = RiotLoop::make_var_view(idx_range, rhs, Ionization::delta());
        auto energy_star = RiotLoop::make_var_view(idx_range, nonlinear,
                                                   Ionization::conduction_energy_star());
        auto heat_capacity =
            RiotLoop::make_var_view(idx_range, nonlinear, Ionization::diag_loc());
        auto normalized_residual = RiotLoop::make_var_view(
            idx_range, nonlinear, Ionization::conduction_nonlinear_residual());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real temperature = temperature_view(kji);
          Real energy = 0.0;
          for (int m = 0; m < nmat; ++m) {
            const auto &eos = Species == TransportSpecies::Electron
                                  ? electron_eos(eos_map[m])
                                  : ion_eos(eos_map[m]);
            const auto &eosi = ion_eos(eos_map[m]);
            auto rho_view = RiotLoop::make_var_view(idx_range, state, cm::rho(m));
            auto fv_view =
                RiotLoop::make_var_view(idx_range, state, ccmat::volume_fraction(m));
            const Real rho = rho_view(kji);
            const Real volume_fraction = fv_view(kji);
            Real zbar = eosi.MeanAtomicNumber();
            if (use_cached_zbar) {
              auto zbar_view =
                  RiotLoop::make_var_view(idx_range, state, cm::ionization_zbar(m));
              zbar = zbar_view(kji);
            } else {
              // electron conduction, constant conductivity: the ionizing temperature is
              // the electron temperature being solved for
              ComputeIonizationState(eosi.MeanAtomicMass(), eosi.MeanAtomicNumber(), rho,
                                     temperature, zbar, fully_ionized);
            }
            RiotEOS::LambdaIndexerSimple lambda(zbar);
            energy += volume_fraction * rho *
                      eos.InternalEnergyFromDensityTemperature(rho, temperature, lambda);
          }
          const Real residual = rhs_view(kji) + energy - energy_star(kji);
          rhs_view(kji) = residual;
          const Real scale =
              std::max({std::abs(energy), std::abs(energy_star(kji)),
                        std::abs(heat_capacity(kji) * temperature), Real(1.e-100)});
          normalized_residual(kji) = residual / scale;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus AddConductionEnergyResidual<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_rhs);
template TaskStatus AddConductionEnergyResidual<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_rhs);

template <TransportSpecies Species>
TaskStatus SaveConductionNewtonIterate(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ConductionTemperatureVar<Species>>(md_base);
  auto newton = riot::MakePack<Ionization::conduction_temperature_iterate>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, newton.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature = RiotLoop::make_var_view(idx_range, state,
                                                   ConductionTemperatureVar<Species>());
        auto iterate = RiotLoop::make_var_view(
            idx_range, newton, Ionization::conduction_temperature_iterate());
        RiotLoop::inner(idx_range,
                        [&](const auto kji) { iterate(kji) = temperature(kji); });
      });
  return TaskStatus::complete;
}

template TaskStatus
SaveConductionNewtonIterate<TransportSpecies::Electron>(MeshData<Real> *md_base,
                                                        MeshData<Real> *md);
template TaskStatus
SaveConductionNewtonIterate<TransportSpecies::Ion>(MeshData<Real> *md_base,
                                                   MeshData<Real> *md);


//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::FinalizeConductionTimestepCriterion
//! \brief Base the next conduction timestep on the full converged Newton update.
template <TransportSpecies Species>
TaskStatus FinalizeConductionTimestepCriterion(MeshData<Real> *md_base,
                                               MeshData<Real> *md, const Real dt,
                                               const bool accumulate) {
  if constexpr (Species == TransportSpecies::Ion) return TaskStatus::complete;

  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  const auto &options = md_base->GetParentPointer()->packages.Get("ionization");
  const Real temperature_floor = options->Param<Real>("T_scale_floor");
  const Real fractional_scale = options->Param<Real>("fractional_change_scale");
  auto state =
      riot::MakePack<ccbulk::electron_temperature, Ionization::temp_tstep_criterion>(
          md_base);
  auto star = riot::MakePack<Ionization::conduction_temperature_star>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature_view =
            RiotLoop::make_var_view(idx_range, state, ccbulk::electron_temperature());
        auto criterion_view =
            RiotLoop::make_var_view(idx_range, state, Ionization::temp_tstep_criterion());
        auto temperature_star = RiotLoop::make_var_view(
            idx_range, star, Ionization::conduction_temperature_star());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real temperature = temperature_view(kji);
          const Real old_temperature = temperature_star(kji);
          const Real scale = std::max(temperature, old_temperature);
          const Real change = scale > temperature_floor
                                  ? std::abs(temperature - old_temperature) /
                                        ((scale + temperature_floor) * fractional_scale)
                                  : 0.0;
          const Real criterion = std::min(change, 2.0) / dt;
          Real &stored_criterion = criterion_view(kji);
          stored_criterion =
              accumulate ? std::max(stored_criterion, criterion) : criterion;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus FinalizeConductionTimestepCriterion<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, const Real dt, const bool accumulate);
template TaskStatus FinalizeConductionTimestepCriterion<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, const Real dt, const bool accumulate);


} // namespace Ionization
