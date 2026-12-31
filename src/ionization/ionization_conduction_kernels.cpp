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
#include <array>
#include <cmath>
#include <limits>
#include <memory>

#include <parthenon/package.hpp>
#include <utils/error_checking.hpp>

#include <singularity-eos/eos/eos.hpp>

#include "ionization.hpp"
#include "ionization/conduction_solver.hpp"
#include "ionization_base.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Ionization {

using RiotLimits::MAX_MATERIALS;

//! Face coefficients of the conduction operator from the cell coefficients, shared by
//! the electron and ion conduction (only the temperature differs): D, the arithmetic
//! mean 0.5 (Dcell_low + Dcell_high), for the flux F = -D grad(T), and the
//! conductivity-response terms Dresponse_{low,high} = 0.5 Dcell_dT grad(T) of the
//! Jacobian.
//!
//! With the electron flux limiter, both are multiplied by the face factor
//! L = 1 / (1 + s), s = D |grad T| / Q, Q = dt f q_fs (the face mean of the
//! free-streaming flux q_fs = n_e k T_e (k T_e / m_e)^(1/2), dt folded in as in D), which
//! limits |F| to f q_fs. L is evaluated at the start-of-step temperature of each solve
//! (conduction_update_flux_limiter), with n_e from the ionization state the coefficient
//! kernel has just stored at that temperature, and held fixed during the Newton
//! iteration, so the solve stays a nonlinear diffusion problem and the Jacobian above
//! remains exact for it.
template <TransportSpecies Species>
void ComputeConductionFaceCoefficients(MeshData<Real> *md, MeshData<Real> *md_out,
                                       const Real dt) {
  using TE = parthenon::TopologicalElement;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  using temperature_t = ConductionTemperatureVar<Species>;

  auto pm = md->GetParentPointer();
  const auto &options = pm->packages.Get("ionization");
  const bool limit = Species == TransportSpecies::Electron &&
                     options->Param<bool>("electron_flux_limiter");
  const bool update_limiter =
      limit && options->Param<bool>("conduction_update_flux_limiter");
  const Real flux_limiter = options->Param<Real>("electron_flux_limit_fraction");
  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
  auto v = riot::MakePack<temperature_t, Ionization::Dcell, Ionization::Dcell_dT, cm::rho,
                          ccmat::rho, ccmat::volume_fraction, cm::ionization_zbar>(md);
  // flux_limiter_factor is only registered, and only viewed below, with the limiter
  auto v_out =
      riot::MakePack<Ionization::D, Ionization::Dresponse_low, Ionization::Dresponse_high,
                     Ionization::flux_limiter_factor>(md_out);
  const int nblocks = v.GetNBlocks();
  const int ndim = pm->ndim;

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
          // Fill the face coefficients, with face_factor(kji, D, grad T) the limiter
          // factor of each face
          auto fill = [&](const auto &face_factor) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const auto [k, j, i] = idx_range.GetKJI(kji);
              const Real d_mean = 0.5 * (d_cell(kji) + d_cell(kji - dd));
              const Real temperature_gradient =
                  (temperature(kji) - temperature(kji - dd)) /
                  coords.Dxc(dim + 1, k, j, i);
              const Real factor = face_factor(kji, d_mean, temperature_gradient);
              d_face(kji) = factor * d_mean;
              response_high(kji) = factor * 0.5 * d_cell_dt(kji) * temperature_gradient;
              response_low(kji) =
                  factor * 0.5 * d_cell_dt(kji - dd) * temperature_gradient;
            });
          };
          if (!limit) {
            fill([](const auto, const Real, const Real) { return Real(1.0); });
            return;
          }
          auto limiter = RiotLoop::make_var_view(idx_range, v_out, te,
                                                 Ionization::flux_limiter_factor());
          if (!update_limiter) {
            fill([&](const auto kji, const Real, const Real) { return limiter(kji); });
            return;
          }
          const int nmat = v.GetSize(b, ccmat::rho());
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
          // free-streaming electron heat flux of a cell
          auto free_streaming_flux = [&](const auto kji) {
            Real ne = 0.0;
            for (int m = 0; m < nmat; ++m) {
              auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
              auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
              auto zbar_m = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
              const Real mi =
                  CouplingModelConstants::amu * ion_eos(eos_map[m]).MeanAtomicMass();
              ne += fvm(kji) * rhom(kji) / mi * zbar_m(kji);
            }
            const Real kT = CouplingModelConstants::kberg * temperature(kji);
            return ne * kT * std::sqrt(kT / CouplingModelConstants::me);
          };
          fill([&](const auto kji, const Real d_mean, const Real temperature_gradient) {
            const Real q_face =
                0.5 * dt * flux_limiter *
                (free_streaming_flux(kji) + free_streaming_flux(kji - dd));
            // no free electrons: no conductive flux
            const Real factor =
                q_face > 0.0
                    ? 1.0 / (1.0 + d_mean * std::abs(temperature_gradient) / q_face)
                    : 0.0;
            limiter(kji) = factor;
            return factor;
          });
        });
  }
}

namespace {
// conductivity laws and material mixing rules of ConductionCoefficients
enum class Law { Constant, SpitzerHarm, Braginskii };
enum class Mixing { Arithmetic, Harmonic, ElectronDensity };

//----------------------------------------------------------------------------------------
// Conduction coefficients of the given species at its current temperature T, shared by
// the electron and ion conduction. For every material m of a cell it evaluates the
// conductivity k_m at T and mixes it over the materials into Dcell = dt k (dt folded in):
//  * the conductivity law: constant, Spitzer-Harm (electrons) or Braginskii (ions);
//  * the mixing rule: volume-fraction arithmetic (all constant models and the ions),
//    volume-fraction harmonic, or weighted by the free-electron density (electrons);
//  * the ionization state: for electron conduction it follows T and is evaluated here
//    (and left in cm::ionization_zbar, as FillDerived would, for the residual); for ion
//    conduction it is fixed by the electron temperature (FillDerived's value).
//
// With linearize = true it also provides everything the Newton solve needs at T, all
// from the same second evaluation point (OneSidedDifferencePoint for electrons, which
// also resolves ionization fronts, OneSidedDifferenceStep for ions):
//  * Dcell_dT, the one-sided temperature derivative of Dcell;
//  * diag_loc = sum_m f_m rho_m c_v,m, the local heat capacity of the species: the
//    one-sided slope of its EOS energy, or the EOS heat capacity if that is not positive;
//  * the face coefficients D and Dresponse_{low,high}, with the electron flux limiter
//    if enabled (ComputeConductionFaceCoefficients).
// linearize = false (electrons, explicit timestep control) gives only Dcell, the
// ionization state, and the EOS electron heat capacity in diag_loc.
template <TransportSpecies Species>
TaskStatus ConductionCoefficients(MeshData<Real> *md, MeshData<Real> *md_out,
                                  const Real dt, const bool linearize) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  constexpr bool electron = Species == TransportSpecies::Electron;
  using temperature_t = ConductionTemperatureVar<Species>;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  Law law = Law::Constant;
  Mixing mixing = Mixing::Arithmetic;
  Real k_const = 0.0;
  if constexpr (electron) {
    using Model = ElectronThermalConductivityModel;
    const Model model = options->Param<Model>("electron_conductivity_model_type");
    law = model == Model::Constant ? Law::Constant : Law::SpitzerHarm;
    mixing = model == Model::SpitzerVolumeAverageHarmonic ? Mixing::Harmonic
             : model == Model::SpitzerElectronNumberDensityAverage
                 ? Mixing::ElectronDensity
                 : Mixing::Arithmetic;
    k_const = options->Param<Real>("electron_conductivity");
  } else {
    using Model = IonThermalConductivityModel;
    const Model model = options->Param<Model>("ion_conductivity_model_type");
    law = model == Model::Braginskii ? Law::Braginskii : Law::Constant;
    k_const = options->Param<Real>("ion_conductivity");
  }
  const CoulombLogarithmKind logKind =
      options->Param<CoulombLogarithmKind>("coulomb_logarithm_kind");
  const Real zbar_floor = options->Param<Real>("zbar_floor");
  const Real ion_number_density_floor = options->Param<Real>("ion_number_density_floor");
  const bool fully_ionized = options->Param<bool>("fully_ionized");

  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v = riot::MakePack<
      cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::electron_temperature,
      ccbulk::temperature, Ionization::ion_conduction_temperature, cm::ionization_zbar,
      ccmat::volume_fraction, ccbulk::electron_number_density, Ionization::Dcell,
      Ionization::Dcell_dT, Ionization::conduction_temperature_star>(md);
  auto v_diag = riot::MakePack<Ionization::diag_loc>(md_out);
  const int nblocks = v.GetNBlocks();

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        auto d_cell = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell());
        auto d_cell_dt = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell_dT());
        auto temperature = RiotLoop::make_var_view(idx_range, v, temperature_t());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        // the other species' temperature, an input of the conductivity
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        auto tstar = RiotLoop::make_var_view(idx_range, v,
                                             Ionization::conduction_temperature_star());
        auto ccbulk_ne =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_number_density());
        auto diag = RiotLoop::make_var_view(idx_range, v_diag, Ionization::diag_loc());

        for (int m = 0; m < nmat; ++m) {
          auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          auto zbar_m = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          const auto &eos_species =
              electron ? electron_eos(eos_map[m]) : ion_eos(eos_map[m]);
          const Real mu_m = ion_eos(eos_map[m]).MeanAtomicMass();
          const Real znuc_m = ion_eos(eos_map[m]).MeanAtomicNumber();
          const Real mi = CouplingModelConstants::amu * mu_m;
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real ni = rhom(kji) / mi;
            const Real T = temperature(kji);
            Real zbar = znuc_m;
            // A plain if (on a constant): CUDA does not allow an extended lambda to
            // capture a variable (fully_ionized) first inside an if constexpr.
            if (electron) {
              ComputeIonizationState(mu_m, znuc_m, rhom(kji), T, zbar, fully_ionized);
              zbar_m(kji) = zbar;
            } else {
              zbar = zbar_m(kji);
            }
            // conductivity of the material at temperature t and ionization state z
            auto conductivity = [&](const Real t, const Real z) {
              if (law == Law::SpitzerHarm) {
                return SpitzerHarmConductivity(t, tion(kji), z * ni, ni, mi, z, logKind,
                                               zbar_floor, ion_number_density_floor);
              } else if (law == Law::Braginskii) {
                return BraginskiiConductivity(tele(kji), z * ni, t, ni, mi, z, zbar_floor,
                                              ion_number_density_floor);
              }
              return k_const;
            };
            const Real nem = zbar * ni;
            const Real k_mat = conductivity(T, zbar);
            // Material average of the conductivity: inverse (harmonic, inverted after
            // the material loop), volume fraction (arithmetic), or electron density
            // weighted. dt is folded into the coefficient.
            if (mixing == Mixing::Harmonic) {
              d_cell(kji) =
                  (m == 0) ? (fvm(kji) / k_mat) : (d_cell(kji) + fvm(kji) / k_mat);
            } else if (mixing == Mixing::Arithmetic) {
              d_cell(kji) = (m == 0) ? (dt * fvm(kji) * k_mat)
                                     : (d_cell(kji) + dt * fvm(kji) * k_mat);
            } else {
              d_cell(kji) =
                  (m == 0) ? (dt * fvm(kji) * nem * k_mat / ccbulk_ne(kji))
                           : (d_cell(kji) + dt * fvm(kji) * nem * k_mat / ccbulk_ne(kji));
            }
            if (!linearize) return;

            // Second point of the one-sided temperature differences
            Real tB, zB;
            if (electron) {
              OneSidedDifferencePoint(mu_m, znuc_m, rhom(kji), T, tstar(kji), zbar,
                                      fully_ionized, tB, zB);
            } else {
              tB = T + OneSidedDifferenceStep(T, tstar(kji), 1.e-3);
              zB = zbar;
            }
            if (law == Law::Constant) {
              d_cell_dt(kji) = (m == 0) ? 0.0 : d_cell_dt(kji);
            } else {
              const Real kB = conductivity(tB, zB);
              if (mixing == Mixing::Harmonic) {
                const Real inverse_k_derivative = (1.0 / kB - 1.0 / k_mat) / (tB - T);
                d_cell_dt(kji) = (m == 0)
                                     ? fvm(kji) * inverse_k_derivative
                                     : d_cell_dt(kji) + fvm(kji) * inverse_k_derivative;
              } else if (mixing == Mixing::Arithmetic) {
                const Real k_derivative = (kB - k_mat) / (tB - T);
                d_cell_dt(kji) = (m == 0) ? dt * fvm(kji) * k_derivative
                                          : d_cell_dt(kji) + dt * fvm(kji) * k_derivative;
              } else {
                const Real weighted_derivative = (zB * ni * kB - nem * k_mat) / (tB - T);
                d_cell_dt(kji) =
                    (m == 0) ? dt * fvm(kji) * weighted_derivative / ccbulk_ne(kji)
                             : d_cell_dt(kji) +
                                   dt * fvm(kji) * weighted_derivative / ccbulk_ne(kji);
              }
            }

            // Heat capacity of the species in the material over the same interval (the
            // slope of its EOS energy the next Newton step sees, evaluated as in the
            // residual), with the EOS heat capacity as the fallback if the difference is
            // not positive.
            const auto [k, j, i] = idx_range.GetKJI(kji);
            RiotEOS::LambdaIndexerSimple lambda_A(zbar);
            RiotEOS::LambdaIndexerSimple lambda_B(zB);
            const Real eA =
                eos_species.InternalEnergyFromDensityTemperature(rhom(kji), T, lambda_A);
            const Real eB =
                eos_species.InternalEnergyFromDensityTemperature(rhom(kji), tB, lambda_B);
            Real cvm = (eB - eA) / (tB - T);
            if (!(cvm > 0.0) || !std::isfinite(cvm)) {
              RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
              cvm =
                  eos_species.SpecificHeatFromDensityTemperature(rhom(kji), T, lambda[m]);
            }
            diag(kji) = (m == 0) ? rhom(kji) * cvm * fvm(kji)
                                 : diag(kji) + rhom(kji) * cvm * fvm(kji);
          });
          idx_range.TeamBarrier();
        } // nmat

        // Finalize the harmonic average
        if (mixing == Mixing::Harmonic) {
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real inverse_average = d_cell(kji);
            d_cell(kji) = dt / inverse_average;
            if (linearize) {
              d_cell_dt(kji) = -dt * d_cell_dt(kji) / (inverse_average * inverse_average);
            }
          });
        }

        // EOS electron heat capacity per unit volume, with the ionization state at this
        // temperature (explicit timestep control)
        if (!linearize) {
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
            Real heat_capacity = 0.0;
            for (int m = 0; m < nmat; ++m) {
              auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
              auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
              heat_capacity += fvm(kji) * rhom(kji) *
                               electron_eos(eos_map[m])
                                   .SpecificHeatFromDensityTemperature(
                                       rhom(kji), tele(kji), lambda[m]);
            }
            diag(kji) = heat_capacity;
          });
        }
      });

  if (linearize) ComputeConductionFaceCoefficients<Species>(md, md_out, dt);
  return TaskStatus::complete;
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateElectronThermalDiffusionCoefficient
//! \brief Electron conduction coefficients for the Newton solve at the current electron
//! temperature (see ConductionCoefficients).
TaskStatus CalculateElectronThermalDiffusionCoefficient(MeshData<Real> *md,
                                                        MeshData<Real> *md_out,
                                                        const Real dt) {
  return ConductionCoefficients<TransportSpecies::Electron>(md, md_out, dt, true);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateElectronCellDiffusionCoefficient
//! \brief Only the cell coefficient Dcell = dt k_e and the electron heat capacity
//! diag_loc = sum_m f_m rho_m c_v,e,m (for explicit timestep control).
TaskStatus CalculateElectronCellDiffusionCoefficient(MeshData<Real> *md, const Real dt) {
  return ConductionCoefficients<TransportSpecies::Electron>(md, md, dt, false);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateIonThermalDiffusionCoefficient
//! \brief Ion conduction coefficients for the Newton solve at the current ion
//! temperature (see ConductionCoefficients).
TaskStatus CalculateIonThermalDiffusionCoefficient(MeshData<Real> *md,
                                                   MeshData<Real> *md_out,
                                                   const Real dt) {
  return ConductionCoefficients<TransportSpecies::Ion>(md, md_out, dt, true);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::SaveConductionNewtonState
//! \brief Save the beginning-of-step temperature T* and initialize the Newton iterate.
//!
//! The beginning-of-step energy E* needs no copy: the energies in the state are not
//! touched until the solve has converged (ReplaceEnergyFromConductionFlux), so they are
//! E* throughout the solve.
template <TransportSpecies Species>
TaskStatus SaveConductionNewtonState(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;

  auto state = riot::MakePack<ConductionTemperatureVar<Species>>(md_base);
  auto newton = riot::MakePack<Ionization::conduction_temperature_star,
                               Ionization::conduction_temperature_iterate>(md);

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, newton.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature_view = RiotLoop::make_var_view(
            idx_range, state, ConductionTemperatureVar<Species>());
        auto temperature_star = RiotLoop::make_var_view(
            idx_range, newton, Ionization::conduction_temperature_star());
        auto temperature_iterate = RiotLoop::make_var_view(
            idx_range, newton, Ionization::conduction_temperature_iterate());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real temperature = temperature_view(kji);
          temperature_star(kji) = temperature;
          temperature_iterate(kji) = temperature;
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
//! \fn  TaskStatus Ionization::ApplyConductionNewtonTemperature
//! \brief Set the trial temperature T = T_iterate - step delta (interior cells), floored
//! at the global start-of-step temperature minimum.
template <TransportSpecies Species>
TaskStatus
ApplyConductionNewtonTemperature(MeshData<Real> *md_base, MeshData<Real> *md,
                                 MeshData<Real> *md_u,
                                 std::shared_ptr<ConductionNewtonControl> control) {
  using TE = parthenon::TopologicalElement;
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
//! \brief Conservatively replace the conducting species' energy E* by E* - div(F).
template <TransportSpecies Species>
TaskStatus ReplaceEnergyFromConductionFlux(MeshData<Real> *md_base, MeshData<Real> *md,
                                           MeshData<Real> *md_flux_divergence) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto flux_divergence = riot::MakePack<Ionization::delta>(md_flux_divergence);
  auto state = riot::MakePack<ccbulk::total_material_energy, ccbulk::internal_energy,
                              ccbulk::electron_internal_energy>(md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(
      IndexDomain::interior, 0, flux_divergence.GetNBlocks(), md_flux_divergence, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, state);
        auto divergence =
            RiotLoop::make_var_view(idx_range, flux_divergence, Ionization::delta());
        auto electron_energy =
            RiotLoop::make_var_view(idx_range, state, ccbulk::electron_internal_energy());
        auto total_energy =
            RiotLoop::make_var_view(idx_range, state, ccbulk::total_material_energy());
        auto internal_energy =
            RiotLoop::make_var_view(idx_range, state, ccbulk::internal_energy());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real old_energy = ConductionEnergy<Species>(pv, kji);
          const Real new_energy = old_energy - divergence(kji);
          // The conserved energies are untouched during the solve, so the update is the
          // change in the conducting species' energy. The bulk internal energy, from
          // which the ion energy (and so E* of the next retry substep, before FillDerived
          // runs again) is formed, changes by the same amount.
          if constexpr (Species == TransportSpecies::Electron) {
            electron_energy(kji) = new_energy;
          }
          total_energy(kji) += new_energy - old_energy;
          internal_energy(kji) += new_energy - old_energy;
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
//! conductivities carry the factor dt, and the coarse/fine flux-correction exchange has
//! made the divergence conservative across refinement levels); this kernel adds the local
//! part E(T) - E* from the EOS and overwrites md_rhs with the full residual R, which is
//! the right-hand side of the Newton linear system. It also stores the normalized
//! residual R / scale used for the convergence test and line search.
template <TransportSpecies Species>
TaskStatus AddConductionEnergyResidual(MeshData<Real> *md_base, MeshData<Real> *md,
                                       MeshData<Real> *md_rhs) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  auto pm = md_base->GetParentPointer();
  // The ionization state used by the residual is in cm::ionization_zbar: for electron
  // conduction the coefficient kernel, which always runs at the same temperature
  // immediately before this residual (initial iterate, every line search trial), has just
  // stored it there; for ion conduction it is fixed by the electron temperature, which
  // does not change during the ion step, and FillDerived has already computed it.
  auto &materials = pm->packages.Get("materials");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
  // E* is the species energy in the state, which is not touched during the solve
  auto state = riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho,
                              ccmat::volume_fraction, ConductionTemperatureVar<Species>,
                              cm::ionization_zbar, ccbulk::electron_internal_energy,
                              ccbulk::internal_energy>(md_base);
  auto nonlinear =
      riot::MakePack<Ionization::conduction_nonlinear_residual, Ionization::diag_loc>(md);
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
        auto pv = RiotLoop::make_pack_view(idx_range, state);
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
            auto rho_view = RiotLoop::make_var_view(idx_range, state, cm::rho(m));
            auto fv_view =
                RiotLoop::make_var_view(idx_range, state, ccmat::volume_fraction(m));
            auto zbar_view =
                RiotLoop::make_var_view(idx_range, state, cm::ionization_zbar(m));
            const Real rho = rho_view(kji);
            const Real volume_fraction = fv_view(kji);
            const Real zbar = zbar_view(kji);
            RiotEOS::LambdaIndexerSimple lambda(zbar);
            energy += volume_fraction * rho *
                      eos.InternalEnergyFromDensityTemperature(rho, temperature, lambda);
          }
          const Real energy_star = ConductionEnergy<Species>(pv, kji);
          const Real residual = rhs_view(kji) + energy - energy_star;
          rhs_view(kji) = residual;
          const Real scale =
              std::max({std::abs(energy), std::abs(energy_star),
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

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::SaveConductionNewtonIterate
//! \brief Store the accepted line-search trial as the Newton iterate.
template <TransportSpecies Species>
TaskStatus SaveConductionNewtonIterate(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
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
//! \fn  TaskStatus Ionization::LoadIonConductionTemperature
//! \brief Fill the ion conduction temperature with the bulk (ion) temperature (all
//! cells) at the start of an ion conduction step.
TaskStatus LoadIonConductionTemperature(MeshData<Real> *md_base) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state =
      riot::MakePack<ccbulk::temperature, Ionization::ion_conduction_temperature>(
          md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto bulk = RiotLoop::make_var_view(idx_range, state, ccbulk::temperature());
        auto work = RiotLoop::make_var_view(idx_range, state,
                                            Ionization::ion_conduction_temperature());
        RiotLoop::inner(idx_range, [&](const auto kji) { work(kji) = bulk(kji); });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::StoreConductionStepStartTemperature
//! \brief Keep the electron temperature at the start of the (full) conduction step in
//! temp_tstep_criterion, which nothing else reads until the step has completed.
TaskStatus StoreConductionStepStartTemperature(MeshData<Real> *md_base) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state =
      riot::MakePack<ccbulk::electron_temperature, Ionization::temp_tstep_criterion>(
          md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature =
            RiotLoop::make_var_view(idx_range, state, ccbulk::electron_temperature());
        auto start =
            RiotLoop::make_var_view(idx_range, state, Ionization::temp_tstep_criterion());
        RiotLoop::inner(idx_range,
                        [&](const auto kji) { start(kji) = temperature(kji); });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::FinalizeConductionTimestepCriterion
//! \brief Base the next conduction timestep (relative control) on the change of the
//! electron temperature over the whole conduction step of length dt, whether or not it
//! was completed in retry substeps. On entry temp_tstep_criterion holds the start-of-step
//! temperature (StoreConductionStepStartTemperature); it is replaced by the criterion.
TaskStatus FinalizeConductionTimestepCriterion(MeshData<Real> *md_base, const Real dt) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  const auto &options = md_base->GetParentPointer()->packages.Get("ionization");
  const Real temperature_floor = options->Param<Real>("T_scale_floor");
  const Real fractional_scale = options->Param<Real>("fractional_change_scale");
  auto state =
      riot::MakePack<ccbulk::electron_temperature, Ionization::temp_tstep_criterion>(
          md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature_view =
            RiotLoop::make_var_view(idx_range, state, ccbulk::electron_temperature());
        auto criterion_view =
            RiotLoop::make_var_view(idx_range, state, Ionization::temp_tstep_criterion());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real temperature = temperature_view(kji);
          const Real old_temperature = criterion_view(kji);
          const Real scale = std::max(temperature, old_temperature);
          const Real change = scale > temperature_floor
                                  ? std::abs(temperature - old_temperature) /
                                        ((scale + temperature_floor) * fractional_scale)
                                  : 0.0;
          criterion_view(kji) = std::min(change, 2.0) / dt;
        });
      });
  return TaskStatus::complete;
}

} // namespace Ionization
