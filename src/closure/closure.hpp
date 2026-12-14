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
#ifndef CLOSURE_CLOSURE_HPP_
#define CLOSURE_CLOSURE_HPP_
// This file was made in part with generative AI.

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <parthenon/package.hpp>
#include <singularity-utils/root-finding-1d/root_finding.hpp>
#include <tasks/tasks.hpp>
#include <time_integration/staged_integrator.hpp>

#include "riot_limits.hpp"
#include "riot_utils/riot_utils.hpp"

namespace Closure {
using namespace parthenon::package::prelude;
using MaterialArray = std::array<Real, RiotLimits::MAX_MATERIALS>;

//! \brief Each relaxation (velocity, pressure, thermal) is at equilibrium (tau = 0), at a
//! finite rate, or frozen (tau = infinity).
enum class Relaxation { equilibrium, rate, frozen };

//! \brief pte: pressure-temperature equilibrium, one total energy per cell.
//! relaxation: any other choice, with the material equations (alpha_m, rhobar_m, E_m)
//! evolved and relaxed toward p* and T*.
enum class Mode { pte, relaxation };

//! \brief Models of the pressure relaxation time tau_p: a constant, that of Pandare et
//! al., c_tau max_m h / c_s,m, and the slowest acoustic rate of layers of thickness
//! alpha_m h and impedance rho_m c_s,m
enum class TauP { constant, pandare, acoustic };

//! \brief Models of the thermal relaxation time tau_T in a mixed cell.
enum class ThermalTimeModel { constant, conduction, scaled_acoustic, scaled_pandare };

// Components of the material state of relaxation mode: alpha_m (ccmat::volume_fraction),
// rhobar_m (ccmat::rho) and E_m (ccmat::total_material_energy)
namespace comp {
enum : int { alpha, rhobar, energy, size };
}

std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin,
                                            StateDescriptor *mat_pkg);

//----------------------------------------------------------------------------------------
//! \fn  Relaxation Closure::GetRelaxation
//! \brief Read the configured relaxation for velocity, pressure, or temperature.
inline Relaxation GetRelaxation(ParameterInput *pin, const std::string &name) {
  const std::vector<std::string> relaxation_names = {"equilibrium", "rate", "frozen"};
  const std::string choice =
      pin->GetOrAddString("closure", name, "equilibrium", relaxation_names,
                          "Relaxation of " + name + " between materials");
  if (choice == "rate") return Relaxation::rate;
  if (choice == "frozen") return Relaxation::frozen;
  return Relaxation::equilibrium;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::RelaxationMode(ParameterInput *pin)
//! \brief Check whether the input settings use the material relaxation equations.
inline bool RelaxationMode(ParameterInput *pin) {
  return !(GetRelaxation(pin, "velocity") == Relaxation::equilibrium &&
           GetRelaxation(pin, "pressure") == Relaxation::equilibrium &&
           GetRelaxation(pin, "thermal") == Relaxation::equilibrium);
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::RelaxationMode(Mesh *pm)
//! \brief Check whether the mesh configuration uses the material relaxation equations.
inline bool RelaxationMode(Mesh *pm) {
  return pm->packages.Get("closure")->Param<Mode>("mode") == Mode::relaxation;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::MaterialVelocities(ParameterInput *pin)
//! \brief Check whether the input settings use separate material velocities.
//! Separate material velocities currently require fixed_fluid.
inline bool MaterialVelocities(ParameterInput *pin) {
  return GetRelaxation(pin, "velocity") != Relaxation::equilibrium;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::MaterialVelocities(Mesh *pm)
//! \brief Check whether the mesh configuration uses separate material velocities.
inline bool MaterialVelocities(Mesh *pm) {
  return pm->packages.Get("closure")->Param<Relaxation>("velocity") !=
         Relaxation::equilibrium;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::ElectronShares
//! \brief Solve for the common electron temperature and return it or T_fail.
//! Share the energy residual by heat capacity so the shares sum to u_e.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION Real ElectronShares(const int n, const EosIndexer_t &eos_e,
                                           const LambdaIndexer_t &lambda,
                                           const Real *rhobar, const Real *alpha,
                                           const Real u_e, const Real T_guess,
                                           const Real T_fail, const Real tol, Real *s) {
  using namespace RootFinding1D;
  constexpr Real Tmin = 1e-50;
  constexpr Real Tmax = 1e20;
  auto f = [&](const Real T) {
    Real usum = 0.0;
    for (int m = 0; m < n; m++) {
      usum += rhobar[m] * eos_e[m].InternalEnergyFromDensityTemperature(
                              rhobar[m] / alpha[m], T, lambda[m]);
    }
    return usum;
  };
  const Real guess =
      ((T_guess < Tmin) || (T_guess > Tmax)) ? 0.5 * (Tmin + Tmax) : T_guess;
  Real T_e = guess;
  if (regula_falsi(f, u_e, guess, Tmin, Tmax, tol, tol, T_e) == Status::FAIL)
    T_e = T_fail;

  MaterialArray c;
  Real resid = u_e, csum = 0.0;
  for (int m = 0; m < n; m++) {
    const Real rho_m = rhobar[m] / alpha[m];
    s[m] =
        rhobar[m] * eos_e[m].InternalEnergyFromDensityTemperature(rho_m, T_e, lambda[m]);
    c[m] = rhobar[m] * eos_e[m].SpecificHeatFromDensityTemperature(rho_m, T_e, lambda[m]);
    resid -= s[m];
    csum += c[m];
  }
  for (int m = 0; m < n; m++)
    s[m] += resid * ((csum > 0.0) ? c[m] / csum : Real(1.0) / n);
  return T_e;
}

// Apply the mixed-cell closure after a radiation solve.
template <typename MaterialTemperature>
void Apply(MeshData<Real> *md, IndexDomain domain);

void ApplyPTE(MeshData<Real> *md, IndexDomain domain);

//! \brief The low-storage Runge-Kutta stage seen by the exchange: the step dt, the
//! register weights gam0 and gam1, the stage coefficient beta, and the step fractions at
//! which the stage begins and ends
struct Stage {
  Real dt, gam0, gam1, beta, c_start, c_end;
};

// Build the relaxation stage from the driver's one-based stage number.
Stage MakeStage(const parthenon::LowStorageIntegrator &integrator, int stage);

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::StageWeight
//! \brief Exponential weight for finite-rate velocity and thermal relaxation. For linear
//! decay toward a fixed target, let r(c) = exp(-c * dt / tau) be the fraction remaining.
//! The RK stage combines the prior stage and the start of the step. Choose w so that
//! (1 - w) * (gam0 * r(c_start) + gam1 * r(0)) = r(c_end), clamping w to [0, 1] if
//! needed.
KOKKOS_INLINE_FUNCTION Real StageWeight(const Real tau, const Stage &stage) {
  const Real lambda = stage.dt / tau;
  // RK34 carries the preceding register directly on its forward half steps.
  // Cancel the common exponential before it can underflow in both factors.
  if (stage.gam0 == 1.0 && stage.gam1 == 0.0 && stage.c_start > 0.0) {
    return -Kokkos::expm1(-(stage.c_end - stage.c_start) * lambda);
  }
  const Real r_start =
      stage.c_start == 0.0 ? Real(1.0) : Kokkos::exp(-stage.c_start * lambda);
  const Real r_end = Kokkos::exp(-stage.c_end * lambda);
  const Real w = 1.0 - r_end / (stage.gam0 * r_start + stage.gam1);
  return Kokkos::fmin(Kokkos::fmax(w, Real(0.0)), Real(1.0));
}

parthenon::TaskCollection
FixedFluidRelaxationTasks(Mesh *pm, Real dt,
                          std::initializer_list<RiotUtils::FixedFluidTask> sources = {});

TaskStatus Relax(MeshData<Real> *md, const Stage stage);

// Use the stage densities before UpdateToNextStage advances them. Only the
// explicit resistive correction also delays the face-field update.
parthenon::TaskID AddMaterialUpdateTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID before_update,
                                         parthenon::TaskID &field_deps,
                                         MeshData<Real> *umd, MeshData<Real> *u0md,
                                         Real gam0, Real gam1, Real beta_dt,
                                         bool do_explicit_resistivity);

parthenon::TaskID AddMaterialSourceTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID update,
                                         parthenon::TaskID update_b, MeshData<Real> *umd,
                                         MeshData<Real> *u0md, int partition,
                                         Real beta_dt);

// Seeds E_m of a block from the problem generator's material
// fields, after the PTE closure unless <regions>/apply_closure = false
void SeedState(MeshBlock *pmb, ParameterInput *pin);

// Derived fields from the material state, after communication
void PostCommsFillDerivedMaterial(MeshData<Real> *md);

} // namespace Closure

#endif // CLOSURE_CLOSURE_HPP_
