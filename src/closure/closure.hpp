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

#include <Kokkos_Core.hpp>
#include <parthenon/package.hpp>
#include <tasks/tasks.hpp>
#include <time_integration/staged_integrator.hpp>

#include "riot_limits.hpp"
#include "riot_utils/riot_utils.hpp"

namespace Closure {
using namespace parthenon::package::prelude;
using MaterialArray = std::array<Real, RiotLimits::MAX_MATERIALS>;

//! \brief Pressure and thermal relaxation can be instantaneous, finite-rate or frozen.
enum class Relaxation { equilibrium, rate, frozen };

//! \brief Direct PTE applies when pressure and temperature both equilibrate instantly.
enum class Mode { pte, relaxation };

//! \brief Apply the closure after every stage, split task and remesh, or once a cycle.
enum class Schedule { stage, cycle };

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

//! \brief Read the pressure and thermal models once during package initialization.
struct Model {
  explicit Model(ParameterInput *pin);
  Relaxation pressure, thermal;
  Schedule schedule;
  bool SeparateTemperatures() const {
    return thermal != Relaxation::equilibrium || schedule == Schedule::cycle;
  }
};

std::shared_ptr<StateDescriptor>
Initialize(ParameterInput *pin, const StateDescriptor &materials, const Model &model);

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::RelaxationMode(Mesh *pm)
//! \brief Check whether the mesh configuration uses the material relaxation equations.
inline bool RelaxationMode(Mesh *pm) {
  return pm->packages.Get("closure")->Param<Mode>("mode") == Mode::relaxation;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::OncePerCycle(Mesh *pm)
//! \brief Check whether the closure is applied once a cycle, after remesh.
inline bool OncePerCycle(Mesh *pm) {
  return pm->packages.Get("closure")->Param<Schedule>("schedule") == Schedule::cycle;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::MaterialStates(Mesh *pm)
//! \brief Check whether the fills recover each material's state from its own alpha_m,
//! rhobar_m and E_m.
inline bool MaterialStates(Mesh *pm) { return RelaxationMode(pm) || OncePerCycle(pm); }

void ApplyPTE(MeshData<Real> *md);

//! \brief The material states from the conserved variables over the interior, before
//! communication.
void FillInteriorDerived(MeshData<Real> *md, bool cycle = false);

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
//! \brief Exponential weight for finite-rate thermal relaxation. For linear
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

TaskStatus Relax(MeshData<Real> *md, const Stage stage);

//! \brief Relax over zero duration in relaxation mode, which the fills at initialization,
//! restart and remesh need.
void RelaxInstantly(MeshData<Real> *md);

//! \brief Relax over the previous step dt, once a cycle.
void RelaxCycle(MeshData<Real> *md, Real dt);

//! \brief Relax over the stage. In pte mode the closure runs in the derived fill instead.
parthenon::TaskID AddStageTask(parthenon::TaskList &tl, parthenon::TaskID dep,
                               MeshData<Real> *md, const Stage &stage);

//! \brief Check the split update and enforce any instantaneous constraint, relaxing over
//! relaxation_dt (see RiotUtils::AddOperatorSplitFinalizeTasks).
parthenon::TaskID AddPostSplitTask(parthenon::TaskList &tl, parthenon::TaskID dep,
                                   MeshData<Real> *md, Real relaxation_dt = 0.0);

//! \brief Write the material exchange sources from the stage state and fluxes.
parthenon::TaskID AddExchangeSourceTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID before_update,
                                         MeshData<Real> *umd, MeshData<Real> *u0md,
                                         int partition, Real gam0, Real gam1,
                                         Real beta_dt);

} // namespace Closure

#endif // CLOSURE_CLOSURE_HPP_
