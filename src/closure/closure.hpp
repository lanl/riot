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

#include <memory>

#include <Kokkos_Core.hpp>
#include <parthenon/package.hpp>

namespace Closure {
using namespace parthenon::package::prelude;

// Each relaxation (velocity, pressure, thermal) is at equilibrium (tau = 0), at a finite
// rate, or frozen (tau = infinity).
enum class Relaxation { equilibrium, rate, frozen };

// pte: pressure-temperature equilibrium, one total energy per cell (the path of main).
// relaxation: any other choice, with the material equations (alpha_m, rhobar_m, E_m)
// evolved and relaxed toward p* and T*.
enum class Mode { pte, relaxation };

// Models of the pressure relaxation time tau_p: a constant, that of Pandare et al.,
// c_tau max_m h / c_s,m, and the slowest acoustic rate of layers of thickness alpha_m h
// and impedance rho_m c_s,m
enum class TauP { constant, pandare, acoustic };

// Components of the material state of relaxation mode: alpha_m (ccmat::volume_fraction),
// rhobar_m (ccmat::rho) and E_m (ccmat::total_material_energy)
namespace comp {
enum : int { alpha, rhobar, energy, size };
}

std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin,
                                            StateDescriptor *mat_pkg);

// The closure is chosen by <closure>/velocity, pressure and thermal, each equilibrium
// (the default), rate (with closure/tau_v, tau_p or tau_T) or frozen.  All three at
// equilibrium is pte mode, the path of main; anything else is relaxation mode.  These
// are the only queries of the mode: the ParameterInput forms for package setup (before
// the closure package exists), the Mesh forms at run time.
bool RelaxationMode(ParameterInput *pin);
bool RelaxationMode(Mesh *pm);

// True when each material has its own velocity (closure/velocity is not equilibrium),
// with the material momenta in ccmat::momentum.  The material velocities are not yet
// transported: Initialize requires physics/fixed_fluid, and only the drag of Relax acts
// on them.  To transport them, the hooks are (1) material momentum fluxes in
// calculate_fluxes, beside the alpha_m and E_m fluxes, (2) their stage update in
// UpdateMaterialState with the pressure force of each material, (3) E_m fluxes and work
// with v_m in place of the bulk velocity, and (4) the driver tasks of the full step for
// them; Relax, SeedState and PostCommsFillDerivedMaterial already handle v_m.
bool MaterialVelocities(ParameterInput *pin);
bool MaterialVelocities(Mesh *pm);

// The single entry point for the mixed-cell closure.
void Apply(MeshData<Real> *md, IndexDomain domain);

// The PTE closure, which Apply calls in pte mode.  In relaxation mode it is used only at
// problem generation.
void ApplyPTE(MeshData<Real> *md, IndexDomain domain);

// The low-storage Runge-Kutta stage seen by the exchange: the step dt, the register
// weights gam0 and gam1 of the stage, and the step fractions c_start and c_end at which
// the stage begins and ends
struct Stage {
  Real dt, gam0, gam1, c_start, c_end;
};

// The weight w of a relaxation with time tau over a stage.  The deviation from the
// target after the stage is (1 - w) times its value in the stage's register mix
// gam0 u0 + gam1 u1, where u1 holds the start of the step.  w = 1 - r_end / (gam0 r_start
// + gam1), with r = exp(-c dt/tau), so that a linear relaxation decays as exp(-c_end
// dt/tau), the exact rate, after every stage.
KOKKOS_INLINE_FUNCTION Real StageWeight(const Real tau, const Stage &stage) {
  const Real lambda = stage.dt / tau;
  const Real r_start = Kokkos::exp(-stage.c_start * lambda);
  const Real r_end = Kokkos::exp(-stage.c_end * lambda);
  const Real w = 1.0 - r_end / (stage.gam0 * r_start + stage.gam1);
  return Kokkos::fmin(Kokkos::fmax(w, Real(0.0)), Real(1.0));
}

// The relaxation of the material state toward p* and T* over a stage of length dt.  In
// pte mode there is nothing to relax.
TaskStatus RelaxationTask(MeshData<Real> *md, const Real dt, const Stage stage);

// relaxation mode: the stage update of alpha_m and E_m, the advection part of the
// material equations, in the low-storage form of sparse_update::UpdateToNextStage; runs
// before it, which updates rhobar_m
TaskStatus UpdateMaterialState(MeshData<Real> *umd, MeshData<Real> *u0md, const Real gam0,
                               const Real gam1, const Real beta_dt);

// relaxation mode: adds the stage change of alpha_m and E_m to ccbulk::cell_delta
TaskStatus AccumulateCellDelta(MeshData<Real> *umd, MeshData<Real> *u0md);

// relaxation mode: adds the material energy sources of a package's dudt (the TN burn) to
// E_m, after UpdateToNextStage, which has added its mass sources to rhobar_m
TaskStatus AddMaterialSources(MeshData<Real> *umd, MeshData<Real> *src,
                              const Real beta_dt);

// relaxation mode: adds a package's dudt ccmat::total_material_energy (the work of
// gravity or strength) to E_m, after UpdateToNextStage
TaskStatus AddMaterialEnergySources(MeshData<Real> *umd, MeshData<Real> *src,
                                    const Real beta_dt);

// relaxation mode with MHD: the work of the Lorentz force, shared by mass, after
// UpdateToNextStage and the constrained-transport update
TaskStatus AddMagneticWork(MeshData<Real> *umd);

// relaxation mode: deposits into the material state the energy each material received
// from the radiation, from the material temperatures of its local solve
void DepositEnergy(MeshData<Real> *md, IndexDomain domain);

// relaxation mode: seeds E_m of a block from the problem generator's material
// fields, after the PTE closure unless <regions>/apply_closure = false
void SeedState(MeshBlock *pmb, ParameterInput *pin);

// relaxation mode: derived fields from the material state, after communication
void PostCommsFillDerivedMaterial(MeshData<Real> *md);

} // namespace Closure

#endif // CLOSURE_CLOSURE_HPP_
