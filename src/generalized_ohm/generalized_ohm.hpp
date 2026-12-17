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
#ifndef GENERALIZED_OHM_GENERALIZED_OHM_HPP_
#define GENERALIZED_OHM_GENERALIZED_OHM_HPP_
// This file was made in part with generative AI.
//
// Generalized Ohm's law package, so far Ohmic resistivity for CT MHD and the electron
// heat conduction. The resistivity is dB/dt =
// -curl(eta J) with J = curl B, for B in Heaviside-Lorentz units and the factors of c
// absorbed into J and the EMF
// (J = J_HL / c, EMF = c E_HL). Throughout the package eta (and the Deta fields) is the
// magnetic diffusivity D_eta in length^2/time, not the resistivity, which in Gaussian
// units is 4 pi D_eta / c^2 (s). The resistive EMF eta J lives on the cell edges, like
// the ideal EMF, so the update keeps div B at round-off. The total energy, which includes
// B^2/2, carries the resistive Poynting flux eta J x B, so the dissipated magnetic energy
// is deposited as Ohmic heating eta J^2, in the electron energy with ionization.
//
// The explicit mode adds eta J to the ideal EMF and eta J x B to the energy flux in the
// hydro step (AddResistiveFluxes). The implicit mode is an operator split backward Euler
// step (ResistiveStep).
//
// With electron_conduction the package also has the electron heat conduction, an
// operator split backward Euler step for T_e after the B solve (ElectronConductionStep),
// solved fully nonlinearly with an optional heat flux limiter. The resistivity can be
// turned off (resistivity = false), leaving the conduction, which does not need MHD.

#include <memory>

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

namespace GeneralizedOhm {
using namespace parthenon::package::prelude;

// generalized_ohm.cpp
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin);
Real EstimateTimestepMesh(MeshData<Real> *md);
Real resistivity_iterations(MeshData<Real> *md);
parthenon::TaskCollection ResistiveStep(Mesh *pmesh, parthenon::SimTime &tm,
                                        const Real dt);

// resistivity_eta.cpp
void FillCellResistivity(MeshData<Real> *md, const IndexDomain domain);
TaskStatus FillResistivity(MeshData<Real> *md);

// resistive_operator.cpp
TaskStatus AddResistiveFluxes(MeshData<Real> *md);
TaskStatus CopyBToResistiveSolve(MeshData<Real> *md_base, MeshData<Real> *md_u,
                                 MeshData<Real> *md_rhs);
TaskStatus SetSourceEMF(MeshData<Real> *md_base, MeshData<Real> *md_rhs);
TaskStatus AddSourceRHS(MeshData<Real> *md_rhs, const Real dt);
TaskStatus SetPeltierCellFlux(MeshData<Real> *md);
TaskStatus SetRighiLeducEdges(MeshData<Real> *md);
TaskStatus SetRighiLeducVelocity(MeshData<Real> *md);
TaskStatus AddRighiLeducFluxes(MeshData<Real> *md, MeshData<Real> *md_rhs);
Real RighiLeducAdvectionTime(MeshData<Real> *md);
void SetNernstCellVelocity(MeshData<Real> *md, const int nghost);
TaskStatus SetImplicitResistiveFluxes(MeshData<Real> *md_u, MeshData<Real> *md_base);
TaskStatus UpdateResistiveEnergy(MeshData<Real> *md, const Real dt);
TaskStatus AddOhmicHeating(MeshData<Real> *md, MeshData<Real> *dudt);

// electron_conduction.cpp
bool InitializeElectronConduction(StateDescriptor *pkg, ParameterInput *pin);
Real ElectronConductionTimestep(MeshData<Real> *md);
parthenon::TaskID AddStartElectronStepTasks(parthenon::TaskList &tl,
                                            parthenon::TaskID dependency,
                                            std::shared_ptr<MeshData<Real>> &md_base);
Real RighiLeducTimestep(MeshData<Real> *md);
Real electron_conduction_iterations(MeshData<Real> *md);
Real electron_conduction_solver_iterations(MeshData<Real> *md);
parthenon::TaskCollection ElectronConductionStep(Mesh *pmesh, parthenon::SimTime &tm,
                                                 const Real dt);
} // namespace GeneralizedOhm

#endif // GENERALIZED_OHM_GENERALIZED_OHM_HPP_
