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
#ifndef RESISTIVITY_RESISTIVITY_HPP_
#define RESISTIVITY_RESISTIVITY_HPP_
// This file was made in part with generative AI.
//
// Ohmic resistivity for CT MHD, dB/dt = -curl(eta J) with J = curl B, for B in
// Heaviside-Lorentz units and the factors of c absorbed into J and the EMF
// (J = J_HL / c, EMF = c E_HL). Throughout the package eta (and the Deta fields) is the
// magnetic diffusivity D_eta in length^2/time, not the resistivity, which in Gaussian
// units is 4 pi D_eta / c^2 (s). The resistive EMF eta J lives on the cell edges, like
// the ideal EMF, so the update keeps div B at round-off. The total energy, which includes
// B^2/2, carries the resistive Poynting flux eta J x B, so the dissipated magnetic energy
// is deposited as Ohmic heating eta J^2.
//
// The explicit mode adds eta J to the ideal EMF and eta J x B to the energy flux in the
// hydro step (AddResistiveFluxes). The implicit mode is an operator split backward Euler
// step (ResistiveStep).

#include <memory>

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

namespace Resistivity {
using namespace parthenon::package::prelude;

// resistivity.cpp
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin);
Real EstimateTimestepMesh(MeshData<Real> *md);
Real resistivity_iterations(MeshData<Real> *md);
parthenon::TaskCollection ResistiveStep(Mesh *pmesh, parthenon::SimTime &tm,
                                        const Real dt);

// resistivity_eta.cpp
void FillCellResistivity(MeshData<Real> *md, const IndexDomain domain);
TaskStatus FillResistivity(MeshData<Real> *md);
TaskStatus AddImplicitMaterialHeating(MeshData<Real> *md);
TaskStatus ExplicitCorrection(MeshData<Real> *md, MeshData<Real> *src,
                              MeshData<Real> *ion_src);

// resistive_operator.cpp
TaskStatus AddResistiveFluxes(MeshData<Real> *md);
TaskStatus CopyBToResistiveSolve(MeshData<Real> *md_base, MeshData<Real> *md_u,
                                 MeshData<Real> *md_rhs);
TaskStatus SetImplicitResistiveFluxes(MeshData<Real> *md_u, MeshData<Real> *md_base);
TaskStatus UpdateResistiveEnergy(MeshData<Real> *md, const Real dt);
} // namespace Resistivity

#endif // RESISTIVITY_RESISTIVITY_HPP_
