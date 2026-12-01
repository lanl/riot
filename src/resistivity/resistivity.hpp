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
// Ohmic resistivity for CT MHD, dB/dt = -curl(eta J) with J = curl B (Heaviside-Lorentz
// units) and eta the magnetic diffusivity. The resistive EMF eta J lives on the cell
// edges, like the ideal EMF, so the update keeps div B at round-off. The dissipated
// magnetic energy becomes internal energy, since the total energy includes B^2/2.
//
// The explicit mode adds eta J to the ideal EMF in the hydro step (AddResistiveEMF). The
// implicit mode is an operator split backward Euler step (ResistiveStep).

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

// resistive_operator.cpp
TaskStatus AddResistiveEMF(MeshData<Real> *md);
TaskStatus CopyBToResistiveSolve(MeshData<Real> *md_base, MeshData<Real> *md_u,
                                 MeshData<Real> *md_rhs);
TaskStatus SetImplicitResistiveEMF(MeshData<Real> *md_u, MeshData<Real> *md_base);
} // namespace Resistivity

#endif // RESISTIVITY_RESISTIVITY_HPP_
