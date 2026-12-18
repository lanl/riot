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
#ifndef SELF_GRAVITY_MULTIPOLE_HPP_
#define SELF_GRAVITY_MULTIPOLE_HPP_
// This file was made in part with generative AI.

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "self_gravity/gravity_solver.hpp"
#include "variables.hpp"

namespace SelfGravity {
using namespace parthenon::driver::prelude;

// Abstract interface for gravity solver
class MultipoleSolver : public GravitySolver {
 public:
  explicit MultipoleSolver(ParameterInput *pin, StateDescriptor *pkg);

  TaskID AddPotentialTasks(TaskList &tl, TaskID dep, Mesh *pmesh, int partition,
                           Real stage_time);

  TaskStatus ZeroRadialBins();
  TaskStatus CalculateCenterOfMass();
  TaskStatus BuildRadialRables();

 protected:
  int nrbin_;                    // Number of radial bins in the table
  Kokkos::View<Real *> m_local_; // Thread-local binned mass
  Kokkos::View<Real *> m_enc_;   // Thread-local enclosed mass

  bool com_update_; // If true, center of mass is updated before binning mass
  std::array<Real, 3> com_coords_; // Center of mass coordinates

  AllReduce<std::vector<Real>> reduce_mass_; // Reduced mass
};

} // namespace SelfGravity

#endif // SELF_GRAVITY_MULTIPOLE_HPP_
