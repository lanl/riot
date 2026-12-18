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

#include <array>
#include <vector>

#include <Kokkos_Core.hpp>
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "self_gravity/gravity_solver.hpp"
#include "variables.hpp"

namespace SelfGravity {
using namespace parthenon::driver::prelude;

// Multipole expansion of the potential about a center; lmax = 0 is the monopole
class MultipoleSolver : public GravitySolver {
 public:
  explicit MultipoleSolver(ParameterInput *pin, StateDescriptor *pkg);

  TaskID AddPotentialTasks(TaskList &tl, TaskID dep, Mesh *pmesh, int partition,
                           Real stage_time) override;

  TaskStatus ZeroRadialBins(MeshData<Real> *md);
  TaskStatus AccumulateMassMoments(MeshData<Real> *md);
  TaskStatus CalculateCenterOfMass();
  TaskStatus AccumulateEnclosedMass(MeshData<Real> *md);
  TaskStatus BuildRadialTables(MeshData<Real> *md);
  TaskStatus FillPotential(MeshData<Real> *md);

 protected:
  int nrbin_;       // Number of radial bins in the table
  Real rmax_;       // Maximum radius up to which to calculate the potential
  Real dr_;         // Bin width
  int inert_matid_; // Material excluded from gravity and center of mass calcuation
  parthenon::ParArray1D<Real> m_local_; // Per-rank binned mass
  parthenon::ParArray1D<Real> m_enc_;   // Per-rank enclosed mass
  parthenon::ParArray1D<Real> phi_rad_; // Per-rank radial potential

  bool com_update_;            // If true, center of mass is updated before binning mass
  std::array<Real, 3> center_; // Expansion center

  AllReduce<std::vector<Real>> reduce_mass_; // Reduced enclosed mass
  AllReduce<std::vector<Real>> reduce_com_;  // Total mass and its first moments
};

} // namespace SelfGravity

#endif // SELF_GRAVITY_MULTIPOLE_HPP_
