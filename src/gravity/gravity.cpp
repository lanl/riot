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
// This file was made in part with generative AI.

#include <memory>

#include <parthenon/package.hpp>

#include "gravity/gravity.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Gravity {

//----------------------------------------------------------------------------------------
//! \fn  void Gravity::Initialize
//! \brief Initializes the constant-acceleration gravity package
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  auto gravity = std::make_shared<StateDescriptor>("gravity");
  Params &params = gravity->AllParams();

  // Gravity
  int gravity_dim =
      pin->GetOrAddInteger("gravity", "gravity_dim", X2DIR - 1, // default \hat{x2} dir
                           "Direction to apply gravity, if gravity is enabled");
  params.Add("gravity_dim", gravity_dim);
  Real gravity_g =
      pin->GetOrAddReal("gravity", "gravity_g", -9.799785002124e2,
                        "Gravitational constant g, only relevant if gravity is enabled");
  params.Add("gravity_g", gravity_g);

  gravity->RegisterMeshDataSubset(
      "dudt", RiotUtils::MakePackageDudtRequirements(
                  {ccbulk::momentum::name(), ccmat::total_material_energy::name()}));

  return gravity;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Gravity::CalculateGravitySource
//! \brief Calculates source terms associated with uniform gravitational acceleration
TaskStatus CalculateGravitySource(MeshData<Real> *state, MeshData<Real> *src) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;

  if (state->NumBlocks() == 0) return TaskStatus::complete;
  auto pm = state->GetParentPointer();

  auto &grav_pkg = pm->packages.Get("gravity");
  auto gdim = grav_pkg->Param<int>("gravity_dim");
  auto gacc = grav_pkg->Param<Real>("gravity_g");

  auto vstate = riot::MakePack<ccbulk::rho, ccbulk::velocity, ccmat::rho>(state);
  auto vsrc = riot::MakePack<ccbulk::momentum, ccmat::total_material_energy>(src);
  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, vstate.GetNBlocks(), state,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv_state = RiotLoop::make_pack_view(idx_range, vstate);
        auto pv_src = RiotLoop::make_pack_view(idx_range, vsrc);
        const int nmat = vsrc.GetSize(b, ccmat::total_material_energy());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv_src(ccbulk::momentum(gdim), kji) = pv_state(ccbulk::rho(), kji) * gacc;
        });
        for (int m = 0; m < nmat; ++m) {
          auto rho = RiotLoop::make_var_view(idx_range, vstate, ccmat::rho(m));
          auto energy =
              RiotLoop::make_var_view(idx_range, vsrc, ccmat::total_material_energy(m));
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real vg = pv_state(ccbulk::velocity(gdim), kji) * gacc;
            energy(kji) = rho(kji) * vg;
          });
        }
      });

  return TaskStatus::complete;

} // CalculateGravitySource

} // namespace Gravity
