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
//! \file self_gravity.cpp
//! \brief Self-gravity package: solvers for the gravitational potential , and the
//! momentum and energy sources.

#include "self_gravity/self_gravity.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "self_gravity/gravity_solver.hpp"
#include "self_gravity/multipole.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace SelfGravity {
//----------------------------------------------------------------------------------------
//! \fn MakeSolver
//! \brief Build the gravity solver object based on user inputs
std::shared_ptr<GravitySolver> MakeSolver(const std::string &type, ParameterInput *pin,
                                          StateDescriptor *pkg) {
  if (type == "multipole") {
    return std::make_shared<MultipoleSolver>(pin, pkg);
  } else {
    PARTHENON_FAIL("Self-gravity type not recognized. This should not happen.");
  }
  return nullptr;
}

//----------------------------------------------------------------------------------------
//! \fn  void SelfGravity::Initialize
//! \brief Initializes the self-gravity package
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using pc = parthenon::constants::PhysicalConstants<parthenon::constants::CGS>;
  auto self_gravity = std::make_shared<StateDescriptor>("self_gravity");
  Params &params = self_gravity->AllParams();
  const std::string block_name = "self_gravity";

  // Units and constants
  Real four_pi_G = 4.0 * M_PI * pc::g_newt;
  if (pin->GetOrAddBoolean(block_name, "units_override", false,
                           "Override the CGS gravitational constant term (4 pi G)")) {
    four_pi_G = pin->GetOrAddReal(block_name, "four_pi_G", 1.0,
                                  "Value of 4 pi G, only used if units_override is true");
  }
  params.Add("four_pi_G", four_pi_G);

  // Check coordinates compatibility
  // TODO(AH): This requirement can probably be lifted for the multipole solver
  PARTHENON_REQUIRE(parthenon::IsCoord<parthenon::UniformCartesian>(),
                    "Self-gravity only supports UniformCartesian coordinates");

  // A material that neither sources nor feels gravity (e.g. a background standing in for
  // vacuum, which then stays static at uniform pressure), -1 for none
  params.Add("inert_matid",
             pin->GetOrAddInteger(block_name, "inert_matid", -1,
                                  "Material excluded from self-gravity (-1 for none)"));

  // Solver selection
  const auto type =
      pin->GetString(block_name, "type", {"multipole"}, "Self-gravity type");
  auto gsolver = MakeSolver(type, pin, self_gravity.get());
  params.Add("gsolver", gsolver);

  // Source term dU/dt variables
  self_gravity->RegisterMeshDataSubset(
      "dudt", RiotUtils::MakePackageDudtRequirements(
                  {ccbulk::momentum::name(), ccbulk::total_material_energy::name()}));

  return self_gravity;
}

//----------------------------------------------------------------------------------------
//! \fn void SelfGravity::ComputePotential
//! \brief Adds tasks of the selected gravity solver to the task list
void ComputePotential(TaskCollection &tc, Mesh *pmesh, Real stage_time) {
  auto gsolver = pmesh->packages.Get("self_gravity")
                     ->Param<std::shared_ptr<GravitySolver>>("gsolver");
  const int num_partitions = pmesh->DefaultNumPartitions();
  TaskID none(0);

  auto &region = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &tl = region[i];
    gsolver->AddPotentialTasks(tl, none, pmesh, i, stage_time);
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus SelfGravity::CalculateSelfGravitySource
//! \brief Calculates momentum and total energy sources due to self-gravity, summed over
//! the (non-inert) materials and phases.  The momentum source is each material's density
//! times the centered potential gradient, and the energy source uses its face mass
//! fluxes rather than rho v, so that it is consistent with the discrete mass transport.
//! These are the stage's corrected fluxes in state, the ones UpdateToNextStage applies,
//! and phi was solved from the same stage's density (base shares state's fields).
TaskStatus CalculateSelfGravitySource(MeshData<Real> *state, MeshData<Real> *base,
                                      MeshData<Real> *src) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  using TE = parthenon::TopologicalElement;

  if (state->NumBlocks() == 0) return TaskStatus::complete;
  const int ndim = state->GetParentPointer()->ndim;
  const int inert =
      state->GetParentPointer()->packages.Get("self_gravity")->Param<int>("inert_matid");

  // Pack up material densities (with their mass fluxes) and the potential
  auto vflx = riot::MakePack<ccmat::rho>(
      state, std::vector<int>{},
      std::set<parthenon::PDOpt>{parthenon::PDOpt::WithFluxes});
  auto vphi = riot::MakePack<phi>(base);

  // Pack up fields for which this package produces source terms
  auto vsrc = riot::MakePack<ccbulk::momentum, ccbulk::total_material_energy>(src);
  const int nblocks = vflx.GetNBlocks();
  if ((nblocks != vphi.GetNBlocks()) || (nblocks != vsrc.GetNBlocks()) || (nblocks == 0))
    return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, state, TE::CC);
  // Memory offsets to the "plus" neighbor in each direction, which is also the "plus"
  // face of the cell for the flux views
  const auto di = idx_space.GetDelta(X1DIR);
  const auto dj = idx_space.GetDelta(X2DIR);
  const auto dk = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        // Uniform Cartesian only (see Initialize), so one spacing per direction
        const auto &coords = vflx.GetCoordinates(b);
        const Real dx[3] = {coords.Dxc<X1DIR>(0), coords.Dxc<X2DIR>(0),
                            coords.Dxc<X3DIR>(0)};
        const decltype(di) off[3] = {di, dj, dk};

        auto pv_phi = RiotLoop::make_pack_view(idx_range, vphi);
        auto pv_src = RiotLoop::make_pack_view(idx_range, vsrc);

        RiotLoop::inner(idx_range, [&](const auto kji) {
          for (int d = 0; d < 3; d++) {
            pv_src(ccbulk::momentum(d), kji) = 0.0;
          }
          pv_src(ccbulk::total_material_energy(), kji) = 0.0;
        });
        idx_range.TeamBarrier();

        // The inert material and the void neither feel gravity nor do work against it
        const int nmat = vflx.GetSize(b, ccmat::rho());
        for (int m = 0; m < nmat; m++) {
          const int sid = vflx(b, ccmat::rho(m)).sparse_id;
          if (sid == inert) continue;

          // Momentum source: the material density times the centered potential gradient
          auto pv_m = RiotLoop::make_sparse_pack_view(idx_range, vflx, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real rho_m = std::max(pv_m(ccmat::rho(), kji), 0.0);
            for (int d = 0; d < ndim; d++) {
              pv_src(ccbulk::momentum(d), kji) -=
                  rho_m * (pv_phi(phi(), kji + off[d]) - pv_phi(phi(), kji - off[d])) /
                  (2.0 * dx[d]);
            }
          });
          idx_range.TeamBarrier();

          // Energy source: on each face, the material's mass flux times minus the
          // potential difference across the face, half to each of the two cells
          for (int d = 0; d < ndim; d++) {
            auto f = RiotLoop::make_flux_view(idx_range, vflx, X1DIR + d, ccmat::rho(m));
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real phic = pv_phi(phi(), kji);
              pv_src(ccbulk::total_material_energy(), kji) -=
                  (f(kji) * (phic - pv_phi(phi(), kji - off[d])) +
                   f(kji + off[d]) * (pv_phi(phi(), kji + off[d]) - phic)) /
                  (2.0 * dx[d]);
            });
            idx_range.TeamBarrier();
          }
        }
      });

  return TaskStatus::complete;
} // CalculateSelfGravitySource

} // namespace SelfGravity
