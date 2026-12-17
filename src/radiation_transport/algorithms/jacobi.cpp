//========================================================================================
// (C) (or copyright) 2023-2026. Triad National Security, LLC. All rights reserved.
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

// C++ headers
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

// Parthenon headers
#include <amr_criteria/refinement_package.hpp>
#include <globals.hpp>
#include <parthenon/package.hpp>
#include <prolong_restrict/prolong_restrict.hpp>

// Singularity headers
#include <singularity-eos/eos/eos.hpp>

// Riot headers
#include "closure/closure.hpp"
#include "closure/deposit.hpp"
#include "closure/pte_closure.hpp"
#include "hydro/hydro.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/opacity_models.hpp"
#include "radiation_transport/algorithms/jacobi.hpp"
#include "radiation_transport/algorithms/radiation_bcs.hpp"
#include "radiation_transport/algorithms/radiation_init.hpp"
#include "radiation_transport/algorithms/radiation_shared.hpp"
#include "radiation_transport/angular_grids/angular_grid_utils.hpp"
#include "radiation_transport/angular_grids/geodesic_grid.hpp"
#include "radiation_transport/angular_grids/latlon_grid.hpp"
#include "riot_driver.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "riot_utils/sparse_update.hpp"

using namespace parthenon::package::prelude;

namespace Jacobi {
const std::string pkg_name = "jacobi";
const std::string input_block =
    std::string(RadiationShared::radiation_block) + "/" + pkg_name;

// Convergence test furthest from its target in the latest iteration (group -1 for the
// global test): its residual and threshold, and its estimated error, target and the
// contraction rate behind the estimate
struct ConvergenceStatus {
  Real residual = std::numeric_limits<Real>::infinity();
  Real threshold = 0.0;
  Real error = std::numeric_limits<Real>::infinity();
  Real target = 0.0;
  Real rate = std::numeric_limits<Real>::infinity();
  bool estimated = false;
  int group = -1;
};

//----------------------------------------------------------------------------------------
//! \fn  void Jacobi::Initialize
//! \brief Initializes the Jacobi package
// NOTE(@pdmullen): The Jacobi TRT algorithm formulation here is largely adapted from
// Jiang (2021), ApJS, 253, 2, "An Implicit Finite Volume Scheme to Solve the
// Time-dependent Radiation Transport Equation Based on Discrete Ordinates", adapted to
// multiple material frameworks
template <class temperature>
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin,
                                            StateDescriptor *materials) {
  auto jacobi_pkg = std::make_shared<StateDescriptor>(pkg_name);
  namespace ccrad = cell_variables::cell_averaged::rad;
  Params &params = jacobi_pkg->AllParams();

  // Algorithm-shared parameters (CFL, units, coupling, angular mesh, groups)
  const auto shared = RadiationShared::AddSharedParams(pin, materials, params);
  const int nangles = shared.nangles;
  const int ngroups = shared.ngroups;

  // Algorithm-shared Boundary Conditions (default, drive, reflecting)
  RadiationBC::EnrollRadiationBC(jacobi_pkg.get(), pin, params);

  // Algorithm-shared Initializations (none, zero, thermal)
  RadiationInit::EnrollRadiationInit<temperature>(jacobi_pkg.get(), pin, params);

  // User-Defined Metadata Flags
  auto MetadataJacobi = jacobi_pkg->GetMetadataFlag();
  auto MetadataOperatorSplit = Metadata::GetUserFlag("OperatorSplit");

  // Jacobi iteration limit
  params.Add("niter_limit",
             pin->GetOrAddInteger(input_block, "niter_limit", 1000,
                                  "Maximum #iter permitted for Jacobi integration"));

  // Retired convergence parameters
  PARTHENON_REQUIRE(!pin->DoesParameterExist(input_block, "err_thr"),
                    input_block + "/err_thr has been renamed err_thr_global.");
  PARTHENON_REQUIRE(!pin->DoesParameterExist(input_block, "per_group_residual"),
                    input_block +
                        "/per_group_residual has been removed; set err_thr_group to "
                        "enable the per-group tests.");

  // Convergence thresholds: the relative residual of the global test (and, if
  // err_thr_group is set, of every group) must fall below err_thr_global (err_thr_group),
  // and if err_step_global (err_step_group) is positive, its estimated error must also
  // fall below that fraction of its change over the time step
  const Real err_thr_global = pin->GetOrAddReal(
      input_block, "err_thr_global", 1.0e-8,
      "Convergence threshold of the Jacobi solve: the relative residual must fall below "
      "it and, if err_step_global > 0, it floors the target of the estimated error.");
  params.Add("err_thr_global", err_thr_global);
  const Real err_thr_group = pin->GetOrAddReal(
      input_block, "err_thr_group", std::numeric_limits<Real>::max(),
      "Per-group counterpart of err_thr_global, requiring every group's own relative "
      "residual to fall below it (so a low-energy but important group is not masked by "
      "the global test). Off by default.");
  params.Add("err_thr_group", err_thr_group);
  params.Add("err_step_global",
             pin->GetOrAddReal(
                 input_block, "err_step_global", 0.5,
                 "If positive, additionally require the estimated remaining error, "
                 "rho/(1-rho)*residual with rho the contraction rate of the residuals, "
                 "to be below this fraction of the change in intensity over the time "
                 "step, or below err_thr_global."));
  const Real err_step_group = pin->GetOrAddReal(
      input_block, "err_step_group", 0.0,
      "Per-group counterpart of err_step_global, from every group's own contraction "
      "rate and step change, floored at err_thr_group (which must be set). Off by "
      "default.");
  PARTHENON_REQUIRE(err_step_group == 0.0 ||
                        err_thr_group < std::numeric_limits<Real>::max(),
                    "radiation_transport/jacobi/err_step_group requires err_thr_group!");
  params.Add("err_step_group", err_step_group);
  params.Add("per_group_residual_floor",
             pin->GetOrAddReal(input_block, "per_group_residual_floor", 1.0e-3,
                               "Floor a group's residual denominator at this fraction of "
                               "the total (all-group) denominator so a ~negligible group "
                               "cannot hold the solve hostage."));

  // Minimum-iterations
  params.Add("niter_min",
             pin->GetOrAddInteger(
                 input_block, "niter_min", 0,
                 "Minimum #iter the Jacobi solver must take before it is permitted to "
                 "exit on convergence. Not needed if err_step_global > 0, as the "
                 "contraction rate behind the error estimate sets its own minimum."));
  const int nreduce_limit = pin->GetOrAddInteger(
      input_block, "nreduce_limit", 0,
      "Maximum number of timestep reductions permitted when the implicit Jacobi solve "
      "diverges.  On divergence the operator-split step is subcycled with dt reduced by "
      "reduce_factor and re-solved from the pristine base state.  Setting to 0 disables "
      "subcycling (a diverging solve aborts the run).");
  const int reduce_factor = pin->GetOrAddInteger(
      input_block, "reduce_factor", 2,
      "Integer factor by which the subcycle timestep is divided each time the implicit "
      "Jacobi solve diverges (e.g. 2 halves dt).");
  const int ndiverge_limit = pin->GetOrAddInteger(
      input_block, "ndiverge_limit", -1,
      "Number of consecutive Jacobi iterations without improvement on the best residual "
      "seen so far that constitutes divergence and triggers a dt reduction/subcycle.  "
      "If the residuals already meet their thresholds, the stalled solve is instead "
      "accepted as converged.  Setting to -1 disables this detector.");
  const Real diverge_rise_frac = pin->GetOrAddReal(
      input_block, "diverge_rise_frac", -1.0,
      "Fractional rise of the residual above the best residual seen so far that "
      "constitutes divergence and triggers a dt reduction/subcycle (e.g. 0.1 flags a "
      "residual 10% above its best).  Setting to -1 disables this detector.");
  const int nrelax_steps = pin->GetOrAddInteger(
      input_block, "nrelax_steps", 0,
      "If > 0, a step starts with the subcycle count the previous step finished with, "
      "and that count is divided by reduce_factor after nrelax_steps consecutive steps "
      "without divergence (the carried count is capped at "
      "reduce_factor^nreduce_limit).  Setting to 0 starts every step at the full dt.");
  PARTHENON_REQUIRE(nreduce_limit >= 0,
                    "radiation_transport/jacobi/nreduce_limit must be >= 0!");
  PARTHENON_REQUIRE(reduce_factor > 1,
                    "radiation_transport/jacobi/reduce_factor must be an integer > 1!");
  PARTHENON_REQUIRE(
      ndiverge_limit == -1 || ndiverge_limit > 0,
      "radiation_transport/jacobi/ndiverge_limit must be > 0, or -1 to disable");
  PARTHENON_REQUIRE(
      diverge_rise_frac == -1.0 || diverge_rise_frac > 0.0,
      "radiation_transport/jacobi/diverge_rise_frac must be > 0, or -1 to disable");
  PARTHENON_REQUIRE(nrelax_steps >= 0,
                    "radiation_transport/jacobi/nrelax_steps must be >= 0!");
  params.Add("nreduce_limit", nreduce_limit);
  params.Add("reduce_factor", reduce_factor);
  params.Add("ndiverge_limit", ndiverge_limit);
  params.Add("diverge_rise_frac", diverge_rise_frac);
  params.Add("nrelax_steps", nrelax_steps);

  // Timestep controllers
  params.Add("dt_ratio_hyperbolic",
             pin->GetOrAddReal(input_block, "dt_ratio_hyperbolic", 1.0e4),
             "Limit timestep of implicit update of thermal radiation transport by "
             "cfl * dt_ratio_hyperbolic * min_dx / c.  Setting to -1 does not permit "
             "this timestep controller to limit global timestep.");
  params.Add("split_g1", pin->GetOrAddBoolean(input_block, "split_g1", true,
                                              "Split Jacobi coefficient g1 = g1' + g1'' "
                                              "where g1' and g1'' are positive and "
                                              "negative contributions, respectively, for "
                                              "potentially more robust integration"));
  params.Add("verbose",
             pin->GetOrAddInteger(
                 input_block, "verbose", 0,
                 "Sets verbosity of implicit (Jacobi) thermal radiation transport "
                 "package.  0: Report no diagnostics, 1: Only report at final Jacobi "
                 "iteration, 2: Report every Jacobi iteration, 3: Report every Jacobi "
                 "iteration and temperature root find failures"));

  // Reducer for residual
  parthenon::AllReduce<HostArray1D<Real>> residual_reducer;
  const int nres = 3 * (ngroups + 1);
  residual_reducer.val = HostArray1D<Real>("Jacobi_pkg Residual Reducer", nres);
  for (int i = 0; i < residual_reducer.val.size(); ++i)
    residual_reducer.val(i) = 0.0;
  params.Add("jresidual_reducer", residual_reducer, true);

  // Solver mutable params
  params.Add("current_residual", std::numeric_limits<Real>::max(), true);
  params.Add("current_iter", std::numeric_limits<int>::max(), true);
  params.Add("solve_diverged", false, true);
  params.Add("best_residual", std::numeric_limits<Real>::max(), true);
  params.Add("residual_history", std::vector<Real>(2 * (ngroups + 1), 0.0), true);
  params.Add("convergence_status", ConvergenceStatus(), true);
  params.Add("residual_met", false, true);
  params.Add("residual_floor", false, true);
  params.Add("nstall", 0, true);
  params.Add("ndiv_start", 1, Params::Mutability::Restart);
  params.Add("nclean", 0, Params::Mutability::Restart);
  params.Add("time", 0.0, Params::Mutability::Restart);

  // Radiation specific intensity I
  std::string control_field = ccrad::intensity::name();
  using namespace parthenon::refinement_ops;
  Metadata mi = Metadata({Metadata::Cell, Metadata::Independent, Metadata::FillGhost,
                          Metadata::CommunicateOne, Metadata::Intensive,
                          Metadata::Conserved, MetadataJacobi, MetadataOperatorSplit},
                         std::vector<int>({ngroups * nangles}));
  mi.RegisterRefinementOps<ProlongatePiecewiseConstant, RestrictAverage>();
  jacobi_pkg->AddField<ccrad::intensity>(mi);

  // Source function
  // S = (sigma_a B + sigma_s J) / sigma_t of the face flux (see FaceWeights), iterated
  // (and communicated) with the intensity
  Metadata ms = Metadata({Metadata::Cell, Metadata::Independent, Metadata::FillGhost,
                          Metadata::CommunicateOne, Metadata::Intensive, MetadataJacobi,
                          MetadataOperatorSplit},
                         std::vector<int>({ngroups}));
  ms.RegisterRefinementOps<ProlongatePiecewiseConstant, RestrictAverage>();
  jacobi_pkg->AddField<ccrad::source>(ms);

  // Opacity fields
  Metadata mo =
      Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy, Metadata::FillGhost,
                Metadata::CommunicateOne, MetadataJacobi, MetadataOperatorSplit},
               std::vector<int>({ngroups}));
  mo.RegisterRefinementOps<ProlongatePiecewiseConstant, RestrictAverage>();
  jacobi_pkg->AddField<ccrad::aa>(mo);
  jacobi_pkg->AddField<ccrad::ss>(mo);

  // Moments and auxillary scratch fields
  Metadata m = Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy,
                         MetadataJacobi, MetadataOperatorSplit},
                        std::vector<int>({ngroups}));
  jacobi_pkg->AddField<ccrad::moments>(m);
  jacobi_pkg->AddField<ccrad::s1>(m);
  jacobi_pkg->AddField<ccrad::s2>(m);
  jacobi_pkg->AddField<ccrad::s3>(m);

  // Advanced temperature field
  m = Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy, MetadataJacobi,
                MetadataOperatorSplit});
  jacobi_pkg->AddField<ccrad::temperature>(m);

  if constexpr (!CoupledFields<temperature>::electrons)
    RadiationShared::AddMaterialFields(materials, jacobi_pkg.get(), ngroups);

  // Jacobi Timestep
  jacobi_pkg->EstimateTimestepMesh = EstimateTimestepMesh;

  // Set Moments
  jacobi_pkg->UserWorkBeforeOutputMesh = SetMomentsMesh;

  return jacobi_pkg;
}

//----------------------------------------------------------------------------------------
//! \fn  void Jacobi::EstimateTimestepMesh
//! \brief Computes Jacobi timestep
Real EstimateTimestepMesh(MeshData<Real> *md) {
  const Real max_dt = 1.e-3 * std::numeric_limits<Real>::max();
  if (md->NumBlocks() == 0) return max_dt;

  auto pm = md->GetParentPointer();
  auto jacobi_pkg = pm->packages.Get(pkg_name);
  const Real dt_ratio_hyperbolic = jacobi_pkg->Param<Real>("dt_ratio_hyperbolic");

  // If dt_ratio_hyperbolic not active, radiation does not vote a timestep.
  if (dt_ratio_hyperbolic < 0.0) return max_dt;

  // Resolved packages and indexing
  auto resolved_pkgs = pm->resolved_packages;
  const int ndim = pm->ndim;
  const bool multid = ndim > 1;
  const bool threed = ndim > 2;

  // Packing and indexing
  using parthenon::MakePackDescriptor;
  const std::vector<std::string> empty;
  static auto desc = MakePackDescriptor(resolved_pkgs.get(), empty);
  auto vmesh = desc.GetPack(md);

  // Units
  const auto unit_utils = jacobi_pkg->Param<UnitUtils>("unit_utils");
  const Real cc = unit_utils.c;

  // Spatial minimum timestep
  Real min_dx = std::numeric_limits<Real>::max();
  Kokkos::parallel_reduce(
      "Jacobi::EstimateSpatialTimestep",
      Kokkos::RangePolicy<>(parthenon::DevExecSpace(), 0, md->NumBlocks()),
      KOKKOS_LAMBDA(const int b, Real &ldx) {
        auto &coords = vmesh.GetCoordinates(b);
        ldx = std::min(ldx, 1.0 / (1.0 / coords.CellWidth(X1DIR, 0, 0, 0) +
                                   multid * 1.0 / coords.CellWidth(X2DIR, 0, 0, 0) +
                                   threed * 1.0 / coords.CellWidth(X3DIR, 0, 0, 0)));
      },
      Kokkos::Min<Real>(min_dx));
  const Real min_sdt = min_dx / cc;

  // Angular fluxes
  Real min_adt = std::numeric_limits<Real>::max();
  if (do_angular_fluxes) {
    // Extraction of angular grid quantities
    const auto agrid = GetAngularGridArrays(jacobi_pkg);
    const auto &cp = agrid.cart_pos_unit;
    const auto &gflx = agrid.gflux;
    const auto &numn = agrid.num_neighbors;
    const auto &indn = agrid.ind_neighbors;

    // Indexing
    const int nangles = jacobi_pkg->Param<int>("nangles");

    // Angular flux indexing
    const auto NDIR = AngularFluxDirs();
    using rt = RiotFlatReduce::ReductionType<Kokkos::Min<Real>>;
    auto idx_space =
        rt::GetIndexSpace(IndexDomain::interior, vmesh.GetNBlocks(), nangles, md);
    min_adt = rt::five_d(
        "Jacobi::AngularTimestep", idx_space,
        KOKKOS_LAMBDA(const int b, const int aa, const int k, const int j, const int i,
                      Real &ldt) {
          auto &coords = vmesh.GetCoordinates(b);
          const Real mcw_ix1 = -cc * InverseRadiusForAngularFlux(coords, i);
          const Real &n1 = cp(aa, NDIR[X1DIR - 1]);
          const Real &n2 = cp(aa, NDIR[X2DIR - 1]);
          const Real &n3 = cp(aa, NDIR[X3DIR - 1]);

          // Angular time constraint
          for (int nb = 0; nb < numn(aa); ++nb) {
            const Real &dn1 = cp(indn(aa, nb), NDIR[X1DIR - 1]);
            const Real &dn2 = cp(indn(aa, nb), NDIR[X2DIR - 1]);
            const Real &dn3 = cp(indn(aa, nb), NDIR[X3DIR - 1]);
            const Real absna = std::abs(mcw_ix1 * gflx(aa, nb));
            const Real dang = std::acos(n1 * dn1 + n2 * dn2 + n3 * dn3);
            ldt = (absna > 0.0) ? std::min(ldt, dang / absna) : ldt;
          }
        });
  }

  // Set timestep
  const Real cfl = jacobi_pkg->Param<Real>("cfl");
  return cfl * std::min(min_sdt, min_adt) * dt_ratio_hyperbolic;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskCollection JacobiTasks
//! \brief Allocate MeshData registers and drive the (subcycled) Jacobi update
template <class temperature>
TaskCollection JacobiTasks(Mesh *pm, parthenon::SimTime &tm, const Real dt) {
  // Extract Jacobi package
  auto jacobi_pkg = pm->packages.Get(pkg_name);

  // Get variable names for MeshData subsets
  std::vector<std::string> jacobi_names =
      pm->GetVariableNames(jacobi_pkg->GetMetadataFlag());

  // Filter MeshData subset registers by name
  std::vector<std::string> unsplit_names;
  if (jacobi_pkg->Param<bool>("coupling")) {
    parthenon::Metadata::FlagCollection flags_unsplit;
    flags_unsplit.Exclude(parthenon::Metadata::GetUserFlag("OperatorSplit"));
    unsplit_names = pm->GetVariableNames(flags_unsplit);
  }

  // Assemble MeshData subsets once; they are reused across any subcycles this step
  namespace mdname = container_names;
  namespace ccrad = cell_variables::cell_averaged::rad;
  std::vector<std::string> iterated = {ccrad::intensity::name(), ccrad::source::name()};
  std::vector<std::string> intensity_names =
      pm->GetVariableNames(iterated, std::vector<int>{});
  auto &base = pm->mesh_data.Get();
  pm->mesh_data.Add(mdname::riter, base, intensity_names);
  pm->mesh_data.Add(mdname::rout, base, intensity_names);
  pm->mesh_data.AddShallow(mdname::rbase, base, jacobi_names);
  pm->mesh_data.AddShallow(mdname::ubase, base, unsplit_names);

  // Subcycle controls
  const int nreduce_limit = jacobi_pkg->Param<int>("nreduce_limit");
  const int reduce_factor = jacobi_pkg->Param<int>("reduce_factor");
  const int nrelax_steps = jacobi_pkg->Param<int>("nrelax_steps");
  const int verbose = jacobi_pkg->Param<int>("verbose");

  // Adaptive subcycle loop
  const int ndiv_start = (nrelax_steps > 0) ? jacobi_pkg->Param<int>("ndiv_start") : 1;
  int ndiv = ndiv_start;
  int nremaining = ndiv_start;
  int nreduce = 0;
  int nsub = 0;
  while (nremaining > 0) {
    const Real dt_this = dt / ndiv;
    const Real t_local = dt * (ndiv - nremaining) / ndiv;

    // Report subcycle progress
    if (ndiv > 1 && Globals::my_rank == 0 && verbose >= 1) {
      printf(
          "(Jacobi) Subcycle attempt %d | dt_sub: %24.16e | committed: %6.2f%% of dt\n",
          nsub + 1, dt_this, 100.0 * t_local / dt);
    }

    // Initialize subcycler params
    jacobi_pkg->UpdateParam("solve_diverged", false);
    jacobi_pkg->UpdateParam("nstall", 0);
    jacobi_pkg->UpdateParam("best_residual", std::numeric_limits<Real>::max());

    // Solve from the current base state
    const auto solve_status =
        JacobiSolve<temperature>(pm, tm.time + t_local, dt_this).Execute();
    PARTHENON_REQUIRE(solve_status == TaskListStatus::complete,
                      "Jacobi solve task list did not complete.");

    if (!jacobi_pkg->Param<bool>("solve_diverged")) {
      // Solve did not diverge (converged, or hit niter_limit without diverging): commit.
      // Advance the intensity and (if coupled) the fluid.
      const auto commit_status = JacobiCommit<temperature>(pm, dt_this).Execute();
      PARTHENON_REQUIRE(commit_status == TaskListStatus::complete,
                        "Jacobi commit task list did not complete.");
      --nremaining;
      ++nsub;
    } else {
      // Solve diverged: back out and retry the remaining span with a reduced timestep
      ++nreduce;
      PARTHENON_REQUIRE(nreduce <= nreduce_limit,
                        "Implicit Jacobi radiation solve diverged after " +
                            std::to_string(nreduce_limit) +
                            " timestep reduction(s).  Residual: " +
                            std::to_string(jacobi_pkg->Param<Real>("current_residual")) +
                            ", dt_sub: " + std::to_string(dt_this) +
                            ".  Raise nreduce_limit, loosen "
                            "ndiverge_limit/diverge_rise_frac, or check the setup.");
      ndiv *= reduce_factor;
      nremaining *= reduce_factor;
      if (Globals::my_rank == 0 && verbose >= 1)
        printf("(Jacobi) Solve diverged; reducing dt (reduction %d/%d), "
               "new dt_sub: %24.16e\n",
               nreduce, nreduce_limit, dt / ndiv);
    }
  }

  if (ndiv > 1 && Globals::my_rank == 0 && verbose >= 1) {
    printf("(Jacobi) Completed operator-split step in %d subcycles (%d reduction(s))\n",
           nsub, nreduce);
  }

  // Carry the subcycle count into the next step, relaxing it after a clean streak
  if (nrelax_steps > 0) {
    int ndiv_next = 1;
    for (int r = 0; r < nreduce_limit && ndiv_next < ndiv; ++r)
      ndiv_next *= reduce_factor;
    ndiv_next = std::min(ndiv_next, ndiv);
    int nclean = (nreduce > 0) ? 0 : jacobi_pkg->Param<int>("nclean") + 1;
    if (ndiv_next > 1 && nclean >= nrelax_steps) {
      ndiv_next /= reduce_factor;
      nclean = 0;
    }
    jacobi_pkg->UpdateParam("ndiv_start", std::max(ndiv_next, 1));
    jacobi_pkg->UpdateParam("nclean", nclean);
  }

  return TaskCollection();
}

//----------------------------------------------------------------------------------------
//! \fn  TaskCollection JacobiSolve
//! \brief
template <class temperature>
TaskCollection JacobiSolve(Mesh *pmesh, const Real time, const Real dt) {
  using namespace ::parthenon::Update;
  namespace mdname = container_names;
  TaskCollection tc;
  TaskID none(0);
  const auto any = parthenon::BoundaryType::any;

  // Jacobi params
  auto jacobi_pkg = pmesh->packages.Get(pkg_name);
  const int max_iters = jacobi_pkg->Param<int>("niter_limit");
  AllReduce<HostArray1D<Real>> *presidual =
      jacobi_pkg->MutableParam<AllReduce<HostArray1D<Real>>>("jresidual_reducer");

  // Construct JacobiSolve TaskList
  const int num_partitions = pmesh->DefaultNumPartitions();
  TaskRegion &tr = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &rbase = RiotUtils::GetOrAddPartition(pmesh, mdname::rbase, i);
    auto &riter = RiotUtils::GetOrAddPartition(pmesh, mdname::riter, i);
    auto &rout = RiotUtils::GetOrAddPartition(pmesh, mdname::rout, i);
    auto &ubase = RiotUtils::GetOrAddPartition(pmesh, mdname::ubase, i);
    auto &tl = tr[i];

    // Start receives on MeshData registers
    auto srec = tl.AddTask(none, parthenon::StartReceiveBoundBufs<any>, rbase);
    srec = tl.AddTask(srec, parthenon::StartReceiveBoundBufs<any>, rout);

    // Set opacities
    auto set_opac = tl.AddTask(none, SetOpacities<temperature>, rbase.get(), ubase.get());

    // Reset iterator
    auto reset_iter =
        tl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync, set_opac,
                   ResetIterator, rbase.get(), time, dt);

    // Fill ghosts with boundary conditions at the advanced time
    auto base_bc =
        parthenon::AddBoundaryExchangeTasks(reset_iter, tl, rbase, pmesh->multilevel);

    // Initialize solution in riter
    auto init_iter = tl.AddTask(
        TaskQualifier::local_sync, base_bc,
        sparse_update::DeepCopyData<parthenon::MetadataFlag, MeshData<Real>>,
        std::vector<MetadataFlag>({Metadata::Independent}), riter.get(), rbase.get());

    // Execute Jacobi iterations
    auto [solver, solver_id] = tl.AddSublist(init_iter, {1, max_iters});
    CreateJacobiTaskList<temperature>(none, i, pmesh, solver, solver_id, presidual, rbase,
                                      riter, rout, ubase, dt);
  }

  return tc;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskCollection JacobiCommit
//! \brief
template <class temperature>
TaskCollection JacobiCommit(Mesh *pmesh, const Real dt) {
  namespace mdname = container_names;
  TaskCollection tc;
  TaskID none(0);
  const auto any = parthenon::BoundaryType::any;

  // Jacobi params
  auto jacobi_pkg = pmesh->packages.Get(pkg_name);
  const bool affect_fluid = jacobi_pkg->Param<bool>("affect_fluid");

  // Construct JacobiCommit TaskList
  const int num_partitions = pmesh->DefaultNumPartitions();
  TaskRegion &tr = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &rbase = RiotUtils::GetOrAddPartition(pmesh, mdname::rbase, i);
    auto &riter = RiotUtils::GetOrAddPartition(pmesh, mdname::riter, i);
    auto &rout = RiotUtils::GetOrAddPartition(pmesh, mdname::rout, i);
    auto &ubase = RiotUtils::GetOrAddPartition(pmesh, mdname::ubase, i);
    auto &tl = tr[i];

    // Start receives for the fluid boundary exchange (if radiation affects fluid)
    TaskID srec = none;
    if (affect_fluid) {
      srec = tl.AddTask(none, parthenon::StartReceiveBoundBufs<any>, ubase);
    }

    // Apply feedback to fluid (if radiation affects fluid)
    auto feedback = tl.AddTask(srec, JacobiFeedback<temperature>, rbase.get(),
                               riter.get(), rout.get(), ubase.get(), dt);

    // Update intensity registers
    auto copy_reg = tl.AddTask(
        feedback, sparse_update::DeepCopyData<parthenon::MetadataFlag, MeshData<Real>>,
        std::vector<MetadataFlag>({Metadata::Independent}), rbase.get(), rout.get());

    if (affect_fluid)
      RadiationShared::AddFluidFeedbackTasks<temperature>(tl, feedback, ubase);
  }

  return tc;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID CreateJacobiTaskList
//! \brief
template <class temperature>
TaskID CreateJacobiTaskList(const TaskID &begin, const int i, Mesh *pmesh,
                            TaskList &solver, TaskID solver_id,
                            parthenon::AllReduce<HostArray1D<Real>> *presidual,
                            std::shared_ptr<MeshData<Real>> rbase,
                            std::shared_ptr<MeshData<Real>> riter,
                            std::shared_ptr<MeshData<Real>> rout,
                            std::shared_ptr<MeshData<Real>> ubase, const Real dt) {
  auto update =
      solver.AddTask(begin, JacobiUpdate, rbase.get(), riter.get(), rout.get(), dt);
  auto rsrc = solver.AddTask(update, ApplyRHS<temperature>, rbase.get(), rout.get(),
                             ubase.get(), dt);
  auto bc = parthenon::AddBoundaryExchangeTasks(rsrc, solver, rout, pmesh->multilevel);
  auto check = solver.AddTask(TaskQualifier::local_sync, bc, CheckConvergence,
                              &(presidual->val), rbase.get(), riter.get(), rout.get());
  auto start_reduce_residual =
      solver.AddTask(TaskQualifier::once_per_region, check,
                     &AllReduce<HostArray1D<Real>>::StartReduce, presidual, MPI_SUM);
  auto finish_reduce_residual = solver.AddTask(
      TaskQualifier::once_per_region | TaskQualifier::local_sync, start_reduce_residual,
      &AllReduce<HostArray1D<Real>>::CheckReduce, presidual);
  auto pre_compl = solver.AddTask(
      TaskQualifier::once_per_region | TaskQualifier::local_sync, finish_reduce_residual,
      IncrementCounterAndSetResidual, &(presidual->val), rout->GetMeshPointer());
  auto complete = solver.AddTask(TaskQualifier::completion, pre_compl, CompletionFunction,
                                 i, &(presidual->val), riter.get(), rout.get());
  return solver_id;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus CheckConvergence
//! \brief Check for convergence in iterative solution
TaskStatus CheckConvergence(HostArray1D<Real> *presidual, MeshData<Real> *rbase,
                            MeshData<Real> *riter, MeshData<Real> *rout) {
  if (rout->NumBlocks() == 0) return TaskStatus::complete;

  auto pm = rout->GetParentPointer();
  auto jacobi_pkg = pm->packages.Get(pkg_name);
  auto &resolved_pkgs = pm->resolved_packages;
  const int ngroups = jacobi_pkg->Param<int>("ngroups");
  const int nangles = jacobi_pkg->Param<int>("nangles");

  // Packing
  namespace ccrad = cell_variables::cell_averaged::rad;
  static auto desc_i = MakePackDescriptor<ccrad::intensity>(resolved_pkgs.get());
  static auto desc_o = MakePackDescriptor<ccrad::intensity>(resolved_pkgs.get());
  static auto desc_b = MakePackDescriptor<ccrad::intensity>(resolved_pkgs.get());
  auto vi = desc_i.GetPack(riter);
  auto vo = desc_o.GetPack(rout);
  auto vb = desc_b.GetPack(rbase);

  // Residual reductions
  // NOTE(@pdmullen): When moving to the (optional) per group residual model, we must
  // track each individual group's ||\Delta I_g|| and ||I_g||.  We below opt for a for
  // loop that launches ngroup reductions (beware kernel launch latency).  Alternative
  // strategies might invoke:
  //
  //   - Hierarchical reductions (outer: blocks * ngroups)... enough threadblocks?
  //   - Single kernel with atomics?
  //   - Single reduction to a compile-time-sized ~3*MAX_GROUPS array.  Register pressure?
  using rt =
      RiotFlatReduce::ReductionType<RiotUtils::GlobalSum<Real, Kokkos::HostSpace, 3>>;
  auto &residual = *presidual;
  for (int gg = 0; gg < ngroups; ++gg) {
    auto gspace =
        rt::GetIndexSpace(IndexDomain::interior, vo.GetNBlocks(), nangles, rout);
    const auto gres = rt::five_d(
        "JacobiResidualGroup", gspace,
        KOKKOS_LAMBDA(const int b, const int aa, const int k, const int j, const int i,
                      RiotUtils::array_type<Real, 3> &rsum) {
          const int n = GAI(nangles, gg, aa);
          rsum.my_array[0] += std::abs(vi(b, n, k, j, i) - vo(b, n, k, j, i));
          rsum.my_array[1] += vo(b, n, k, j, i);
          rsum.my_array[2] += std::abs(vb(b, n, k, j, i) - vo(b, n, k, j, i));
        });
    Kokkos::fence();
    for (int r = 0; r < 3; ++r) {
      residual(r) += gres.my_array[r];
      residual(3 * (gg + 1) + r) += gres.my_array[r];
    }
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  Real ContractionRate
//! \brief Contraction rate of the residuals at iteration m, from the residual and the
//! two before it (most recent first). While the rate is still rising, its rise is
//! extrapolated over the 1 / (1 - rate) iterations the error estimate spans. Infinite
//! until it is measurable.
static Real ContractionRate(const int m, const Real residual, const Real *history) {
  if (m < 3) return std::numeric_limits<Real>::infinity();
  const Real rho = residual / std::max(history[0], 1.0e-100);
  const Real rho_prev = history[0] / std::max(history[1], 1.0e-100);
  return (rho < 1.0) ? rho + std::max(rho - rho_prev, 0.0) / (1.0 - rho) : rho;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus IncrementCounterAndSetResidual
//! \brief Increment the iteration counter and stow/reset globally reduced residual
TaskStatus IncrementCounterAndSetResidual(HostArray1D<Real> *presidual, Mesh *pmesh) {
  // increment counter
  auto jacobi_pkg = pmesh->packages.Get(pkg_name);
  const int iter_counter = jacobi_pkg->Param<int>("current_iter");
  jacobi_pkg->UpdateParam("current_iter", iter_counter + 1);

  // update current residual
  auto &v = *presidual;
  const Real denom = std::max(v(1), 1.0e-100) + (v(1) <= 1.0e-100);
  const Real current_residual = v(0) / denom;
  jacobi_pkg->UpdateParam("current_residual", current_residual);

  // Convergence tests: the residual against the threshold and, if the step fraction is
  // positive, the estimated remaining error against that fraction of the step change,
  // floored at the threshold. A residual at or below the machine epsilon is the fixed
  // point to working precision, where the contraction rate only measures round-off (and
  // may read >= 1 indefinitely), so its error is the residual itself. Slot 0 holds the
  // residual history of the global test, slot g + 1 that of group g.
  auto &history = *jacobi_pkg->MutableParam<std::vector<Real>>("residual_history");
  bool threshold_met = true;
  bool residual_met = true;
  ConvergenceStatus status;
  Real worst = -std::numeric_limits<Real>::infinity();
  auto test = [&](const int slot, const Real residual, const Real step,
                  const Real threshold, const Real step_fraction) {
    Real *h = &history[2 * slot];
    const Real rate = ContractionRate(iter_counter, residual, h);
    h[1] = h[0];
    h[0] = residual;
    const bool estimated = (step_fraction > 0.0);
    const Real error = (residual <= std::numeric_limits<Real>::epsilon()) ? residual
                       : (rate < 1.0) ? rate / (1.0 - rate) * residual
                                      : std::numeric_limits<Real>::infinity();
    const Real target = std::max(step_fraction * step, threshold);
    threshold_met = threshold_met && (residual <= threshold);
    residual_met =
        residual_met && (residual <= threshold) && (!estimated || error <= target);
    const Real tiny = std::numeric_limits<Real>::min();
    Real ratio = residual / std::max(threshold, tiny);
    if (estimated && !(error / std::max(target, tiny) <= ratio)) {
      ratio = error / std::max(target, tiny);
    }
    if (!(ratio <= worst)) {
      worst = ratio;
      status = {residual, threshold, error, target, rate, estimated, slot - 1};
    }
  };
  test(0, current_residual, v(2) / denom, jacobi_pkg->Param<Real>("err_thr_global"),
       jacobi_pkg->Param<Real>("err_step_global"));

  // Optional per-group tests
  const int ngroups = jacobi_pkg->Param<int>("ngroups");
  const Real err_thr_group = jacobi_pkg->Param<Real>("err_thr_group");
  if (err_thr_group < std::numeric_limits<Real>::max()) {
    const Real err_step_group = jacobi_pkg->Param<Real>("err_step_group");
    const Real floor_frac = jacobi_pkg->Param<Real>("per_group_residual_floor");
    const Real denom_floor = floor_frac * std::max(v(1), 1.0e-100);
    for (int gg = 0; gg < ngroups; ++gg) {
      const Real denom_g = std::max(v(3 * (gg + 1) + 1), std::max(denom_floor, 1.0e-100));
      const Real scale_g = 1.0 / (denom_g + (denom_g <= 1.0e-100));
      test(gg + 1, v(3 * (gg + 1)) * scale_g, v(3 * (gg + 1) + 2) * scale_g,
           err_thr_group, err_step_group);
    }
  }
  jacobi_pkg->UpdateParam("convergence_status", status);

  // Divergence detection. Both detectors flag divergence only while a residual is above
  // its threshold. A solve whose residuals meet their thresholds but which stalls before
  // its error estimates are met has reached the floor Jacobi can resolve, and is
  // accepted.
  const Real best_residual = jacobi_pkg->Param<Real>("best_residual");
  const int ndiverge_limit = jacobi_pkg->Param<int>("ndiverge_limit");
  const Real diverge_rise_frac = jacobi_pkg->Param<Real>("diverge_rise_frac");
  int nstall = jacobi_pkg->Param<int>("nstall");
  const bool improved = current_residual < best_residual;
  nstall = improved ? 0 : nstall + 1;
  const bool stalled = (ndiverge_limit >= 0) && (nstall >= ndiverge_limit);
  const bool residual_floor = stalled && threshold_met && !residual_met;
  if (residual_floor) residual_met = true;
  const bool rose =
      !threshold_met && (diverge_rise_frac > 0.0) &&
      (current_residual - best_residual > diverge_rise_frac * best_residual);
  const bool diverged =
      !std::isfinite(current_residual) || (stalled && !threshold_met) || rose;
  jacobi_pkg->UpdateParam("nstall", nstall);
  if (improved) jacobi_pkg->UpdateParam("best_residual", current_residual);
  if (diverged) jacobi_pkg->UpdateParam("solve_diverged", true);
  jacobi_pkg->UpdateParam("residual_met", residual_met);
  jacobi_pkg->UpdateParam("residual_floor", residual_floor);

  // zero residuals in prep for next iteration
  for (int r = 0; r < v.size(); ++r) {
    v(r) = 0.0;
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus CompletionFunction
//! \brief Complete iteration, check for continued iterations or Jacobi finalize
TaskStatus CompletionFunction(int i, HostArray1D<Real> *presidual, MeshData<Real> *riter,
                              MeshData<Real> *rout) {
  if (rout->NumBlocks() == 0) return TaskStatus::complete;

  auto pm = rout->GetParentPointer();
  auto jacobi_pkg = pm->packages.Get(pkg_name);
  const int iter_counter = jacobi_pkg->Param<int>("current_iter");
  const int niter_limit = jacobi_pkg->Param<int>("niter_limit");
  const int niter_min = jacobi_pkg->Param<int>("niter_min");
  const int verbose = jacobi_pkg->Param<int>("verbose");
  const bool report = (i == 0 && Globals::my_rank == 0);
  const int niter_done = iter_counter - 1;

  // Report the test furthest from convergence: its residual against its threshold and,
  // if any step fraction is positive, its estimated error against its target (if
  // tested) and the contraction rate behind the estimate, and its group unless it is the
  // global test
  const auto &status = jacobi_pkg->Param<ConvergenceStatus>("convergence_status");
  const bool step_rule = (jacobi_pkg->Param<Real>("err_step_global") > 0.0) ||
                         (jacobi_pkg->Param<Real>("err_step_group") > 0.0);
  auto print = [&](const char *outcome, const bool note_niter_min) {
    char residual[16] = "--", error[16] = "--", target[16] = "--", rate[16] = "--",
         line[160];
    if (std::isfinite(status.residual))
      snprintf(residual, sizeof(residual), "%.3e", status.residual);
    if (status.estimated && std::isfinite(status.error))
      snprintf(error, sizeof(error), "%.3e", status.error);
    if (status.estimated) snprintf(target, sizeof(target), "%.3e", status.target);
    if (std::isfinite(status.rate)) snprintf(rate, sizeof(rate), "%.3f", status.rate);
    int len = snprintf(line, sizeof(line), "(Jacobi) iter: %4d | res %9s / thr %9.3e",
                       niter_done, residual, status.threshold);
    if (step_rule) {
      len += snprintf(line + len, sizeof(line) - len, " | est %9s / tgt %9s | rate %5s",
                      error, target, rate);
    }
    if (status.group >= 0)
      len += snprintf(line + len, sizeof(line) - len, " | group %3d", status.group);
    if (note_niter_min)
      len += snprintf(line + len, sizeof(line) - len, " | niter_min %d", niter_min);
    printf("%s\n", line);
    if (outcome[0] != '\0') printf("(Jacobi) %s\n", outcome);
  };

  // Iterate or finalize
  const bool residual_met = jacobi_pkg->Param<bool>("residual_met");
  if (jacobi_pkg->Param<bool>("solve_diverged")) {
    if (report && verbose >= 1) print("Diverged!", false);
    return TaskStatus::complete;
  } else if (residual_met && niter_done >= niter_min) {
    if (report && verbose >= 1) {
      print(jacobi_pkg->Param<bool>("residual_floor") ? "Converged (at residual floor)!"
                                                      : "Converged!",
            false);
    }
    return TaskStatus::complete;
  } else if (niter_done >= niter_limit) {
    if (report && verbose >= 1) print("Hit limit!", false);
    return TaskStatus::complete;
  } else {
    if (report && verbose >= 2) print("", residual_met);
    auto copy_data = sparse_update::DeepCopyData<parthenon::MetadataFlag, MeshData<Real>>(
        std::vector<MetadataFlag>({Metadata::Independent}), riter, rout);
    return TaskStatus::iterate;
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void Jacobi::SetOpacities
//! \brief Reset iterators and set matrix coefficients
template <class temperature>
TaskStatus SetOpacities(MeshData<Real> *rbase, MeshData<Real> *ubase) {
  // Return if no blocks in MeshData
  if (rbase->NumBlocks() == 0) return TaskStatus::complete;

  // Extract Jacobi package
  using parthenon::MakePackDescriptor;
  auto pm = rbase->GetParentPointer();
  auto jacobi_pkg = pm->packages.Get(pkg_name);

  // Indexing
  auto &resolved_pkgs = pm->resolved_packages;
  const int ngroups = jacobi_pkg->Param<int>("ngroups");

  // Materials
  const bool coupling = jacobi_pkg->Param<bool>("coupling");
  const bool fixed_pgen_opac = jacobi_pkg->Param<bool>("fixed_pgen_opac");
  const Real mix_frac = jacobi_pkg->Param<Real>("mix_frac");
  const Real opac_rho_min = jacobi_pkg->Param<Real>("opac_rho_min");
  const Real opac_temp_min = jacobi_pkg->Param<Real>("opac_temp_min");
  const Real opac_rho_max = jacobi_pkg->Param<Real>("opac_rho_max");
  const Real opac_temp_max = jacobi_pkg->Param<Real>("opac_temp_max");
  ParArray1D<RiotOpacity::MeanOpacA> opac_a;
  ParArray1D<RiotOpacity::MeanOpacS> opac_s;
  ParArray1D<int> opac_from_matid;
  if (coupling) {
    auto &mat_pkg = pm->packages.Get("materials");
    opac_a = mat_pkg->Param<ParArray1D<RiotOpacity::MeanOpacA>>("d.d.opac_a");
    opac_s = mat_pkg->Param<ParArray1D<RiotOpacity::MeanOpacS>>("d.d.opac_s");
    opac_from_matid = mat_pkg->Param<ParArray1D<int>>("d.opac_from_matid");
  }

  // Packing
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  namespace ccrad = cell_variables::cell_averaged::rad;
  static auto desc_u =
      MakePackDescriptor<cm::rho, ccmat::rho, ccmat::volume_fraction, temperature,
                         cm::temperature, ccrad::rad_absorption,
                         ccrad::material_temperature>(resolved_pkgs.get());
  static auto desc_r =
      MakePackDescriptor<ccrad::aa, ccrad::ss, ccrad::temperature>(resolved_pkgs.get());
  auto vu = desc_u.GetPack(ubase);
  auto vr = desc_r.GetPack(rbase);

  const bool material_temperatures =
      !CoupledFields<temperature>::electrons && Materials::SeparateTemperatures(pm);

  if (coupling) {
    auto idx_space =
        RiotFlatLoop::GetIndexSpace(IndexDomain::interior, vr.GetNBlocks(), rbase);
    RiotFlatLoop::four_d(
        "Coupling", idx_space,
        KOKKOS_LAMBDA(const int &b, const int &k, const int &j, const int &i) {
          vr(b, ccrad::temperature(), k, j, i) = vu(b, temperature(), k, j, i);
          if (material_temperatures) {
            for (int m = 0; m < vu.GetSize(b, cm::rho()); ++m) {
              vu(b, ccrad::material_temperature(m), k, j, i) =
                  vu(b, cm::temperature(m), k, j, i);
            }
          }
          if (!(fixed_pgen_opac)) {
            const Real temp =
                std::clamp(vu(b, temperature(), k, j, i), opac_temp_min, opac_temp_max);
            for (int gg = 0; gg < ngroups; ++gg) {
              Real &aa = vr(b, ccrad::aa(gg), k, j, i) = 0.0;
              Real &ss = vr(b, ccrad::ss(gg), k, j, i) = 0.0;
              for (int m = 0; m < vu.GetSize(b, cm::rho()); ++m) {
                const Real &rhom = vu(b, cm::rho(m), k, j, i);
                const Real &rhobarm = vu(b, ccmat::rho(m), k, j, i);
                const Real &vfracm = vu(b, ccmat::volume_fraction(m), k, j, i);
                const int &mat_id = vu(b, ccmat::rho(m)).sparse_id;
                const int &phase_id = vu(b, ccmat::rho(m)).v;
                const int opac_id = opac_from_matid(mat_id) + phase_id;
                const auto &oam = opac_a(opac_id);
                const auto &osm = opac_s(opac_id);
                const Real rm = std::clamp(rhom, opac_rho_min, opac_rho_max);
                const Real rbarm = std::clamp(rhobarm, opac_rho_min, opac_rho_max);
                const Real tm = (material_temperatures)
                                    ? std::clamp(vu(b, cm::temperature(m), k, j, i),
                                                 opac_temp_min, opac_temp_max)
                                    : temp;
                const Real sigam =
                    (rhobarm > 0.0) ? MMOpacity(oam, rm, rbarm, vfracm, tm, gg, mix_frac)
                                    : 0.0;
                aa += sigam;
                if (material_temperatures)
                  vu(b, ccrad::rad_absorption(ngroups * m + gg), k, j, i) = sigam;
                ss += (rhobarm > 0.0)
                          ? MMOpacity(osm, rm, rbarm, vfracm, tm, gg, mix_frac)
                          : 0.0;
              }
            }
          }
        });
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Jacobi::ResetIterator
//! \brief Reset iterators
TaskStatus ResetIterator(MeshData<Real> *rbase, const Real time, const Real dt) {
  // Extract Jacobi package
  auto jacobi_pkg = rbase->GetParentPointer()->packages.Get(pkg_name);

  // Reset iterator and set time in preparation for iterations
  jacobi_pkg->UpdateParam("current_iter", 1);
  jacobi_pkg->UpdateParam("time", time + dt);

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus JacobiUpdate
//! \brief Compute updated solution in Jacobi iteration
TaskStatus JacobiUpdate(MeshData<Real> *rbase, MeshData<Real> *riter,
                        MeshData<Real> *rout, const Real dt) {
  if (rout->NumBlocks() == 0) return TaskStatus::complete;

  // Extract Jacobi package
  auto pm = rout->GetParentPointer();
  auto jacobi_pkg = pm->packages.Get(pkg_name);
  const bool split_g1 = jacobi_pkg->Param<bool>("split_g1");
  const int nchain = jacobi_pkg->Param<int>("chain_length");
  const bool coupling = jacobi_pkg->Param<bool>("coupling");

  // Resolved packages and indexing
  auto &resolved_pkgs = pm->resolved_packages;
  const int ndim = pm->ndim;
  const bool multid = ndim > 1;
  const bool threed = ndim > 2;
  const int ngroups = jacobi_pkg->Param<int>("ngroups");
  const int nangles = jacobi_pkg->Param<int>("nangles");

  // Extract angular grid params
  const auto agrid = GetAngularGridArrays(jacobi_pkg);
  const auto &cp = agrid.cart_pos;
  const auto &gflx = agrid.gflux;
  const auto &arcw = agrid.arc_weights;
  const auto &wght = agrid.weights;
  const auto &numn = agrid.num_neighbors;
  const auto &indn = agrid.ind_neighbors;

  // Utilities
  const auto unit_utils = jacobi_pkg->Param<UnitUtils>("unit_utils");
  const Real cdt = unit_utils.c * dt;

  // Packing
  namespace ccr = cell_variables::cell_averaged::rad;
  using parthenon::MakePackDescriptor;
  static auto desc_g = MakePackDescriptor<ccr::aa, ccr::ss>(resolved_pkgs.get());
  static auto desc_i = MakePackDescriptor<ccr::intensity>(resolved_pkgs.get());
  static auto desc_s = MakePackDescriptor<ccr::source>(resolved_pkgs.get());
  auto vg = desc_g.GetPack(rbase);
  auto vb = desc_i.GetPack(rbase);
  auto vi = desc_i.GetPack(riter);
  auto vo = desc_i.GetPack(rout);
  auto vs = desc_s.GetPack(riter);

  // Angular flux indexing
  const auto NDIR = AngularFluxDirs();

  auto idx_space = RiotFlatLoop::GetIndexSpace(IndexDomain::interior, vo.GetNBlocks(),
                                               ngroups * nangles, rout);
  RiotFlatLoop::five_d(
      "JacobiUpdate", idx_space,
      KOKKOS_LAMBDA(const int &b, const int &n, const int &k, const int &j,
                    const int &i) {
        // Extract coordinates
        const auto &coords = vg.GetCoordinates(b);
        const Real ivol = 0.5 * cdt / coords.CellVolume(k, j, i);

        // Indexing
        const int gg = GI(nangles, n);
        const int aa = AI(nangles, n);

        // Compute Jacobi coefficients
        // clang-format off
        const auto tau = FaceTaus(vg, coords, ndim, coupling, gg, b, k, j, i);
        Real g1p = 1.0, g1pp = 0.0;
        std::array<Real, 6> gn = {0.0};
        GCoef<X1DIR>(coords, cp, NDIR, ivol, split_g1,
                     tau, aa, k, j, i, g1p, g1pp, gn[0], gn[1]);
        if (multid) GCoef<X2DIR>(coords, cp, NDIR, ivol, split_g1,
                                 tau, aa, k, j, i, g1p, g1pp, gn[2], gn[3]);
        if (threed) GCoef<X3DIR>(coords, cp, NDIR, ivol, split_g1,
                                 tau, aa, k, j, i, g1p, g1pp, gn[4], gn[5]);
        // clang-format on

        // Spatial flux divergence operator
        Real df = g1pp * vi(b, n, k, j, i);
        df += (gn[0] * vi(b, n, k, j, i - 1) + gn[1] * vi(b, n, k, j, i + 1));
        df += multid *
              (gn[2] * vi(b, n, k, j - multid, i) + gn[3] * vi(b, n, k, j + multid, i));
        df += threed *
              (gn[4] * vi(b, n, k - threed, j, i) + gn[5] * vi(b, n, k + threed, j, i));

        // Source function part of the face flux from neighbors (lagged; the cell's own
        // source function, with coefficient gs, is implicit in ApplyRHS)
        // clang-format off
        Real gs = 0.0;
        df += SourceFlux<X1DIR>(vs, coords, cp, NDIR, ivol,
                                tau, aa, b, gg, k, j, i, gs);
        if (multid) df += SourceFlux<X2DIR>(vs, coords, cp, NDIR, ivol,
                                            tau, aa, b, gg, k, j, i, gs);
        if (threed) df += SourceFlux<X3DIR>(vs, coords, cp, NDIR, ivol,
                                            tau, aa, b, gg, k, j, i, gs);
        // clang-format on

        // Angular flux divergence operator (upwind intensity part of the angular edges;
        // their source function part is the cell's own, implicit in ApplyRHS)
        [[maybe_unused]] auto &wght_ = wght;
        [[maybe_unused]] auto &numn_ = numn;
        [[maybe_unused]] auto &gflx_ = gflx;
        [[maybe_unused]] auto &arcw_ = arcw;
        [[maybe_unused]] auto &indn_ = indn;
        [[maybe_unused]] auto &nchain_ = nchain;
        if constexpr (do_angular_fluxes) {
          const Real mcw_ix1 = -cdt * InverseRadiusForAngularFlux(coords, i) / wght_(aa);
          const auto [blo, bhi] = ChainWeights(cp, NDIR, wght_, nchain_, tau, aa);
          for (int nb = 0; nb < numn_(aa); ++nb) {
            const Real na = mcw_ix1 * gflx_(aa, nb) * arcw_(aa, nb) *
                            AngularWeight(indn_, aa, nb, blo, bhi);
            g1p += (na > 0) * na;
            df += (na < 0) * na * vi(b, GAI(nangles, gg, indn_(aa, nb)), k, j, i);
          }
        }

        vo(b, n, k, j, i) = (vb(b, n, k, j, i) - df) / g1p;
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus ApplyRHS
//! \brief Computes Jacobi source term due to emission, absorption, and scattering
template <class temperature>
TaskStatus ApplyRHS(MeshData<Real> *rbase, MeshData<Real> *rout, MeshData<Real> *ubase,
                    const Real dt) {
  if (rout->NumBlocks() == 0) return TaskStatus::complete;
  using parthenon::MakePackDescriptor;

  // Extract Jacobi package
  auto pm = rbase->GetParentPointer();
  auto &jacobi_pkg = pm->packages.Get(pkg_name);
  const bool coupling = jacobi_pkg->Param<bool>("coupling");
  if (!(coupling)) return TaskStatus::complete;
  const bool split_g1 = jacobi_pkg->Param<bool>("split_g1");
  const int nchain = jacobi_pkg->Param<int>("chain_length");

  // troot verbosity flag
  const bool verbose = (jacobi_pkg->Param<int>("verbose") == 3);

  // Resolved packages and indexing
  auto &resolved_pkgs = pm->resolved_packages;
  const int ndim = pm->ndim;
  const int ngroups = jacobi_pkg->Param<int>("ngroups");
  const int nangles = jacobi_pkg->Param<int>("nangles");

  // Utilities
  const auto unit_utils = jacobi_pkg->Param<UnitUtils>("unit_utils");
  const auto root_utils = jacobi_pkg->Param<RootUtils>("root_utils");
  const Real cdt = unit_utils.c * dt;

  // Multigroup bins
  const auto fbnd = *(jacobi_pkg->MutableParam<ParArray1D<Real>>("fbnd_d"));

  // Extract Jacobi params
  const bool affect_fluid = jacobi_pkg->Param<bool>("affect_fluid");
  const bool fixed_temp_rhs = jacobi_pkg->Param<bool>("fixed_temp_rhs");

  // Extract angular grid params
  const auto agrid = GetAngularGridArrays(jacobi_pkg);
  const auto &cp = agrid.cart_pos;
  const auto &gflx = agrid.gflux;
  const auto &arcw = agrid.arc_weights;
  const auto &wght = agrid.weights;
  const auto &numn = agrid.num_neighbors;
  const auto &indn = agrid.ind_neighbors;

  // Hydro
  auto &hydro_pkg = pm->packages.Get("hydro");
  const Real &tflr = hydro_pkg->Param<Real>("temp_floor");

  // Materials
  using coupled = CoupledFields<temperature>;
  using internal_energy = typename coupled::internal_energy;
  auto &mat_pkg = pm->packages.Get("materials");
  const auto &eos =
      mat_pkg->Param<parthenon::ParArray1D<RiotEOS::EOS>>(coupled::eos_name);
  const auto &eos_map = mat_pkg->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");

  // Packing
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  namespace ccrad = cell_variables::cell_averaged::rad;
  static auto desc_b =
      MakePackDescriptor<ccrad::aa, ccrad::ss, ccrad::s1, ccrad::s2, ccrad::s3,
                         ccrad::temperature>(resolved_pkgs.get());
  static auto desc_u =
      MakePackDescriptor<ccmat::rho, cm::rho, temperature, internal_energy,
                         cm::ionization_zbar, cm::lr_cache, cm::lT_cache,
                         ccmat::internal_energy, cm::temperature, ccrad::rad_absorption,
                         ccrad::material_temperature>(resolved_pkgs.get());
  static auto desc_o = MakePackDescriptor<ccrad::intensity>(resolved_pkgs.get());
  static auto desc_s = MakePackDescriptor<ccrad::source>(resolved_pkgs.get());
  auto vb = desc_b.GetPack(rbase);
  auto vu = desc_u.GetPack(ubase);
  auto vo = desc_o.GetPack(rout);
  auto vs = desc_s.GetPack(rout);

  // Angular flux indexing
  const auto NDIR = AngularFluxDirs();

  const bool material_temperatures =
      !CoupledFields<temperature>::electrons && Materials::SeparateTemperatures(pm);

  // Apply Jacobi source term
  auto idx_space =
      RiotFlatLoop::GetIndexSpace(IndexDomain::interior, vo.GetNBlocks(), rbase);
  RiotFlatLoop::four_d(
      "ApplyRHS", idx_space,
      KOKKOS_LAMBDA(const int &b, const int &k, const int &j, const int &i) {
        // Extract coordinates
        auto &coords = vb.GetCoordinates(b);
        const Real ivol = 0.5 * cdt / coords.CellVolume(k, j, i);
        Real mcw = 0.0;
        if constexpr (do_angular_fluxes) {
          mcw = -cdt * InverseRadiusForAngularFlux(coords, i);
        }

        // Capture fluid state this MeshBlock
        const int nmat1 = vu.GetSize(b, ccmat::rho()) - 1;
        const Real &tbase = vu(b, temperature(), k, j, i);
        Real &tadv = vb(b, ccrad::temperature(), k, j, i);
        Real troot = tadv;

        for (int gg = 0; gg < ngroups; ++gg) {
          // Set opacity weighted timesteps
          const Real cdtsiga = cdt * vb(b, ccrad::aa(gg), k, j, i);
          const Real cdtsigs = cdt * vb(b, ccrad::ss(gg), k, j, i);
          const Real cdtsigt = cdtsiga + cdtsigs;

          // Set polynomial coefficients (A1, A2, A3)
          Real &aa1 = vb(b, ccrad::s1(gg), k, j, i) = 0.0;
          Real &aa2 = vb(b, ccrad::s2(gg), k, j, i) = 0.0;
          Real &aa3 = vb(b, ccrad::s3(gg), k, j, i) = 0.0;
          // ...where the face fluxes carry the cell's own source function gs S, so that
          //      (g1 + cdt sigma_t) I = g1 I* + (cdt sigma_t - gs) S
          // ...with cdt sigma_t S = cdt sigma_a B + cdt sigma_s J...
          const auto tau = FaceTaus(vb, coords, ndim, coupling, gg, b, k, j, i);
          for (int aa = 0; aa < nangles; ++aa) {
            Real gs = 0.0;
            const Real g1 = G1Coef(coords, cp, NDIR, ndim, wght, gflx, arcw, numn, indn,
                                   ivol, mcw, split_g1, nchain, tau, aa, k, j, i, gs);
            const Real &ii = vo(b, GAI(nangles, gg, aa), k, j, i);
            const Real tmp = wght(aa) / (g1 + cdtsigt);
            aa1 += (cdtsigt > 0.0) ? (1.0 - gs / cdtsigt) * tmp : tmp;
            aa2 += g1 * ii * tmp;
          }
          aa3 = 1.0 / (1.0 - aa1 * cdtsigs);
          aa1 *= cdtsiga;
        }

        // Compute new gas temperature (short-circuiting on fixed_temp_rhs)
        bool success = fixed_temp_rhs;
        if (material_temperatures) {
          success = success || AdvancedMaterialTemperatures(
                                   verbose, tflr, root_utils, unit_utils, cdt, ngroups,
                                   fbnd, vb, nmat1, eos, eos_map, vu, b, k, j, i);
          for (int m = 0; m <= nmat1 && !success; ++m) {
            vu(b, ccrad::material_temperature(m), k, j, i) =
                vu(b, cm::temperature(m), k, j, i);
          }
        } else {
          success = success ||
                    AdvancedTemperature(troot, vu(b, internal_energy(), k, j, i), verbose,
                                        tflr, root_utils, unit_utils, cdt, ngroups, fbnd,
                                        vb, nmat1, eos, eos_map, vu, b, k, j, i);
        }
        tadv = (success) ? troot : tbase;

        // Update the specific intensity
        if (success) {
          EmissivitySweep emissivity(tadv, fbnd, ngroups, unit_utils);
          for (int gg = 0; gg < ngroups; ++gg) {
            // Set opacity weighted timesteps
            const Real cdtsiga = cdt * vb(b, ccrad::aa(gg), k, j, i);
            const Real cdtsigs = cdt * vb(b, ccrad::ss(gg), k, j, i);
            const Real cdtsigt = cdtsiga + cdtsigs;

            // Calculate polynomial coefficients (A1, A2, A3)
            const Real &aa1 = vb(b, ccrad::s1(gg), k, j, i);
            const Real &aa2 = vb(b, ccrad::s2(gg), k, j, i);
            const Real &aa3 = vb(b, ccrad::s3(gg), k, j, i);

            // Set advanced stage specific intensity
            const Real ee = (material_temperatures)
                                ? MaterialEmissivity(gg, fbnd, ngroups, unit_utils, vb,
                                                     nmat1, vu, b, k, j, i)
                                : emissivity.Next();
            const Real jj = (aa1 * ee + aa2) * aa3;
            const Real sf =
                (cdtsigt > 0.0) ? (cdtsigs * jj + cdtsiga * ee) / cdtsigt : 0.0;
            vs(b, ccrad::source(gg), k, j, i) = sf;
            const auto tau = FaceTaus(vb, coords, ndim, coupling, gg, b, k, j, i);
            for (int aa = 0; aa < nangles; ++aa) {
              Real gs = 0.0;
              const Real g1 = G1Coef(coords, cp, NDIR, ndim, wght, gflx, arcw, numn, indn,
                                     ivol, mcw, split_g1, nchain, tau, aa, k, j, i, gs);
              Real &ii = vo(b, GAI(nangles, gg, aa), k, j, i);
              // clang-format off
              ii = std::max(ii + ((cdtsigs * jj +
                                   cdtsiga * ee -
                                   cdtsigt * ii -
                                   gs * sf) / (g1 + cdtsigt)), 0.0);
              // clang-format on
            }
          }
        } else {
          // No absorption, emission or scattering this iteration (root failed), so the
          // cell's own source function enters the face fluxes at its current value (as
          // in JacobiFeedback)
          for (int gg = 0; gg < ngroups; ++gg) {
            const Real &sf = vs(b, ccrad::source(gg), k, j, i);
            const auto tau = FaceTaus(vb, coords, ndim, coupling, gg, b, k, j, i);
            for (int aa = 0; aa < nangles; ++aa) {
              Real gs = 0.0;
              const Real g1 = G1Coef(coords, cp, NDIR, ndim, wght, gflx, arcw, numn, indn,
                                     ivol, mcw, split_g1, nchain, tau, aa, k, j, i, gs);
              Real &ii = vo(b, GAI(nangles, gg, aa), k, j, i);
              ii = std::max(ii - gs * sf / g1, 0.0);
            }
          }
        }
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Jacobi::JacobiFeedback
//! \brief Difference moments to update fluid conserved variables after Jacobi update
template <class temperature>
TaskStatus JacobiFeedback(MeshData<Real> *rbase, MeshData<Real> *riter,
                          MeshData<Real> *rout, MeshData<Real> *ubase, const Real dt) {
  if (rout->NumBlocks() == 0) return TaskStatus::complete;
  auto pm = rbase->GetParentPointer();
  auto jacobi_pkg = pm->packages.Get(pkg_name);
  if (!(jacobi_pkg->Param<bool>("affect_fluid"))) return TaskStatus::complete;
  const bool split_g1 = jacobi_pkg->Param<bool>("split_g1");
  const int nchain = jacobi_pkg->Param<int>("chain_length");
  const bool coupling = jacobi_pkg->Param<bool>("coupling");

  // Indexing
  const int ndim = pm->ndim;
  const bool multid = ndim > 1;
  const bool threed = ndim > 2;
  const int ngroups = jacobi_pkg->Param<int>("ngroups");
  const int nangles = jacobi_pkg->Param<int>("nangles");

  // Extract angular grid params
  const auto agrid = GetAngularGridArrays(jacobi_pkg);
  const auto &cp = agrid.cart_pos;
  const auto &gflx = agrid.gflux;
  const auto &arcw = agrid.arc_weights;
  const auto &wght = agrid.weights;
  const auto &numn = agrid.num_neighbors;
  const auto &indn = agrid.ind_neighbors;

  // Utilities
  const auto unit_utils = jacobi_pkg->Param<UnitUtils>("unit_utils");
  const Real cdt = unit_utils.c * dt;

  // Packing
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  namespace ccr = cell_variables::cell_averaged::rad;
  auto &resolved_pkgs = pm->resolved_packages;
  static auto desc_g =
      MakePackDescriptor<ccr::aa, ccr::ss, ccr::temperature>(resolved_pkgs.get());
  static auto desc_i = MakePackDescriptor<ccr::intensity>(resolved_pkgs.get());
  static auto desc_s = MakePackDescriptor<ccr::source>(resolved_pkgs.get());
  using internal_energy = typename CoupledFields<temperature>::internal_energy;
  static auto desc_u =
      MakePackDescriptor<internal_energy, temperature, cm::rho, cm::specific_heat,
                         cm::lr_cache, cm::lT_cache, cm::ionization_zbar, ccmat::rho,
                         ccmat::total_material_energy, cm::temperature,
                         ccr::material_temperature>(resolved_pkgs.get());
  auto vu = desc_u.GetPack(ubase);
  auto vg = desc_g.GetPack(rbase);
  auto vb = desc_i.GetPack(rbase);
  auto vi = desc_i.GetPack(riter);
  auto vo = desc_i.GetPack(rout);
  auto vs = desc_s.GetPack(riter);
  auto vso = desc_s.GetPack(rout);

  // Angular flux indexing
  const auto NDIR = AngularFluxDirs();

  auto &materials = pm->packages.Get("materials");
  const auto &eos =
      materials->Param<RiotEOS::EOS_Array_t>(CoupledFields<temperature>::eos_name);
  const auto &eos_map = materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
  const bool separate_temperatures = Materials::SeparateTemperatures(pm);
  // In relaxation mode the radiation temperature is the advanced cell (or electron)
  // temperature. PTE recovers it in the closure from the old value, as on main.
  const bool relaxation = Closure::RelaxationMode(pm);
  const bool common_temperature =
      relaxation && !CoupledFields<temperature>::electrons && !separate_temperatures;
  // Compute feedback
  auto idx_space =
      RiotFlatLoop::GetIndexSpace(IndexDomain::interior, vo.GetNBlocks(), rbase);
  RiotFlatLoop::four_d(
      "JacobiFeedback::Moments", idx_space,
      KOKKOS_LAMBDA(const int &b, const int &k, const int &j, const int &i) {
        // Extract coordinates
        auto &coords = vg.GetCoordinates(b);
        const Real ivol = 0.5 * cdt / coords.CellVolume(k, j, i);

        // The energy the matter gains
        Real dE = 0.0;
        for (int gg = 0; gg < ngroups; ++gg) {
          Real er_old = 0.0;
          Real er_new = 0.0;
          const auto tau = FaceTaus(vg, coords, ndim, coupling, gg, b, k, j, i);
          for (int aa = 0; aa < nangles; ++aa) {
            // Collapsed indexing
            const int n = GAI(nangles, gg, aa);

            // Compute Jacobi coefficients
            // clang-format off
            Real g1p = 1.0, g1pp = 0.0;
            std::array<Real, 6> gn = {0.0};
            GCoef<X1DIR>(coords, cp, NDIR, ivol, split_g1,
                         tau, aa, k, j, i, g1p, g1pp, gn[0], gn[1]);
            if (multid) GCoef<X2DIR>(coords, cp, NDIR, ivol, split_g1,
                                     tau, aa, k, j, i, g1p, g1pp, gn[2], gn[3]);
            if (threed) GCoef<X3DIR>(coords, cp, NDIR, ivol, split_g1,
                                     tau, aa, k, j, i, g1p, g1pp, gn[4], gn[5]);
            // clang-format on

            // Backtrack contributions from g2-g7 and gn
            Real df = g1pp * vi(b, n, k, j, i);
            df += (gn[0] * vi(b, n, k, j, i - 1) + gn[1] * vi(b, n, k, j, i + 1));
            df += multid * (gn[2] * vi(b, n, k, j - multid, i) +
                            gn[3] * vi(b, n, k, j + multid, i));
            df += threed * (gn[4] * vi(b, n, k - threed, j, i) +
                            gn[5] * vi(b, n, k + threed, j, i));

            // Source function part of the face flux: lagged neighbors (identical to
            // JacobiUpdate) and the cell's own (advanced) source function from ApplyRHS,
            // whose coefficient gs includes the angular edges below
            // clang-format off
            Real gs = 0.0;
            df += SourceFlux<X1DIR>(vs, coords, cp, NDIR, ivol,
                                    tau, aa, b, gg, k, j, i, gs);
            if (multid) df += SourceFlux<X2DIR>(vs, coords, cp, NDIR, ivol,
                                                tau, aa, b, gg, k, j, i, gs);
            if (threed) df += SourceFlux<X3DIR>(vs, coords, cp, NDIR, ivol,
                                                tau, aa, b, gg, k, j, i, gs);
            // clang-format on

            [[maybe_unused]] auto &wght_ = wght;
            [[maybe_unused]] auto &numn_ = numn;
            [[maybe_unused]] auto &gflx_ = gflx;
            [[maybe_unused]] auto &arcw_ = arcw;
            [[maybe_unused]] auto &indn_ = indn;
            [[maybe_unused]] auto &nchain_ = nchain;
            if constexpr (do_angular_fluxes) {
              const Real mcw_ix1 =
                  -cdt * InverseRadiusForAngularFlux(coords, i) / wght_(aa);
              const auto [blo, bhi] = ChainWeights(cp, NDIR, wght_, nchain_, tau, aa);
              for (int nb = 0; nb < numn_(aa); ++nb) {
                const Real na = mcw_ix1 * gflx_(aa, nb) * arcw_(aa, nb);
                const Real ab = AngularWeight(indn_, aa, nb, blo, bhi);
                g1p += (na > 0) * ab * na;
                df +=
                    (na < 0) * ab * na * vi(b, GAI(nangles, gg, indn_(aa, nb)), k, j, i);
                gs += (1.0 - ab) * na;
              }
            }
            df += gs * vso(b, ccr::source(gg), k, j, i);

            // Compute change in moments from coupling term
            // ...Jiang 21, Equation (22)...
            //      g1 I^{m+1} - Ic == RHS
            // ...where...
            //      Ic = I^m - (g2 I^{m+1}_{i+1} + g3 I^{m+1}_{i-1} + ...)
            // ...such that...
            //      I^{m+1} - RHS == Ic + (1 - g1) * I^{m+1}
            // ...and...
            //      \Delta Er == \int [ I^{m+1} ] dW - \int [ I^{m+1} - RHS ] dW
            const Real &iio = vo(b, n, k, j, i);
            const Real &iib = vb(b, n, k, j, i);
            er_new += wght(aa) * iio;
            er_old += wght(aa) * (iib - df + (1.0 - g1p) * iio);
          }

          dE += er_old - er_new;
        }
        if (common_temperature)
          vu(b, temperature(), k, j, i) = vg(b, ccr::temperature(), k, j, i);
        [[maybe_unused]] auto &eos_ = eos;
        [[maybe_unused]] auto &eos_map_ = eos_map;
        [[maybe_unused]] auto &nphase_ = nphase;
        [[maybe_unused]] const bool separate_ = separate_temperatures;
        if constexpr (CoupledFields<temperature>::electrons) {
          if (relaxation)
            vu(b, temperature(), k, j, i) = vg(b, ccr::temperature(), k, j, i);
          vu(b, internal_energy(), k, j, i) += dE;
          // In relaxation mode the electrons belong to the cell rather than to the E_m
          if (!relaxation)
            RadiationShared::ShareElectronFeedback(eos_, eos_map_, dE, vu, b, k, j, i);
        } else {
          // Into E_m, from the temperatures before the solve to the advanced ones
          std::array<int, RiotLimits::MAX_MATERIALS> map;
          RiotEOS::FillEosMap<ccmat::rho>(vu, b, vu.GetSize(b, ccmat::rho()), eos_map_,
                                          nphase_, map);
          Closure::DepositEnergy(
              dE, eos_, map.data(), vu, b, k, j, i,
              [&](const int m) { return vu(b, cm::temperature(m), k, j, i); },
              [&](const int m) {
                return separate_ ? vu(b, ccr::material_temperature(m), k, j, i)
                                 : vu(b, temperature(), k, j, i);
              });
        }
      });

  return TaskStatus::complete;
}

template std::shared_ptr<StateDescriptor>
Initialize<cell_variables::cell_averaged::bulk::temperature>(ParameterInput *pin,
                                                             StateDescriptor *materials);
template std::shared_ptr<StateDescriptor>
Initialize<cell_variables::cell_averaged::bulk::electron_temperature>(
    ParameterInput *pin, StateDescriptor *materials);
template TaskCollection JacobiTasks<cell_variables::cell_averaged::bulk::temperature>(
    Mesh *pm, parthenon::SimTime &tm, const Real dt);
template TaskCollection
JacobiTasks<cell_variables::cell_averaged::bulk::electron_temperature>(
    Mesh *pm, parthenon::SimTime &tm, const Real dt);

} // namespace Jacobi
