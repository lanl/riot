//========================================================================================
// (C) (or copyright) 2024-2026. Triad National Security, LLC. All rights reserved.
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

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>

#include <ports-of-call/robust_utils.hpp>

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>
#include <solvers/bicgstab_solver.hpp>
#include <utils/error_checking.hpp>

#include <singularity-eos/eos/eos.hpp>

#include "hydro/hydro.hpp"
#include "ionization/conduction_solver.hpp"
#include "ionization.hpp"
#include "ionization_base.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "riot_driver.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "strength/strength.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Ionization {

using RiotLimits::MAX_MATERIALS;

namespace {

#ifndef NDEBUG
// Debug-build check of the analytic conduction Jacobian. A perturbation v of the iterate
// is applied to the analytic operator and compared with the finite-difference
// directional derivative [R(T + eps v) - R(T)] / eps of the nonlinear residual.
constexpr Real kJacobianCheckEpsilon = 1.e-6;
constexpr Real kJacobianCheckWarnTolerance = 5.e-2;

// Save the iterate and its residual, and form the direction v = w T with w a rough
// (cell-to-cell varying) pattern in [-1, 1].
template <TransportSpecies Species>
TaskStatus PrepareJacobianCheck(MeshData<Real> *md_base, MeshData<Real> *md_direction,
                                MeshData<Real> *md_T0, MeshData<Real> *md_R0,
                                MeshData<Real> *md_rhs) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ConductionTemperatureVar<Species>>(md_base);
  auto residual = riot::MakePack<Ionization::delta>(md_rhs);
  auto direction = riot::MakePack<Ionization::delta>(md_direction);
  auto T0 = riot::MakePack<Ionization::delta>(md_T0);
  auto R0 = riot::MakePack<Ionization::delta>(md_R0);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, direction.GetNBlocks(),
                                     md_direction, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature = RiotLoop::make_var_view(idx_range, state,
                                                   ConductionTemperatureVar<Species>());
        auto rhs = RiotLoop::make_var_view(idx_range, residual, Ionization::delta());
        auto dir = RiotLoop::make_var_view(idx_range, direction, Ionization::delta());
        auto t0 = RiotLoop::make_var_view(idx_range, T0, Ionization::delta());
        auto r0 = RiotLoop::make_var_view(idx_range, R0, Ionization::delta());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          const Real w = std::sin(1.7 * i + 2.3 * j + 0.9 * k + 0.3 * b);
          t0(kji) = temperature(kji);
          r0(kji) = rhs(kji);
          dir(kji) = w * temperature(kji);
        });
      });
  return TaskStatus::complete;
}

// Set the live temperature to T0 + eps v (v = 0 restores the saved iterate).
template <TransportSpecies Species>
TaskStatus SetJacobianCheckTemperature(MeshData<Real> *md_base,
                                       MeshData<Real> *md_direction,
                                       MeshData<Real> *md_T0, const Real eps) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ConductionTemperatureVar<Species>>(md_base);
  auto direction = riot::MakePack<Ionization::delta>(md_direction);
  auto T0 = riot::MakePack<Ionization::delta>(md_T0);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, direction.GetNBlocks(),
                                     md_direction, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature = RiotLoop::make_var_view(idx_range, state,
                                                   ConductionTemperatureVar<Species>());
        auto dir = RiotLoop::make_var_view(idx_range, direction, Ionization::delta());
        auto t0 = RiotLoop::make_var_view(idx_range, T0, Ionization::delta());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          temperature(kji) = t0(kji) + eps * dir(kji);
        });
      });
  return TaskStatus::complete;
}

// Replace the direction by (finite-difference product) - (analytic product).
TaskStatus FormJacobianCheckDifference(MeshData<Real> *md_rhs,
                                       MeshData<Real> *md_direction,
                                       MeshData<Real> *md_analytic,
                                       MeshData<Real> *md_R0) {
  using TE = parthenon::TopologicalElement;
  auto residual = riot::MakePack<Ionization::delta>(md_rhs);
  auto direction = riot::MakePack<Ionization::delta>(md_direction);
  auto analytic = riot::MakePack<Ionization::delta>(md_analytic);
  auto R0 = riot::MakePack<Ionization::delta>(md_R0);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, direction.GetNBlocks(),
                                     md_direction, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto rhs = RiotLoop::make_var_view(idx_range, residual, Ionization::delta());
        auto dir = RiotLoop::make_var_view(idx_range, direction, Ionization::delta());
        auto an = RiotLoop::make_var_view(idx_range, analytic, Ionization::delta());
        auto r0 = RiotLoop::make_var_view(idx_range, R0, Ionization::delta());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real finite_difference = (rhs(kji) - r0(kji)) / kJacobianCheckEpsilon;
          dir(kji) = finite_difference - an(kji);
        });
      });
  return TaskStatus::complete;
}

TaskStatus
ReportJacobianCheck(std::shared_ptr<parthenon::AllReduce<Real>> difference_norm,
                    std::shared_ptr<parthenon::AllReduce<Real>> analytic_norm,
                    const char *species) {
  const Real relative =
      std::sqrt(difference_norm->val / std::max(analytic_norm->val, Real(1.e-300)));
  if (parthenon::Globals::my_rank == 0) {
    std::printf("# conduction Jacobian check (%s): |Jv_fd - Jv_analytic| / |Jv_analytic| "
                "= %.3e\n",
                species, relative);
  }
  if (!(relative <= kJacobianCheckWarnTolerance)) {
    PARTHENON_WARN(
        "The analytic conduction Jacobian disagrees with the finite-difference "
        "directional derivative of the residual");
  }
  return TaskStatus::complete;
}
#endif // NDEBUG

} // namespace

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskCollection Ionization::RefreshDerivedStep
//! \brief Recompute the derived thermodynamic state after a conduction step.
//!
//! Conduction replaces the conserved electron/material energies (and the temperature) but
//! does not touch quantities derived from them: electron pressure, total pressure, bulk
//! modulus, per-material energies, ionization state, ... The next hydro stage reads
//! those directly, so without this step it works from a state that is inconsistent with
//! the conserved energies by an amount that grows with the energy conduction moved.
template <TransportSpecies Species>
parthenon::TaskCollection RefreshDerivedStep(Mesh *pm, parthenon::SimTime &tm,
                                             const Real dt) {
  parthenon::TaskCollection tc;
  parthenon::TaskID none(0);

  auto &options = pm->packages.Get("ionization");
  const bool conduction_enabled =
      (Species == TransportSpecies::Electron)
          ? options->Param<bool>("electron_thermal_conduction")
          : options->Param<bool>("ion_thermal_conduction");
  if (!conduction_enabled) return tc;

  const int num_partitions = pm->DefaultNumPartitions();
  parthenon::TaskRegion &tr = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &tl = tr[i];
    auto &mdpart = pm->mesh_data.GetOrAdd("base", i);
    RiotUtils::AddOperatorSplitFinalizeTasks(tl, none, mdpart);
  }

  return tc;
}

template parthenon::TaskCollection
RefreshDerivedStep<TransportSpecies::Electron>(Mesh *pm, parthenon::SimTime &tm,
                                               const Real dt);
template parthenon::TaskCollection
RefreshDerivedStep<TransportSpecies::Ion>(Mesh *pm, parthenon::SimTime &tm,
                                          const Real dt);


template <TransportSpecies Species>
TaskStatus CalculateConductionStartTemperatureMinimum(
    MeshData<Real> *md, parthenon::AllReduce<Real> *temperature_minimum) {
  using TE = parthenon::TopologicalElement;
  auto star = riot::MakePack<Ionization::conduction_temperature_star>(md);
  using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
  auto idx_space =
      rt::GetIndexSpace(IndexDomain::entire, 0, star.GetNBlocks(), md, TE::CC);
  const Real local_minimum = RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        auto temperature_star = RiotLoop::make_var_view(
            idx_range, star, Ionization::conduction_temperature_star());
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &minimum) {
          minimum = std::min(minimum, temperature_star(idx));
        });
      });
  temperature_minimum->val = std::min(temperature_minimum->val, local_minimum);
  return TaskStatus::complete;
}

template <TransportSpecies Species>
TaskStatus
EnforceConductionTemperatureFloor(MeshData<Real> *md_base,
                                  std::shared_ptr<ConductionNewtonControl> control) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ConductionTemperatureVar<Species>>(md_base);
  const Real temperature_floor = control->temperature_floor;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto temperature_view = RiotLoop::make_var_view(
            idx_range, state, ConductionTemperatureVar<Species>());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          Real &temperature = temperature_view(kji);
          if (std::isfinite(temperature)) {
            temperature = std::max(temperature_floor, temperature);
          }
        });
      });
  return TaskStatus::complete;
}


TaskStatus
PrepareConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> residual_norm,
                            std::shared_ptr<ConductionNewtonControl> control,
                            std::shared_ptr<Real> linear_tolerance, Mesh *pmesh);
TaskStatus
EvaluateConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> physical_norm,
                             std::shared_ptr<ConductionNewtonControl> control,
                             Mesh *pmesh);
TaskStatus
ConductionLineSearchCompletion(std::shared_ptr<ConductionNewtonControl> control);
TaskStatus
SetConductionPositiveStep(std::shared_ptr<parthenon::AllReduce<Real>> positive_step,
                          std::shared_ptr<parthenon::AllReduce<Real>> correction_norm,
                          std::shared_ptr<ConductionNewtonControl> control, Mesh *pmesh);
TaskStatus
ConductionNewtonIterationCompletion(std::shared_ptr<ConductionNewtonControl> control,
                                    Mesh *pmesh, int partition);
TaskStatus
RequireConductionNewtonConvergence(std::shared_ptr<ConductionNewtonControl> control,
                                   Mesh *pmesh);


//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskCollection Ionization::ConductionStepAttempt
//! \brief Construct one nonlinear conduction attempt over the full step dt.
//!
//! Saves the start-of-step state (T*, E*), forms the residual
//! R(T) = E(T) - E* + dt div(F(T)), and iterates Newton steps J delta = -R (analytic
//! Jacobian, BiCGSTAB with a multigrid preconditioner) with a backtracking line search
//! until the RMS relative residual meets conduction_nonlinear_tolerance. The conserved
//! energy is then replaced by E* - dt div(F) from the converged fluxes so that the update
//! is exactly conservative. The attempt fails (and the caller restores the start-of-step
//! temperature) if Newton does not converge.
template <TransportSpecies Species>
parthenon::TaskCollection
ConductionStepAttempt(Mesh *pmesh, parthenon::SimTime &tm, const Real dt,
                      const bool accumulate_timestep_criterion,
                      std::shared_ptr<ConductionNewtonControl> &attempt_control) {

  parthenon::TaskCollection tc;
  parthenon::TaskID none(0);

  auto &pkg = pmesh->packages.Get("ionization");

  if (Species == TransportSpecies::Electron) {
    const bool electron_thermal_conduction =
        pkg->Param<bool>("electron_thermal_conduction");
    if (!electron_thermal_conduction) return tc;
  } else {
    const bool ion_thermal_conduction = pkg->Param<bool>("ion_thermal_conduction");
    if (!ion_thermal_conduction) return tc;
  }

  namespace ccbulk = cell_variables::cell_averaged::bulk;
  const std::string conduction_base_container = "conduction_base";
  const std::string conduction_u_container = "conduction_u";
  const std::string conduction_rhs_container = "conduction_rhs";

  using solver_t = parthenon::solvers::BiCGSTABSolver<LinearizedDiffusionEquation<delta>>;
  using conduction_aux_vars_tl =
      parthenon::TypeList<D, Dresponse_low, Dresponse_high, diag_loc, delta,
                          conduction_energy_star, conduction_temperature_star,
                          conduction_temperature_iterate, conduction_nonlinear_residual>;

  using all_vars_tl = parthenon::concatenate_type_lists_t<
      parthenon::TypeList<ccbulk::electron_temperature, ccbulk::temperature>,
      conduction_aux_vars_tl>;

  std::shared_ptr<solver_t> bicgstab_solver =
      pkg->Param<std::shared_ptr<solver_t>>("MGBiCGSTABsolver");
  *pkg->MutableParam<Real>("dt") = dt;

  // With inexact-Newton forcing the relative tolerance of the linear solve is reset at
  // the start of every nonlinear iteration through this pointer (shared with the solver).
  std::shared_ptr<Real> linear_tolerance;
  if (pkg->Param<bool>("conduction_linear_forcing")) {
    linear_tolerance = bicgstab_solver->GetParams().relative_residual_tolerance;
  }

  const int num_partitions = pmesh->DefaultNumPartitions();
  parthenon::TaskRegion &tr = tc.AddRegion(num_partitions);
  auto reductions =
      pkg->Param<std::shared_ptr<ConductionReductions>>("conduction_reductions");
  reductions->Reset();
  auto newton_residual_norm = reductions->residual_norm;
  auto newton_positive_step = reductions->positive_step;
  auto newton_correction_norm = reductions->correction_norm;
  auto newton_temperature_minimum = reductions->temperature_minimum;
  auto newton_control = std::make_shared<ConductionNewtonControl>();
  attempt_control = newton_control;
  const int max_newton_iterations =
      pkg->Param<int>("conduction_nonlinear_max_iterations");
  const int max_line_search_evaluations =
      pkg->Param<bool>("conduction_line_search")
          ? pkg->Param<int>("conduction_line_search_max_backtracks") + 1
          : 1;

  for (int i = 0; i < num_partitions; i++) {
    auto &tl = tr[i];
    auto &md_base = pmesh->mesh_data.GetOrAdd("base", i);

    // core container used by solver
    auto &md = pmesh->mesh_data.Add(conduction_base_container, md_base,
                                    parthenon::GetNames<all_vars_tl>());
    auto &md_u = pmesh->mesh_data.Add(conduction_u_container, md, {delta::name()});

    // holds solution
    auto &md_rhs = pmesh->mesh_data.Add(conduction_rhs_container, md, {delta::name()});
    using temperature =
        std::conditional_t<Species == TransportSpecies::Electron,
                           ccbulk::electron_temperature, ccbulk::temperature>;
    // The container name must be species specific: the field list differs between the
    // electron and ion steps and a container cannot be re-requested with another list.
    const std::string temperature_container = Species == TransportSpecies::Electron
                                                  ? "conduction_temperature_electron"
                                                  : "conduction_temperature_ion";
    auto &md_temperature = pmesh->mesh_data.AddShallow(temperature_container, md_base,
                                                       {temperature::name()});

    // Build the solver base container from base on the multigrid partitions too
    RiotUtils::AddMultigridSolverContainers(pmesh, i, conduction_base_container,
                                            parthenon::GetNames<all_vars_tl>());

    const bool multilevel = pmesh->multilevel;

    auto reset_temperature_minimum = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, none,
        [](parthenon::AllReduce<Real> *temperature_minimum) {
          temperature_minimum->val = std::numeric_limits<Real>::max();
          return TaskStatus::complete;
        },
        newton_temperature_minimum.get());
    auto save_star =
        tl.AddTask(reset_temperature_minimum, SaveConductionNewtonState<Species>,
                   md_base.get(), md.get());
    auto local_temperature_minimum =
        tl.AddTask(TaskQualifier::local_sync, save_star,
                   CalculateConductionStartTemperatureMinimum<Species>, md.get(),
                   newton_temperature_minimum.get());
    auto start_temperature_minimum =
        tl.AddTask(TaskQualifier::once_per_region, local_temperature_minimum,
                   &parthenon::AllReduce<Real>::StartReduce,
                   newton_temperature_minimum.get(), MPI_MIN);
    auto global_temperature_minimum =
        tl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync,
                   start_temperature_minimum, &parthenon::AllReduce<Real>::CheckReduce,
                   newton_temperature_minimum.get());
    auto set_temperature_floor = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync,
        global_temperature_minimum,
        [](std::shared_ptr<parthenon::AllReduce<Real>> temperature_minimum,
           std::shared_ptr<ConductionNewtonControl> control) {
          PARTHENON_REQUIRE(std::isfinite(temperature_minimum->val),
                            "The start-of-step conduction temperature minimum must be "
                            "finite");
          control->temperature_floor = temperature_minimum->val;
          return TaskStatus::complete;
        },
        newton_temperature_minimum, newton_control);

    // Form the true nonlinear residual at the initial EOS-consistent state.
    parthenon::TaskID initial_conductivity;
    if constexpr (Species == TransportSpecies::Electron) {
      initial_conductivity =
          tl.AddTask(set_temperature_floor, CalculateElectronThermalDiffusionCoefficient,
                     md_base.get(), md.get(), dt);
    } else {
      initial_conductivity =
          tl.AddTask(set_temperature_floor, CalculateIonThermalDiffusionCoefficient,
                     md_base.get(), md.get(), dt);
    }
    // SetLocal reuses the ionization state the conductivity kernel leaves in
    // cm::ionization_zbar, so it must run after it.
    auto initial_diagonal =
        tl.AddTask(initial_conductivity, SetLocal<Species>, md_base.get(), md.get());
    auto initial_flux = tl.AddTask(initial_conductivity,
                                   CalculateRHSFluxes<temperature, D, delta>, md, md_rhs);
    auto initial_correct_flux =
        tl.AddTask(initial_flux, CorrectRefinementBoundaryFluxes<delta>, md_rhs);
    auto initial_zero_rhs = tl.AddTask(
        initial_correct_flux,
        parthenon::solvers::utils::SetToZero<parthenon::TypeList<delta>>, md_rhs);
    auto initial_flux_divergence =
        AddFluxContribution<delta>(tl, initial_zero_rhs, md_rhs, md_rhs);
    auto initial_residual = tl.AddTask(initial_flux_divergence | initial_diagonal,
                                       AddConductionEnergyResidual<Species>,
                                       md_base.get(), md.get(), md_rhs.get());
    parthenon::TaskID base_residual = initial_residual;
#ifndef NDEBUG
    if (pkg->Param<bool>("conduction_check_jacobian")) {
      // Compare J v from the analytic operator with the finite-difference derivative of
      // the residual, then re-evaluate the residual at the unperturbed iterate so the
      // nonlinear solve starts from exactly the state it would have without the check.
      auto &md_direction =
          pmesh->mesh_data.Add("conduction_check_direction", md, {delta::name()});
      auto &md_analytic =
          pmesh->mesh_data.Add("conduction_check_analytic", md, {delta::name()});
      auto &md_T0 = pmesh->mesh_data.Add("conduction_check_T0", md, {delta::name()});
      auto &md_R0 = pmesh->mesh_data.Add("conduction_check_R0", md, {delta::name()});
      auto difference_norm = reductions->jacobian_check_difference_norm;
      auto analytic_norm = reductions->jacobian_check_analytic_norm;

      // conductivity, local EOS terms, fluxes, and residual at the current temperature
      auto evaluate_residual = [&](parthenon::TaskID dependency) {
        parthenon::TaskID conductivity;
        if constexpr (Species == TransportSpecies::Electron) {
          conductivity =
              tl.AddTask(dependency, CalculateElectronThermalDiffusionCoefficient,
                         md_base.get(), md.get(), dt);
        } else {
          conductivity = tl.AddTask(dependency, CalculateIonThermalDiffusionCoefficient,
                                    md_base.get(), md.get(), dt);
        }
        auto diagonal =
            tl.AddTask(conductivity, SetLocal<Species>, md_base.get(), md.get());
        auto flux = tl.AddTask(conductivity, CalculateRHSFluxes<temperature, D, delta>,
                               md, md_rhs);
        auto correct = tl.AddTask(flux, CorrectRefinementBoundaryFluxes<delta>, md_rhs);
        auto zero = tl.AddTask(
            correct, parthenon::solvers::utils::SetToZero<parthenon::TypeList<delta>>,
            md_rhs);
        auto divergence = AddFluxContribution<delta>(tl, zero, md_rhs, md_rhs);
        return tl.AddTask(divergence | diagonal, AddConductionEnergyResidual<Species>,
                          md_base.get(), md.get(), md_rhs.get());
      };

      auto prepare =
          tl.AddTask(initial_residual, PrepareJacobianCheck<Species>, md_base.get(),
                     md_direction.get(), md_T0.get(), md_R0.get(), md_rhs.get());
      auto exchange_direction =
          parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
              prepare, tl, md_direction, multilevel);
      auto analytic_product = LinearizedDiffusionEquation<delta>().Ax(
          tl, exchange_direction, md, md_direction, md_analytic);
      auto perturb = tl.AddTask(analytic_product, SetJacobianCheckTemperature<Species>,
                                md_base.get(), md_direction.get(), md_T0.get(),
                                kJacobianCheckEpsilon);
      auto exchange_perturbed =
          parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
              perturb, tl, md_temperature, multilevel);
      auto perturbed_residual = evaluate_residual(exchange_perturbed);
      auto difference =
          tl.AddTask(perturbed_residual, FormJacobianCheckDifference, md_rhs.get(),
                     md_direction.get(), md_analytic.get(), md_R0.get());
      auto difference_dot =
          parthenon::solvers::utils::DotProduct<parthenon::TypeList<delta>>(
              difference, tl, difference_norm.get(), md_direction, md_direction);
      auto analytic_dot =
          parthenon::solvers::utils::DotProduct<parthenon::TypeList<delta>>(
              difference, tl, analytic_norm.get(), md_analytic, md_analytic);
      auto report = tl.AddTask(
          TaskQualifier::once_per_region | TaskQualifier::local_sync,
          difference_dot | analytic_dot, ReportJacobianCheck, difference_norm,
          analytic_norm, Species == TransportSpecies::Electron ? "electron" : "ion");
      auto restore = tl.AddTask(report, SetJacobianCheckTemperature<Species>,
                                md_base.get(), md_direction.get(), md_T0.get(), Real(0));
      auto exchange_restored =
          parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
              restore, tl, md_temperature, multilevel);
      base_residual = evaluate_residual(exchange_restored);
    }
#endif // NDEBUG
    auto initial_residual_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_nonlinear_residual>>(
        base_residual, tl, newton_residual_norm.get(), md, md);

    auto [itl, newton_solve] =
        tl.AddSublist(initial_residual_norm, {1, max_newton_iterations});
    auto prepare_line_search =
        itl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync, none,
                    PrepareConductionLineSearch, newton_residual_norm, newton_control,
                    linear_tolerance, pmesh);

    // Solve the conductivity-aware approximate Newton Jacobian against the true
    // nonlinear residual. The local EOS derivative and the temperature response of the
    // face conductivity are both refreshed at every nonlinear iterate.
    parthenon::TaskID init_solve;
    parthenon::TaskID solve;
    init_solve = bicgstab_solver->AddSetupTasks(itl, prepare_line_search, i, pmesh);
    solve = bicgstab_solver->AddTasks(itl, init_solve, i, pmesh);
    auto exchange_correction =
        parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
            solve, itl, md_u, multilevel);
    auto correction_norm =
        parthenon::solvers::utils::DotProduct<parthenon::TypeList<delta>>(
            exchange_correction, itl, newton_correction_norm.get(), md_u, md_u);
    auto reset_positive_step = itl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, correction_norm,
        [](parthenon::AllReduce<Real> *positive_step) {
          positive_step->val = 1.0;
          return TaskStatus::complete;
        },
        newton_positive_step.get());
    auto local_positive_step =
        itl.AddTask(TaskQualifier::local_sync, reset_positive_step,
                    CalculateConductionPositiveStep<Species>, md_base.get(), md.get(),
                    md_u.get(), newton_positive_step.get());
    auto start_positive_step = itl.AddTask(
        TaskQualifier::once_per_region, local_positive_step,
        &parthenon::AllReduce<Real>::StartReduce, newton_positive_step.get(), MPI_MIN);
    auto global_positive_step = itl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, start_positive_step,
        &parthenon::AllReduce<Real>::CheckReduce, newton_positive_step.get());
    auto set_positive_step =
        itl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync,
                    global_positive_step, SetConductionPositiveStep, newton_positive_step,
                    newton_correction_norm, newton_control, pmesh);

    auto [lsl, line_search] =
        itl.AddSublist(set_positive_step, {1, max_line_search_evaluations});
    auto trial_temperature =
        lsl.AddTask(none, ApplyConductionNewtonTemperature<Species>, md_base.get(),
                    md.get(), md_u.get(), newton_control);
    auto exchange_trial_temperature =
        parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
            trial_temperature, lsl, md_temperature, multilevel);
    auto floor_trial_temperature = lsl.AddTask(exchange_trial_temperature,
                                               EnforceConductionTemperatureFloor<Species>,
                                               md_base.get(), newton_control);
    parthenon::TaskID trial_conductivity;
    if constexpr (Species == TransportSpecies::Electron) {
      trial_conductivity = lsl.AddTask(floor_trial_temperature,
                                       CalculateElectronThermalDiffusionCoefficient,
                                       md_base.get(), md.get(), dt);
    } else {
      trial_conductivity =
          lsl.AddTask(floor_trial_temperature, CalculateIonThermalDiffusionCoefficient,
                      md_base.get(), md.get(), dt);
    }
    // SetLocal reuses the ionization state the conductivity kernel leaves in
    // cm::ionization_zbar, so it must run after it.
    auto trial_diagonal =
        lsl.AddTask(trial_conductivity, SetLocal<Species>, md_base.get(), md.get());
    auto trial_flux = lsl.AddTask(trial_conductivity,
                                  CalculateRHSFluxes<temperature, D, delta>, md, md_rhs);
    auto correct_trial_flux =
        lsl.AddTask(trial_flux, CorrectRefinementBoundaryFluxes<delta>, md_rhs);
    auto zero_trial_divergence = lsl.AddTask(
        correct_trial_flux,
        parthenon::solvers::utils::SetToZero<parthenon::TypeList<delta>>, md_rhs);
    auto trial_flux_divergence =
        AddFluxContribution<delta>(lsl, zero_trial_divergence, md_rhs, md_rhs);
    // Trial temperatures are nonlinear scratch states. Evaluate their EOS energy and
    // flux residual without projecting the live conserved energy onto the trial flux.
    auto physical_residual = lsl.AddTask(trial_flux_divergence | trial_diagonal,
                                         AddConductionEnergyResidual<Species>,
                                         md_base.get(), md.get(), md_rhs.get());
    auto physical_residual_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_nonlinear_residual>>(
        physical_residual, lsl, newton_residual_norm.get(), md, md);
    auto evaluate_line_search =
        lsl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync,
                    physical_residual_norm, EvaluateConductionLineSearch,
                    newton_residual_norm, newton_control, pmesh);
    lsl.AddTask(TaskQualifier::completion, evaluate_line_search,
                ConductionLineSearchCompletion, newton_control);

    auto save_iterate = itl.AddTask(line_search, SaveConductionNewtonIterate<Species>,
                                    md_base.get(), md.get());
    auto sync = itl.AddTask(TaskQualifier::local_sync, save_iterate,
                            []() { return TaskStatus::complete; });
    itl.AddTask(TaskQualifier::completion, sync, ConductionNewtonIterationCompletion,
                newton_control, pmesh, i);

    auto require_convergence = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, newton_solve,
        RequireConductionNewtonConvergence, newton_control, pmesh);

    // Evaluate the AMR-corrected flux at the converged nonlinear temperature and make
    // the sole conservative energy update for this solve.
    parthenon::TaskID final_conductivity;
    if constexpr (Species == TransportSpecies::Electron) {
      final_conductivity =
          tl.AddTask(require_convergence, CalculateElectronThermalDiffusionCoefficient,
                     md_base.get(), md.get(), dt);
    } else {
      final_conductivity =
          tl.AddTask(require_convergence, CalculateIonThermalDiffusionCoefficient,
                     md_base.get(), md.get(), dt);
    }
    auto final_flux = tl.AddTask(final_conductivity,
                                 CalculateRHSFluxes<temperature, D, delta>, md, md_rhs);
    auto final_correct_flux =
        tl.AddTask(final_flux, CorrectRefinementBoundaryFluxes<delta>, md_rhs);
    auto final_zero_divergence = tl.AddTask(
        final_correct_flux,
        parthenon::solvers::utils::SetToZero<parthenon::TypeList<delta>>, md_rhs);
    auto final_flux_divergence =
        AddFluxContribution<delta>(tl, final_zero_divergence, md_rhs, md_rhs);
    auto final_conservative_energy =
        tl.AddTask(final_flux_divergence, ReplaceEnergyFromConductionFlux<Species>,
                   md_base.get(), md.get(), md_rhs.get());

    // Keep the converged nonlinear temperature. Re-closing from energy here would
    // replace the conservative update by an EOS update and reintroduce a
    // solver-tolerance-sized conservation error.
    auto finalize_timestep = tl.AddTask(
        final_conservative_energy, FinalizeConductionTimestepCriterion<Species>,
        md_base.get(), md.get(), dt, accumulate_timestep_criterion);
  }

  return tc;
}

template <TransportSpecies Species>
parthenon::TaskCollection RestoreFailedConductionStep(Mesh *pmesh) {
  parthenon::TaskCollection tc;
  parthenon::TaskID none(0);
  const int num_partitions = pmesh->DefaultNumPartitions();
  auto &tr = tc.AddRegion(num_partitions);
  for (int partition = 0; partition < num_partitions; ++partition) {
    auto &md_base = pmesh->mesh_data.GetOrAdd("base", partition);
    auto &md = pmesh->mesh_data.GetOrAdd("conduction_base", partition);
    tr[partition].AddTask(none, RestoreConductionStarTemperature<Species>, md_base.get(),
                          md.get());
  }
  return tc;
}

parthenon::TaskCollection FailedConductionStep() {
  parthenon::TaskCollection tc;
  parthenon::TaskID none(0);
  auto &tr = tc.AddRegion(1);
  tr[0].AddTask(none, []() { return TaskStatus::fail; });
  return tc;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Ionization::ExecuteConductionStep
//! \brief Run one conduction attempt; if it fails, restore the start-of-step state and
//! retry as conduction_retry_substep_divisor substeps, recursing up to
//! conduction_retry_max_depth. Returns false if the step could not be completed.
template <TransportSpecies Species>
bool ExecuteConductionStep(Mesh *pmesh, parthenon::SimTime &tm, const Real dt,
                           const int depth, bool &completed_substep) {
  const auto &pkg = pmesh->packages.Get("ionization");
  if (pkg->Param<bool>("conduction_print_nonlinear") &&
      parthenon::Globals::my_rank == 0) {
    const char *species = Species == TransportSpecies::Electron ? "electron" : "ion";
    printf("Conduction %s attempt depth = %d dt = %.16e tm.dt = %.16e\n", species, depth,
           dt, tm.dt);
  }
  const auto timeout = pmesh->task_collection_timeout_in_seconds;
  std::shared_ptr<ConductionNewtonControl> attempt_control;
  auto status =
      ConductionStepAttempt<Species>(pmesh, tm, dt, completed_substep, attempt_control)
          .Execute(timeout);
  if (status == TaskListStatus::complete) {
    completed_substep = true;
    return true;
  }
  if (!attempt_control->convergence_checked || attempt_control->converged) return false;

  status = RestoreFailedConductionStep<Species>(pmesh).Execute(timeout);
  if (status != TaskListStatus::complete) return false;

  const int max_depth = pkg->Param<int>("conduction_retry_max_depth");
  if (depth >= max_depth) {
    if (parthenon::Globals::my_rank == 0) {
      printf("Conduction solve failed at retry depth %d with dt = %e\n", depth, dt);
    }
    return false;
  }

  const int divisor = pkg->Param<int>("conduction_retry_substep_divisor");
  const Real substep_dt = dt / divisor;
  if (parthenon::Globals::my_rank == 0) {
    printf("Retrying failed conduction solve at depth %d as %d substeps with dt = %e\n",
           depth, divisor, substep_dt);
  }
  for (int substep = 0; substep < divisor; ++substep) {
    if (!ExecuteConductionStep<Species>(pmesh, tm, substep_dt, depth + 1,
                                        completed_substep)) {
      return false;
    }
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskCollection Ionization::ConductionStep
//! \brief Advance thermal conduction, recursively substepping failed nonlinear solves.
template <TransportSpecies Species>
parthenon::TaskCollection ConductionStep(Mesh *pmesh, parthenon::SimTime &tm,
                                         const Real dt) {
  const auto &pkg = pmesh->packages.Get("ionization");
  const bool enabled = Species == TransportSpecies::Electron
                           ? pkg->Param<bool>("electron_thermal_conduction")
                           : pkg->Param<bool>("ion_thermal_conduction");
  bool completed_substep = false;
  const bool succeeded =
      !enabled || ExecuteConductionStep<Species>(pmesh, tm, dt, 0, completed_substep);
  *pkg->MutableParam<Real>("dt") = dt;
  if (succeeded) {
    return parthenon::TaskCollection();
  }
  return FailedConductionStep();
}

template parthenon::TaskCollection
ConductionStep<TransportSpecies::Electron>(Mesh *pmesh, parthenon::SimTime &tm,
                                           const Real dt);

template parthenon::TaskCollection
ConductionStep<TransportSpecies::Ion>(Mesh *pmesh, parthenon::SimTime &tm, const Real dt);


TaskStatus
PrepareConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> residual_norm,
                            std::shared_ptr<ConductionNewtonControl> control,
                            std::shared_ptr<Real> linear_tolerance, Mesh *pmesh) {
  const auto &pkg = pmesh->packages.Get("ionization");
  const std::size_t ncells = pmesh->GetNumberOfMeshBlockCells() * pmesh->nbtotal;
  control->baseline_residual_rms = std::sqrt(residual_norm->val / ncells);
  control->residual_rms = control->baseline_residual_rms;
  control->step = 1.0;
  control->positivity_step = 1.0;
  control->backtracks = 0;
  control->retry_line_search = false;
  control->line_search_failed = false;
  if (linear_tolerance) {
    // Inexact Newton (Eisenstat & Walker, choice 2): the linear system for this Newton
    // step only needs to be solved to a tolerance that scales with how fast the nonlinear
    // residual has been falling, eta_k = gamma (|F_k| / |F_{k-1}|)^alpha, safeguarded
    // against too-rapid decreases and clipped to [eta_min, eta_max].
    const Real eta_min = pkg->Param<Real>("conduction_linear_forcing_min");
    const Real eta_max = pkg->Param<Real>("conduction_linear_forcing_max");
    const Real gamma = pkg->Param<Real>("conduction_linear_forcing_gamma");
    const Real alpha = pkg->Param<Real>("conduction_linear_forcing_exponent");
    Real eta = eta_max;
    const Real ratio =
        control->baseline_residual_rms / control->previous_baseline_residual_rms;
    if (control->iteration > 0 && std::isfinite(ratio)) {
      eta = gamma * std::pow(ratio, alpha);
      const Real golden = 0.5 * (1.0 + std::sqrt(5.0));
      const Real safeguard = gamma * std::pow(control->linear_forcing, golden);
      if (safeguard > 0.1) eta = std::max(eta, safeguard);
      eta = std::min(eta_max, std::max(eta_min, eta));
    }
    control->linear_forcing = eta;
    *linear_tolerance = eta;
  }
  control->previous_baseline_residual_rms = control->baseline_residual_rms;
  if (pkg->Param<bool>("conduction_print_nonlinear") &&
      parthenon::Globals::my_rank == 0) {
    if (linear_tolerance) {
      printf("Conduction linear forcing eta = %e\n", control->linear_forcing);
    }
    printf("Conduction Newton initial RMS residual = %e\n",
           control->baseline_residual_rms);
  }
  return TaskStatus::complete;
}

TaskStatus
SetConductionPositiveStep(std::shared_ptr<parthenon::AllReduce<Real>> positive_step,
                          std::shared_ptr<parthenon::AllReduce<Real>> correction_norm,
                          std::shared_ptr<ConductionNewtonControl> control, Mesh *pmesh) {
  const auto &pkg = pmesh->packages.Get("ionization");
  const std::size_t ncells = pmesh->GetNumberOfMeshBlockCells() * pmesh->nbtotal;
  control->positivity_step = std::max(Real(0.0), std::min(Real(1.0), positive_step->val));
  control->step = control->positivity_step;
  if (pkg->Param<bool>("conduction_print_nonlinear") &&
      parthenon::Globals::my_rank == 0) {
    printf("Conduction Newton RMS correction = %e",
           std::sqrt(correction_norm->val / ncells));
    if (control->positivity_step < 1.0) {
      printf(" positivity step limit = %e", control->positivity_step);
    }
    printf("\n");
  }
  return TaskStatus::complete;
}

TaskStatus
EvaluateConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> physical_norm,
                             std::shared_ptr<ConductionNewtonControl> control,
                             Mesh *pmesh) {
  const auto &pkg = pmesh->packages.Get("ionization");
  const std::size_t ncells = pmesh->GetNumberOfMeshBlockCells() * pmesh->nbtotal;
  const Real trial_physical_rms = std::sqrt(physical_norm->val / ncells);
  const Real evaluated_step = control->step;
  control->residual_rms = trial_physical_rms;
  control->retry_line_search = false;

  const bool use_line_search = pkg->Param<bool>("conduction_line_search");
  const Real sufficient_decrease =
      pkg->Param<Real>("conduction_line_search_sufficient_decrease");
  const Real target =
      (1.0 - sufficient_decrease * evaluated_step) * control->baseline_residual_rms;
  const bool acceptable = std::isfinite(trial_physical_rms) &&
                          std::isfinite(trial_physical_rms) &&
                          (!use_line_search || trial_physical_rms <= target);
  // A rejected (non-finite) solver correction leaves the trial equal to the iterate. That
  // is fine if the iterate is already converged (e.g. an exactly zero residual, for which
  // the linear solve returns 0/0), but otherwise no progress is possible: fail now
  // rather than re-solving the same system until the iteration limit.
  const bool correction_rejected = (control->positivity_step <= 0.0);
  if (correction_rejected && !(control->baseline_residual_rms <
                               pkg->Param<Real>("conduction_nonlinear_tolerance"))) {
    control->retry_line_search = false;
    control->line_search_failed = true;
  } else if (!acceptable) {
    const int max_backtracks = pkg->Param<int>("conduction_line_search_max_backtracks");
    const Real configured_minimum_step =
        pkg->Param<Real>("conduction_line_search_min_step");
    // When positivity already limits the first trial below the configured absolute
    // minimum, retain the same relative backtracking range below that admissible step.
    const Real minimum_step = std::min(
        configured_minimum_step, control->positivity_step * configured_minimum_step);
    const Real contraction = pkg->Param<Real>("conduction_line_search_contraction");
    if (control->backtracks < max_backtracks && evaluated_step > minimum_step) {
      control->step = std::max(minimum_step, contraction * evaluated_step);
      ++control->backtracks;
      control->retry_line_search = true;
    } else if (!(std::isfinite(trial_physical_rms) &&
                 trial_physical_rms < control->baseline_residual_rms)) {
      control->line_search_failed = true;
    }
  }

  if (pkg->Param<bool>("conduction_print_nonlinear") &&
      parthenon::Globals::my_rank == 0) {
    printf("Conduction Newton line search step = %e RMS residual = %e", evaluated_step,
           trial_physical_rms);
    printf("%s\n", control->retry_line_search
                       ? " (retry)"
                       : (control->line_search_failed ? " (failed)" : ""));
  }
  return TaskStatus::complete;
}

TaskStatus
ConductionLineSearchCompletion(std::shared_ptr<ConductionNewtonControl> control) {
  return control->retry_line_search ? TaskStatus::iterate : TaskStatus::complete;
}

TaskStatus
ConductionNewtonIterationCompletion(std::shared_ptr<ConductionNewtonControl> control,
                                    Mesh *pmesh, const int partition) {
  const auto &pkg = pmesh->packages.Get("ionization");
  const Real tolerance = pkg->Param<Real>("conduction_nonlinear_tolerance");
  const bool converged =
      std::isfinite(control->residual_rms) && control->residual_rms < tolerance;
  if (partition == 0) {
    ++control->iteration;
    control->converged = converged;
  }
  return converged || control->line_search_failed ? TaskStatus::complete
                                                  : TaskStatus::iterate;
}

TaskStatus
RequireConductionNewtonConvergence(std::shared_ptr<ConductionNewtonControl> control,
                                   Mesh *pmesh) {
  control->convergence_checked = true;
  if (!control->converged) {
    std::stringstream msg;
    msg << "Conduction Newton iteration failed to converge after " << control->iteration
        << " iterations: RMS nonlinear residual = " << control->residual_rms;
    if (control->line_search_failed) {
      msg << " (no acceptable nonlinear trial was found)";
    }
    msg << ". The conduction step will be retried with substeps if configured.";
    if (parthenon::Globals::my_rank == 0) PARTHENON_WARN(msg.str());
  }
  return control->converged ? TaskStatus::complete : TaskStatus::fail;
}


} // namespace Ionization
