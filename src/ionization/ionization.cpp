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

// Temperature of the species whose conduction is being solved.
template <TransportSpecies Species, class Pack>
KOKKOS_FORCEINLINE_FUNCTION Real ConductionTemperature(const Pack &state, const int b,
                                                       const int k, const int j,
                                                       const int i) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  if constexpr (Species == TransportSpecies::Electron) {
    return state(b, ccbulk::electron_temperature(), k, j, i);
  } else {
    return state(b, ccbulk::temperature(), k, j, i);
  }
}

// Thermal energy density of the species whose conduction is being solved: the electron
// internal energy, or the ion internal energy, i.e. the total internal energy less the
// electron internal energy. The conserved total material energy must not be used for
// the ions: it also holds the kinetic (and magnetic) energy, which is not conducted and
// which the equation of state knows nothing about. Requires a refreshed
// ccbulk::internal_energy (the total internal energy, derived in FillDerived).
template <TransportSpecies Species, class Pack>
KOKKOS_FORCEINLINE_FUNCTION Real ConductionEnergy(const Pack &state, const int b,
                                                  const int k, const int j, const int i) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  if constexpr (Species == TransportSpecies::Electron) {
    return state(b, ccbulk::electron_internal_energy(), k, j, i);
  } else {
    return state(b, ccbulk::internal_energy(), k, j, i) -
           state(b, ccbulk::electron_internal_energy(), k, j, i);
  }
}

// Signed temperature increment for a one-sided finite difference at T, shared by the
// electron and ion conduction. It is directed toward where the iteration is heading, i.e.
// the sign of the displacement T - T_start accumulated since the start of the conduction
// step (forward when there is no displacement yet). The slope over that side is the one
// the next Newton step sees. T_start is defined in ghost cells too, so the choice does
// not depend on the domain decomposition.
KOKKOS_FORCEINLINE_FUNCTION Real OneSidedDifferenceStep(const Real T, const Real T_start,
                                                        const Real relative_step) {
  Real h = relative_step * std::max(std::abs(T), Real(1.0));
  const Real displacement = T - T_start;
  if (std::isfinite(displacement) && displacement < 0.0 && T - h > 0.0) h = -h;
  return h;
}

// Second evaluation point for the one-sided finite differences of quantities that depend
// on temperature through the ionization state (the conductivity and the electron heat
// capacity). The first point (T, zA) is already known to the caller.
//  * Direction: see OneSidedDifferenceStep.
//  * Size: start from 1e-3 T and shrink by 4x (at most 3 times) while the ionization
//    state changes by more than 10% across the interval, so that steep ionization fronts
//    are resolved; smooth regions never take a second evaluation.
KOKKOS_FORCEINLINE_FUNCTION void
OneSidedDifferencePoint(const Real mu, const Real znuc, const Real rho, const Real T,
                        const Real T_start, const Real zA, const bool fully_ionized,
                        Real &tB, Real &zB) {
  constexpr Real initial_relative_step = 1.e-3;
  constexpr Real max_relative_zbar_change = 0.1;
  constexpr Real zbar_scale_floor = 1.e-2;
  constexpr Real shrink = 0.25;
  constexpr int max_shrinks = 3;
  Real h = OneSidedDifferenceStep(T, T_start, initial_relative_step);
  for (int n = 0;; ++n) {
    tB = T + h;
    zB = znuc;
    ComputeIonizationState(mu, znuc, rho, tB, zB, fully_ionized);
    if (n == max_shrinks ||
        std::abs(zB - zA) <=
            max_relative_zbar_change * std::max(std::abs(zA), zbar_scale_floor))
      break;
    h *= shrink;
  }
}

using RiotLimits::MAX_MATERIALS;

namespace {

template <TransportSpecies Species>
TaskStatus SaveConductionJFNKState(MeshData<Real> *md_base) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature,
                              Ionization::conduction_energy_residual,
                              Ionization::conduction_jfnk_temperature,
                              Ionization::conduction_jfnk_residual>(md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          state(b, Ionization::conduction_jfnk_temperature(), k, j, i) =
              Species == TransportSpecies::Electron
                  ? state(b, ccbulk::electron_temperature(), k, j, i)
                  : state(b, ccbulk::temperature(), k, j, i);
          state(b, Ionization::conduction_jfnk_residual(), k, j, i) =
              state(b, Ionization::conduction_energy_residual(), k, j, i);
        });
      });
  return TaskStatus::complete;
}

template <TransportSpecies Species>
TaskStatus PerturbConductionTemperature(MeshData<Real> *md_base,
                                        MeshData<Real> *md_direction,
                                        const Real *epsilon) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature,
                              Ionization::conduction_jfnk_temperature>(md_base);
  auto direction = riot::MakePack<Ionization::delta>(md_direction);
  const Real eps = *epsilon;
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, direction.GetNBlocks(),
                                     md_direction, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          if constexpr (Species == TransportSpecies::Electron) {
            state(b, ccbulk::electron_temperature(), k, j, i) =
                state(b, Ionization::conduction_jfnk_temperature(), k, j, i) +
                eps * direction(b, Ionization::delta(), k, j, i);
          } else {
            state(b, ccbulk::temperature(), k, j, i) =
                state(b, Ionization::conduction_jfnk_temperature(), k, j, i) +
                eps * direction(b, Ionization::delta(), k, j, i);
          }
        });
      });
  return TaskStatus::complete;
}

TaskStatus FinishConductionJFNKProduct(MeshData<Real> *md_base,
                                       MeshData<Real> *md_direction,
                                       MeshData<Real> *md_out, const Real *epsilon,
                                       const parthenon::AllReduce<Real> *direction_max) {
  using TE = parthenon::TopologicalElement;
  auto residual = riot::MakePack<Ionization::conduction_energy_residual,
                                 Ionization::conduction_jfnk_residual,
                                 Ionization::pseudo_transient_diag>(md_base);
  auto direction = riot::MakePack<Ionization::delta>(md_direction);
  auto out = riot::MakePack<Ionization::delta>(md_out);
  const Real eps = *epsilon;
  const bool zero_direction = direction_max->val == 0.0;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, out.GetNBlocks(), md_out, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real trial_residual =
              residual(b, Ionization::conduction_energy_residual(), k, j, i);
          const Real base_residual =
              residual(b, Ionization::conduction_jfnk_residual(), k, j, i);
          out(b, Ionization::delta(), k, j, i) =
              zero_direction
                  ? 0.0
                  : (trial_residual - base_residual) / eps +
                        residual(b, Ionization::pseudo_transient_diag(), k, j, i) *
                            direction(b, Ionization::delta(), k, j, i);
        });
      });
  return TaskStatus::complete;
}

template <TransportSpecies Species>
TaskStatus RestoreConductionJFNKState(MeshData<Real> *md_base) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature,
                              Ionization::conduction_energy_residual,
                              Ionization::conduction_jfnk_temperature,
                              Ionization::conduction_jfnk_residual>(md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          if constexpr (Species == TransportSpecies::Electron) {
            state(b, ccbulk::electron_temperature(), k, j, i) =
                state(b, Ionization::conduction_jfnk_temperature(), k, j, i);
          } else {
            state(b, ccbulk::temperature(), k, j, i) =
                state(b, Ionization::conduction_jfnk_temperature(), k, j, i);
          }
          state(b, Ionization::conduction_energy_residual(), k, j, i) =
              state(b, Ionization::conduction_jfnk_residual(), k, j, i);
        });
      });
  return TaskStatus::complete;
}

template <TransportSpecies Species>
TaskStatus MeasureConductionJFNKScale(MeshData<Real> *md_base,
                                      MeshData<Real> *md_direction,
                                      parthenon::AllReduce<Real> *temperature_max,
                                      parthenon::AllReduce<Real> *direction_max,
                                      parthenon::AllReduce<Real> *positive_epsilon) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature>(md_base);
  auto direction = riot::MakePack<Ionization::delta>(md_direction);
  using rt = RiotUtils::ReductionType<Kokkos::Max<Real>>;
  auto idx_space = rt::GetIndexSpace(IndexDomain::interior, 0, direction.GetNBlocks(),
                                     md_direction, TE::CC);
  const Real local_temperature_max = RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &value) {
          const auto [k, j, i] = idx_range.GetKJI(idx);
          const Real temperature = Species == TransportSpecies::Electron
                                       ? state(b, ccbulk::electron_temperature(), k, j, i)
                                       : state(b, ccbulk::temperature(), k, j, i);
          value = std::max(value, std::abs(temperature));
        });
      });
  const Real local_direction_max = RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &value) {
          const auto [k, j, i] = idx_range.GetKJI(idx);
          value = std::max(value, std::abs(direction(b, Ionization::delta(), k, j, i)));
        });
      });
  using min_rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
  auto min_space = min_rt::GetIndexSpace(IndexDomain::interior, 0, direction.GetNBlocks(),
                                         md_direction, TE::CC);
  const Real local_positive_epsilon = RiotLoop::outer_reduce(
      min_space, KOKKOS_LAMBDA(const min_rt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &value) {
          const auto [k, j, i] = idx_range.GetKJI(idx);
          const Real temperature = Species == TransportSpecies::Electron
                                       ? state(b, ccbulk::electron_temperature(), k, j, i)
                                       : state(b, ccbulk::temperature(), k, j, i);
          const Real component = direction(b, Ionization::delta(), k, j, i);
          if (component < 0.0 && temperature > 0.0) {
            value = std::min(value, 0.99 * temperature / (-component));
          }
        });
      });
  temperature_max->val = std::max(temperature_max->val, local_temperature_max);
  direction_max->val = std::max(direction_max->val, local_direction_max);
  positive_epsilon->val = std::min(positive_epsilon->val, local_positive_epsilon);
  return TaskStatus::complete;
}

template <TransportSpecies Species>
class JacobianFreeConductionEquation {
 public:
  using IndependentVars = parthenon::TypeList<Ionization::delta>;

  parthenon::TaskID Ax(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                       std::shared_ptr<MeshData<Real>> &md_mat,
                       std::shared_ptr<MeshData<Real>> &md_in,
                       std::shared_ptr<MeshData<Real>> &md_out) {
    // Multigrid acts only as a preconditioner. Use the analytic approximate Jacobian on
    // its auxiliary grids and reserve the nonlinear finite difference for the leaf-grid
    // Krylov operator.
    if (md_mat->grid.IsMultigrid()) {
      return analytic_.Ax(tl, depends_on, md_mat, md_in, md_out);
    }

    namespace ccbulk = cell_variables::cell_averaged::bulk;
    using temperature =
        std::conditional_t<Species == TransportSpecies::Electron,
                           ccbulk::electron_temperature, ccbulk::temperature>;
    constexpr const char *suffix =
        Species == TransportSpecies::Electron ? "electron" : "ion";
    const std::string flux_label = std::string("conduction_jfnk_flux_") + suffix;
    const std::string temperature_label =
        std::string("conduction_jfnk_temperature_") + suffix;
    auto *pmesh = md_mat->GetMeshPointer();
    auto &flux = pmesh->mesh_data.Add(flux_label, md_mat, {Ionization::delta::name()});
    auto &trial_temperature =
        pmesh->mesh_data.AddShallow(temperature_label, md_mat, {temperature::name()});
    auto reset_scale = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, depends_on,
        [](parthenon::AllReduce<Real> *temperature_max,
           parthenon::AllReduce<Real> *direction_max,
           parthenon::AllReduce<Real> *positive_epsilon) {
          temperature_max->val = 0.0;
          direction_max->val = 0.0;
          positive_epsilon->val = std::numeric_limits<Real>::max();
          return TaskStatus::complete;
        },
        &temperature_max_, &direction_max_, &positive_epsilon_);
    auto local_scale =
        tl.AddTask(TaskQualifier::local_sync, reset_scale,
                   MeasureConductionJFNKScale<Species>, md_mat.get(), md_in.get(),
                   &temperature_max_, &direction_max_, &positive_epsilon_);
    auto start_temperature_max =
        tl.AddTask(TaskQualifier::once_per_region, local_scale,
                   &parthenon::AllReduce<Real>::StartReduce, &temperature_max_, MPI_MAX);
    auto start_direction_max =
        tl.AddTask(TaskQualifier::once_per_region, local_scale,
                   &parthenon::AllReduce<Real>::StartReduce, &direction_max_, MPI_MAX);
    auto start_positive_epsilon =
        tl.AddTask(TaskQualifier::once_per_region, local_scale,
                   &parthenon::AllReduce<Real>::StartReduce, &positive_epsilon_, MPI_MIN);
    auto finish_temperature_max = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, start_temperature_max,
        &parthenon::AllReduce<Real>::CheckReduce, &temperature_max_);
    auto finish_direction_max = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, start_direction_max,
        &parthenon::AllReduce<Real>::CheckReduce, &direction_max_);
    auto finish_positive_epsilon =
        tl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync,
                   start_positive_epsilon, &parthenon::AllReduce<Real>::CheckReduce,
                   &positive_epsilon_);
    auto set_epsilon = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync,
        finish_temperature_max | finish_direction_max | finish_positive_epsilon,
        [](Mesh *pmesh, parthenon::AllReduce<Real> *temperature_max,
           parthenon::AllReduce<Real> *direction_max,
           parthenon::AllReduce<Real> *positive_epsilon, Real *epsilon) {
          const Real relative_epsilon =
              pmesh->packages.Get("ionization")->Param<Real>("conduction_jfnk_epsilon");
          const Real temperature_scale = std::max(Real(1.0), temperature_max->val);
          // Scale by the direction norm even when it is less than unity.  In
          // particular, a preconditioned Krylov vector can be very small, and
          // clamping its norm to one makes epsilon*v disappear into roundoff.
          *epsilon = direction_max->val > 0.0
                         ? relative_epsilon * temperature_scale / direction_max->val
                         : relative_epsilon * temperature_scale;
          *epsilon = std::min(*epsilon, positive_epsilon->val);
          return TaskStatus::complete;
        },
        pmesh, &temperature_max_, &direction_max_, &positive_epsilon_, &epsilon_);

    auto save = tl.AddTask(depends_on, SaveConductionJFNKState<Species>, md_mat.get());
    auto perturb = tl.AddTask(save | set_epsilon, PerturbConductionTemperature<Species>,
                              md_mat.get(), md_in.get(), &epsilon_);
    auto exchange = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
        perturb, tl, trial_temperature, pmesh->multilevel);
    const Real dt = pmesh->packages.Get("ionization")->Param<Real>("dt");
    parthenon::TaskID conductivity;
    if constexpr (Species == TransportSpecies::Electron) {
      conductivity = tl.AddTask(exchange, CalculateElectronThermalDiffusionCoefficient,
                                md_mat.get(), md_mat.get(), dt);
    } else {
      conductivity = tl.AddTask(exchange, CalculateIonThermalDiffusionCoefficient,
                                md_mat.get(), md_mat.get(), dt);
    }
    auto calculate_flux =
        tl.AddTask(conductivity, CalculateRHSFluxes<temperature, D, delta>, md_mat, flux);
    auto correct_flux =
        tl.AddTask(calculate_flux, CorrectRefinementBoundaryFluxes<delta>, flux);
    auto zero_divergence = tl.AddTask(
        correct_flux, parthenon::solvers::utils::SetToZero<parthenon::TypeList<delta>>,
        flux);
    auto divergence = AddFluxContribution<delta>(tl, zero_divergence, flux, flux);
    auto residual = tl.AddTask(divergence, AddConductionEnergyResidual<Species>,
                               md_mat.get(), md_mat.get(), flux.get());
    auto product = tl.AddTask(residual, FinishConductionJFNKProduct, md_mat.get(),
                              md_in.get(), md_out.get(), &epsilon_, &direction_max_);
    auto restore = tl.AddTask(product, RestoreConductionJFNKState<Species>, md_mat.get());
    auto restore_exchange =
        parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
            restore, tl, trial_temperature, pmesh->multilevel);
    parthenon::TaskID restore_conductivity;
    if constexpr (Species == TransportSpecies::Electron) {
      restore_conductivity =
          tl.AddTask(restore_exchange, CalculateElectronThermalDiffusionCoefficient,
                     md_mat.get(), md_mat.get(), dt);
    } else {
      restore_conductivity =
          tl.AddTask(restore_exchange, CalculateIonThermalDiffusionCoefficient,
                     md_mat.get(), md_mat.get(), dt);
    }
    // Ax temporarily perturbs fields in the live thermodynamic state.  Ensure the
    // restoration is globally visible before BiCGSTAB launches another matrix-vector
    // product; otherwise optional diagnostic reductions can inadvertently determine
    // whether successive products overlap.
    return tl.AddTask(TaskQualifier::local_sync, restore_conductivity,
                      []() { return TaskStatus::complete; });
  }

  TaskStatus SetDiagonal(std::shared_ptr<MeshData<Real>> &md_mat,
                         std::shared_ptr<MeshData<Real>> &md_diag) {
    return analytic_.SetDiagonal(md_mat, md_diag);
  }

 private:
  LinearizedDiffusionEquation<Ionization::delta> analytic_;
  parthenon::AllReduce<Real> temperature_max_;
  parthenon::AllReduce<Real> direction_max_;
  parthenon::AllReduce<Real> positive_epsilon_;
  Real epsilon_ = 1.e-7;
};

// The matrix-free operator needs the complete thermodynamic state on the leaf grid,
// while the analytic multigrid preconditioner should use the compact matrix container
// (including its established coarse-grid restriction setup).  Adapt the constructor
// expected by BiCGSTAB without making the two operators share a base container.
template <class matrix_free_equation_t>
class AnalyticConductionPreconditioner
    : public parthenon::solvers::MGSolver<LinearizedDiffusionEquation<delta>> {
 public:
  using base_t = parthenon::solvers::MGSolver<LinearizedDiffusionEquation<delta>>;

  AnalyticConductionPreconditioner(const std::string &, const std::string &container_u,
                                   const std::string &container_rhs, ParameterInput *pin,
                                   const std::string &input_block,
                                   matrix_free_equation_t = {})
      : base_t("conduction_base", container_u, container_rhs, pin, input_block) {}
};

} // namespace

//----------------------------------------------------------------------------------------
//! \fn  std::shared_ptr<StateDescriptor> Ionization::Initialize
//! \brief
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace cm = cell_variables::material_averaged;
  auto physics = std::make_shared<StateDescriptor>("ionization");
  Params &params = physics->AllParams();

  // Root find parameters
  const Real Te_root_tol =
      pin->GetOrAddReal("ionization", "root_tol", 1e-8,
                        "Root finding tolerance for electron temperature equilibrium");
  physics->AddParam("Te_root_tol", Te_root_tol);

  // switch for full ionization
  const bool fully_ionized = pin->GetOrAddBoolean("ionization", "fully_ionized", false);
  physics->AddParam("fully_ionized", fully_ionized);

  // switch for using electron entropy advection (assumes ideal electron gas)
  const bool advect_electron_entropy =
      pin->GetOrAddBoolean("ionization", "advect_electron_entropy", false,
                           "Solve a conservation law for the electron entropy density\n"
                           "instead of using the electron internal energy equation\n"
                           "with PedV source term");
  physics->AddParam("advect_electron_entropy", advect_electron_entropy);

  // ei-coupling
  const bool electron_ion_coupling =
      pin->GetOrAddBoolean("ionization", "electron_ion_coupling", false,
                           "Solve temperature relaxation between electrons and ions");
  physics->AddParam("electron_ion_coupling", electron_ion_coupling);
  const std::string electron_ion_coupling_model =
      pin->GetOrAddString("ionization", "electron_ion_coupling_model", "landau_spitzer",
                          std::vector<std::string>{"constant", "landau_spitzer"},
                          "Model for electron-ion coupling coefficient");
  physics->AddParam("electron_ion_coupling_model", electron_ion_coupling_model);

  // ei-coupling parameter
  const Real tau_ei = pin->GetOrAddReal("ionization", "tau_ei", 0e0);
  physics->AddParam("tau_ei", tau_ei);

  // electron thermal conduction
  const bool electron_thermal_conduction =
      pin->GetOrAddBoolean("ionization", "electron_thermal_conduction", false,
                           "Solve electron thermal diffusion eqution");
  physics->AddParam("electron_thermal_conduction", electron_thermal_conduction);
  const std::string electron_conductivity_model = pin->GetOrAddString(
      "ionization", "electron_conductivity_model", "spitzer_volume_average_arithmetic",
      std::vector<std::string>{"constant", "spitzer_volume_average_arithmetic",
                               "spitzer_volume_average_harmonic",
                               "spitzer_electron_number_density_average"},
      "Model to use for electron thermal conductivity");
  physics->AddParam("electron_conductivity_model", electron_conductivity_model);
  const std::string coulomb_logarithm =
      pin->GetOrAddString("ionization", "coulomb_logarithm", "brysk",
                          std::vector<std::string>{"basic", "brysk", "lee_moore", "bps"},
                          "Model to use for Coulomb logarithm");
  physics->AddParam("coulomb_logarithm", coulomb_logarithm);
  const Real electron_conductivity =
      pin->GetOrAddReal("ionization", "electron_conductivity", 0e0,
                        "Electron thermal conductivity if constant model is selected");
  physics->AddParam("electron_conductivity", electron_conductivity);

  // timestep control. options:
  // explicit: explicit diffusion timescale dt ~ (dx)^2 / D
  // relative: limit relative change in electron temperature
  std::string timestep_control =
      pin->GetOrAddString("ionization", "timestep_control", "relative",
                          "Conduction timestep control: 'explicit' or 'relative'.");
  physics->AddParam<>("timestep_control", timestep_control);

  Real T_scale_floor =
      pin->GetOrAddReal("ionization", "T_scale_floor", 1.0,
                        "Limit for temperature scale in 'relative' timestep control/");
  Real fractional_change_scale = pin->GetOrAddReal(
      "ionization", "fractional_change_scale", 0.1,
      "Allowable fractional change in electron temperature for conduction timestep.");
  physics->AddParam<>("fractional_change_scale", fractional_change_scale);
  physics->AddParam<>("T_scale_floor", T_scale_floor);

  // ion thermal conduction
  const bool ion_thermal_conduction =
      pin->GetOrAddBoolean("ionization", "ion_thermal_conduction", false,
                           "Solve ion thermal diffusion eqution");
  physics->AddParam("ion_thermal_conduction", ion_thermal_conduction);

  const std::string ion_conductivity_model =
      pin->GetOrAddString("ionization", "ion_conductivity_model", "braginskii",
                          std::vector<std::string>{"constant", "braginskii"},
                          "Model to use for ion thermal conductivity");
  physics->AddParam("ion_conductivity_model", ion_conductivity_model);

  const Real ion_conductivity =
      pin->GetOrAddReal("ionization", "ion_conductivity", 0e0,
                        "Ion thermal conductivity if constant model is selected");
  physics->AddParam("ion_conductivity", ion_conductivity);

  const Real zbar_floor =
      pin->GetOrAddReal("ionization", "zbar_floor", 1e-6,
                        "Minimum value for zbar to be used in microphysics "
                        "calculations including Spitzer-Harm conductivities.");
  physics->AddParam("zbar_floor", zbar_floor);

  const Real ion_number_density_floor =
      pin->GetOrAddReal("ionization", "ion_number_density_floor", 1e11,
                        "Minimum value for ion number density to be used in microphysics "
                        "calculations including Spitzer-Harm conductivities.");
  physics->AddParam("ion_number_density_floor", ion_number_density_floor);

  const int conduction_nonlinear_max_iterations = pin->GetOrAddInteger(
      "ionization", "conduction_nonlinear_max_iterations", 50,
      "Maximum number of Picard iterations for nonlinear conduction");
  const Real conduction_nonlinear_tolerance =
      pin->GetOrAddReal("ionization", "conduction_nonlinear_tolerance", 1.e-6,
                        "RMS relative residual tolerance for nonlinear conduction");
  const bool conduction_linear_forcing = pin->GetOrAddBoolean(
      "ionization", "conduction_linear_forcing", false,
      "Choose the linear-solve tolerance of each Newton step adaptively (inexact Newton, "
      "Eisenstat-Walker choice 2) instead of using linear_solver_params tolerances");
  const Real conduction_linear_forcing_min = pin->GetOrAddReal(
      "ionization", "conduction_linear_forcing_min", 1.e-4,
      "Smallest relative linear-solve tolerance chosen by the inexact-Newton forcing");
  const Real conduction_linear_forcing_max = pin->GetOrAddReal(
      "ionization", "conduction_linear_forcing_max", 1.e-2,
      "Largest relative linear-solve tolerance chosen by the inexact-Newton forcing "
      "(also used for the first Newton step)");
  const Real conduction_linear_forcing_gamma =
      pin->GetOrAddReal("ionization", "conduction_linear_forcing_gamma", 0.9,
                        "Eisenstat-Walker gamma: eta_k = gamma (|F_k|/|F_{k-1}|)^alpha");
  const Real conduction_linear_forcing_exponent =
      pin->GetOrAddReal("ionization", "conduction_linear_forcing_exponent", 2.0,
                        "Eisenstat-Walker alpha: eta_k = gamma (|F_k|/|F_{k-1}|)^alpha");
  PARTHENON_REQUIRE(conduction_linear_forcing_min > 0.0 &&
                        conduction_linear_forcing_min <= conduction_linear_forcing_max &&
                        conduction_linear_forcing_max < 1.0,
                    "Require 0 < conduction_linear_forcing_min <= "
                    "conduction_linear_forcing_max < 1");
  PARTHENON_REQUIRE(conduction_linear_forcing_gamma > 0.0 &&
                        conduction_linear_forcing_exponent > 0.0,
                    "conduction_linear_forcing_gamma and _exponent must be positive");
  const bool conduction_print_nonlinear =
      pin->GetOrAddBoolean("ionization", "conduction_print_nonlinear", false,
                           "Print nonlinear conduction convergence information");
  const bool conduction_line_search =
      pin->GetOrAddBoolean("ionization", "conduction_line_search", true,
                           "Apply conservative backtracking to Picard updates");
  const int conduction_line_search_max_backtracks =
      pin->GetOrAddInteger("ionization", "conduction_line_search_max_backtracks", 30,
                           "Maximum number of Picard backtracking reductions");
  const Real conduction_line_search_contraction =
      pin->GetOrAddReal("ionization", "conduction_line_search_contraction", 0.5,
                        "Picard backtracking step contraction factor");
  const Real conduction_line_search_sufficient_decrease =
      pin->GetOrAddReal("ionization", "conduction_line_search_sufficient_decrease", 1.e-4,
                        "Required fractional decrease in the nonlinear residual");
  const Real conduction_line_search_min_step =
      pin->GetOrAddReal("ionization", "conduction_line_search_min_step", 1.0 / 64.0,
                        "Minimum conservative Picard damping step");
  const Real conduction_positivity_safety =
      pin->GetOrAddReal("ionization", "conduction_positivity_safety", 0.99,
                        "Fraction of the temperature-positive Newton step to allow");
  const std::string conduction_linearization =
      pin->GetOrAddString("ionization", "conduction_linearization", "analytic",
                          std::vector<std::string>{"analytic", "jacobian_free"},
                          "Linearization used by the nonlinear conduction solver");
  const Real conduction_jfnk_epsilon =
      pin->GetOrAddReal("ionization", "conduction_jfnk_epsilon", 1.e-7,
                        "Relative directional perturbation used by Jacobian-free Jv");
  const bool conduction_pseudo_transient = pin->GetOrAddBoolean(
      "ionization", "conduction_pseudo_transient", false,
      "Regularize nonlinear conduction solves with pseudo-transient continuation");
  const Real conduction_pseudo_timestep_initial =
      pin->GetOrAddReal("ionization", "conduction_pseudo_timestep_initial", 0.1,
                        "Initial dimensionless pseudo-time for conduction continuation");
  const Real conduction_pseudo_timestep_max =
      pin->GetOrAddReal("ionization", "conduction_pseudo_timestep_max", 1.e6,
                        "Maximum dimensionless pseudo-time for conduction continuation");
  const Real conduction_pseudo_timestep_growth =
      pin->GetOrAddReal("ionization", "conduction_pseudo_timestep_growth", 2.0,
                        "Pseudo-time growth factor per accepted nonlinear iteration");
  const int conduction_retry_substep_divisor = pin->GetOrAddInteger(
      "ionization", "conduction_retry_substep_divisor", 2,
      "Number of equal conduction substeps used after a failed nonlinear solve");
  const int conduction_retry_max_depth = pin->GetOrAddInteger(
      "ionization", "conduction_retry_max_depth", 4,
      "Maximum recursive depth for retrying failed conduction solves");
  PARTHENON_REQUIRE(conduction_nonlinear_max_iterations > 0,
                    "Conduction Picard maximum iterations must be positive");
  PARTHENON_REQUIRE(conduction_nonlinear_tolerance > 0.0,
                    "Conduction Picard tolerance must be positive");
  PARTHENON_REQUIRE(conduction_line_search_max_backtracks >= 0,
                    "Conduction line-search maximum backtracks must be nonnegative");
  PARTHENON_REQUIRE(conduction_line_search_contraction > 0.0 &&
                        conduction_line_search_contraction < 1.0,
                    "Conduction line-search contraction must be in (0, 1)");
  PARTHENON_REQUIRE(conduction_line_search_sufficient_decrease >= 0.0 &&
                        conduction_line_search_sufficient_decrease < 1.0,
                    "Conduction line-search sufficient decrease must be in [0, 1)");
  PARTHENON_REQUIRE(conduction_line_search_min_step > 0.0 &&
                        conduction_line_search_min_step <= 1.0,
                    "Conduction line-search minimum step must be in (0, 1]");
  PARTHENON_REQUIRE(conduction_positivity_safety > 0.0 &&
                        conduction_positivity_safety < 1.0,
                    "Conduction positivity safety factor must be in (0, 1)");
  PARTHENON_REQUIRE(conduction_jfnk_epsilon > 0.0,
                    "Conduction JFNK perturbation must be positive");
  PARTHENON_REQUIRE(conduction_pseudo_timestep_initial > 0.0,
                    "Initial conduction pseudo-time must be positive");
  PARTHENON_REQUIRE(conduction_pseudo_timestep_max >= conduction_pseudo_timestep_initial,
                    "Maximum conduction pseudo-time must not be below its initial value");
  PARTHENON_REQUIRE(conduction_pseudo_timestep_growth >= 1.0,
                    "Conduction pseudo-time growth factor must be at least one");
  PARTHENON_REQUIRE(conduction_retry_substep_divisor >= 2,
                    "Conduction retry substep divisor must be at least two");
  PARTHENON_REQUIRE(conduction_retry_max_depth >= 0,
                    "Conduction retry maximum depth must be nonnegative");
  physics->AddParam("conduction_nonlinear_max_iterations",
                    conduction_nonlinear_max_iterations);
  physics->AddParam("conduction_nonlinear_tolerance", conduction_nonlinear_tolerance);
  physics->AddParam("conduction_print_nonlinear", conduction_print_nonlinear);
  physics->AddParam("conduction_linear_forcing", conduction_linear_forcing);
  physics->AddParam("conduction_linear_forcing_min", conduction_linear_forcing_min);
  physics->AddParam("conduction_linear_forcing_max", conduction_linear_forcing_max);
  physics->AddParam("conduction_linear_forcing_gamma", conduction_linear_forcing_gamma);
  physics->AddParam("conduction_linear_forcing_exponent",
                    conduction_linear_forcing_exponent);
  physics->AddParam("conduction_line_search", conduction_line_search);
  physics->AddParam("conduction_line_search_max_backtracks",
                    conduction_line_search_max_backtracks);
  physics->AddParam("conduction_line_search_contraction",
                    conduction_line_search_contraction);
  physics->AddParam("conduction_line_search_sufficient_decrease",
                    conduction_line_search_sufficient_decrease);
  physics->AddParam("conduction_line_search_min_step", conduction_line_search_min_step);
  physics->AddParam("conduction_positivity_safety", conduction_positivity_safety);
  physics->AddParam("conduction_linearization", conduction_linearization);
  physics->AddParam("conduction_jfnk_epsilon", conduction_jfnk_epsilon);
  physics->AddParam("conduction_pseudo_transient", conduction_pseudo_transient);
  physics->AddParam("conduction_pseudo_timestep_initial",
                    conduction_pseudo_timestep_initial);
  physics->AddParam("conduction_pseudo_timestep_max", conduction_pseudo_timestep_max);
  physics->AddParam("conduction_pseudo_timestep_growth",
                    conduction_pseudo_timestep_growth);
  physics->AddParam("conduction_retry_substep_divisor", conduction_retry_substep_divisor);
  physics->AddParam("conduction_retry_max_depth", conduction_retry_max_depth);

  // plasma viscosity
  const bool plasma_viscosity =
      pin->GetOrAddBoolean("ionization", "plasma_viscosity", false,
                           "Add plasma viscous fluxes to momentum and energy equations");
  physics->AddParam("plasma_viscosity", plasma_viscosity);
  const std::string ion_viscosity_model =
      pin->GetOrAddString("ionization", "ion_viscosity_model", "fokker_planck_landau",
                          std::vector<std::string>{"constant", "fokker_planck_landau"},
                          "Model to use for ion viscosity");
  physics->AddParam("ion_viscosity_model", ion_viscosity_model);
  const Real ion_shear_viscosity =
      pin->GetOrAddReal("ionization", "ion_shear_viscosity", 1e0,
                        "Ion shear viscosity if constant model is selected");
  physics->AddParam("ion_shear_viscosity", ion_shear_viscosity);
  const Real ion_bulk_viscosity =
      pin->GetOrAddReal("ionization", "ion_bulk_viscosity", 0e0,
                        "Ion bulk viscosity if constant model is selected");
  physics->AddParam("ion_bulk_viscosity", ion_bulk_viscosity);

  using namespace parthenon::refinement_ops;
  using solver_t = parthenon::solvers::BiCGSTABSolver<LinearizedDiffusionEquation<delta>>;
  using electron_jfnk_solver_t = parthenon::solvers::BiCGSTABSolver<
      JacobianFreeConductionEquation<TransportSpecies::Electron>,
      AnalyticConductionPreconditioner<
          JacobianFreeConductionEquation<TransportSpecies::Electron>>>;
  using ion_jfnk_solver_t = parthenon::solvers::BiCGSTABSolver<
      JacobianFreeConductionEquation<TransportSpecies::Ion>,
      AnalyticConductionPreconditioner<
          JacobianFreeConductionEquation<TransportSpecies::Ion>>>;
  const std::string conduction_base_container = "conduction_base";
  const std::string conduction_jfnk_base_container = "conduction_jfnk_base";
  const std::string conduction_u_container = "conduction_u";
  const std::string conduction_rhs_container = "conduction_rhs";
  const std::string conduction_jfnk_u_container = "conduction_jfnk_u";
  const std::string conduction_jfnk_rhs_container = "conduction_jfnk_rhs";

  auto bicg_solver = std::make_shared<solver_t>(
      conduction_base_container, conduction_u_container, conduction_rhs_container, pin,
      "ionization/linear_solver_params");
  physics->AddParam<>("MGBiCGSTABsolver", bicg_solver);
  auto electron_jfnk_solver = std::make_shared<electron_jfnk_solver_t>(
      conduction_jfnk_base_container, conduction_jfnk_u_container,
      conduction_jfnk_rhs_container, pin, "ionization/linear_solver_params");
  auto ion_jfnk_solver = std::make_shared<ion_jfnk_solver_t>(
      conduction_jfnk_base_container, conduction_jfnk_u_container,
      conduction_jfnk_rhs_container, pin, "ionization/linear_solver_params");
  physics->AddParam<>("JFNKsolver_electron", electron_jfnk_solver);
  physics->AddParam<>("JFNKsolver_ion", ion_jfnk_solver);

  // Store the previous timestep, since for 'relative' timestep control,
  // the updated timestep change is based on the size of the previous timestep.
  Real dt = -1.0;
  physics->AddParam<>("dt", dt, parthenon::Params::Mutability::Mutable);

  static const parthenon::MetadataFlag OperatorSplit =
      Metadata::GetOrAddFlag(riot::metadata::OperatorSplit);

  auto m_delta = Metadata({Metadata::Cell, Metadata::Derived, Metadata::FillGhost,
                           Metadata::WithFluxes, Metadata::GMGRestrict,
                           Metadata::GMGProlongate, OperatorSplit});
  m_delta.RegisterRefinementOps<ProlongatePiecewiseConstant, RestrictAverage>();
  physics->AddField<delta>(m_delta);

  auto m_Dcell =
      Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Cell, OperatorSplit});
  physics->AddField<Dcell>(m_Dcell);
  physics->AddField<Dcell_dT>(m_Dcell);

  auto m_D = Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Face,
                       Metadata::GMGRestrict, Metadata::CellMemAligned, OperatorSplit});
  m_D.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
  physics->AddField<D>(m_D);
  physics->AddField<Dresponse_low>(m_D);
  physics->AddField<Dresponse_high>(m_D);

  auto m_c = Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Cell,
                       Metadata::GMGRestrict, OperatorSplit});
  m_c.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
  physics->AddField<diag_loc>(m_c);
  physics->AddField<pseudo_transient_diag>(m_c);

  // JMM: electron internal energy by volume u_e is advected with the bulk
  // note that electron specific internal energy is
  // ue / rho_bulk,
  // implying the specific energy is specific to ION density!
  // Its hydro flux is the vfrac-weighted sum of per-material face states (see
  // Hydro::CalculateFluxes), so it is not flagged Metadata::Advected.
  Metadata m = Metadata({Metadata::Cell, Metadata::Independent, Metadata::Intensive,
                         Metadata::FillGhost, Metadata::WithFluxes});
  physics->AddField<ccbulk::electron_internal_energy>(m);

  // electron entropy density s_e is advected with the bulk
  m = Metadata({Metadata::Cell, Metadata::Independent, Metadata::Intensive,
                Metadata::FillGhost, Metadata::Advected, Metadata::WithFluxes,
                Metadata::Conserved});
  physics->AddField<ccbulk::electron_entropy>(m);

  // JMM: electron temperature is computed in post-comms fill derived
  m = Metadata({Metadata::Cell, Metadata::Intensive, Metadata::Derived, Metadata::OneCopy,
                Metadata::FillGhost});
  physics->AddField<ccbulk::electron_temperature>(m);

  // JMM: electron bulk number density. materials.cpp will also
  // provide per-material. Bulk is needed for things like the laser
  // package. Per-material is needed for the temperature coupling
  // timescale Cv/tau and for manual Spitzer opacity. It is CURRNETLY
  // not needed for the EOS, which incorporates ionization implicitly.
  // We may wish to change this in the future and pass in ionization
  // as a lambda.
  m = Metadata(
      {Metadata::Cell, Metadata::Intensive, Metadata::Derived, Metadata::OneCopy});
  physics->AddField<ccbulk::electron_number_density>(m);
  physics->AddField<ccbulk::electron_pressure>(m);
  physics->AddField<ccbulk::electron_bulk_modulus>(m);
  physics->AddField<ccbulk::electron_gruneisen_parameter>(m);

  // ion shear viscosity... is this needed in ghosts? Yes but it is derived so
  // it should be calculated in ghosts not communicated. What it is calculated
  // _from_ must be available in ghosts however
  m = Metadata(
      {Metadata::Cell, Metadata::Intensive, Metadata::Derived, Metadata::OneCopy});
  physics->AddField<ccbulk::ion_shear_viscosity>(m);

  // timestep controls
  auto m_no_ghost =
      Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy, OperatorSplit});
  physics->AddField<temperature_old>(m);
  physics->AddField<temp_tstep_criterion>(m);
  physics->AddField<conduction_energy_star>(m_no_ghost);
  physics->AddField<conduction_complementary_energy_star>(m_no_ghost);
  physics->AddField<conduction_energy_iterate>(m_no_ghost);
  physics->AddField<conduction_temperature_star>(m_no_ghost);
  physics->AddField<conduction_temperature_iterate>(m_no_ghost);
  physics->AddField<conduction_nonlinear_residual>(m_no_ghost);
  physics->AddField<conduction_pseudo_residual>(m_no_ghost);
  physics->AddField<conduction_residual_scale>(m_no_ghost);
  physics->AddField<conduction_energy_residual>(m_no_ghost);
  physics->AddField<conduction_eos_residual>(m_no_ghost);
  physics->AddField<conduction_flux_residual>(m_no_ghost);
  auto m_jfnk_scratch = Metadata({Metadata::Cell, Metadata::Derived, OperatorSplit});
  physics->AddField<conduction_jfnk_temperature>(m_jfnk_scratch);
  physics->AddField<conduction_jfnk_residual>(m_jfnk_scratch);

  // JMM: Ionization state can be computed after comms
  physics->FillDerivedMesh = FillDerivedIonization;

  physics->UserWorkBeforeLoopMesh = ConvertElectronEnergyToEntropyMesh;

  physics->EstimateTimestepMesh = EstimateTimestepMesh;

  // Source term dU/dt variables
  physics->RegisterMeshDataSubset(
      "dudt",
      RiotUtils::MakePackageDudtRequirements({ccbulk::electron_internal_energy::name()}));

  return physics;
}

//----------------------------------------------------------------------------------------
//! \fn  parthenon::TaskCollection Ionization::ElectronIonCouplingStep
//! \brief local electron-ion coupling/relaxation.
parthenon::TaskCollection ElectronIonCouplingStep(Mesh *pm, parthenon::SimTime &tm,
                                                  const Real dt) {

  parthenon::TaskCollection tc;
  parthenon::TaskID none(0);

  auto &options = pm->packages.Get("ionization");
  const bool do_electron_ion_coupling = options->Param<bool>("electron_ion_coupling");

  auto *dt_conduction = options->MutableParam<Real>("dt");
  *dt_conduction = dt;

  if (!do_electron_ion_coupling) return tc;

  const int num_partitions = pm->DefaultNumPartitions();
  parthenon::TaskRegion &tr = tc.AddRegion(num_partitions);

  for (int i = 0; i < num_partitions; i++) {
    auto &tl = tr[i];
    auto &mdpart = pm->mesh_data.GetOrAdd("base", i);
    auto couple = tl.AddTask(none, ElectronIonEquilibration, mdpart.get(), dt);
    auto int_derived = tl.AddTask(
        couple, parthenon::Update::PreCommFillDerived<MeshData<Real>>, mdpart.get());

    namespace mdname = riot::container_names;
    auto &mu0 = pm->mesh_data.AddShallow(mdname::u0, mdpart,
                                         pm->mesh_data.GetCreationFields(mdname::u0));
    bool multilevel = pm->multilevel;
    auto set_bc = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
        int_derived, tl, mu0, multilevel);
    auto derive =
        tl.AddTask(set_bc, parthenon::Update::FillDerived<MeshData<Real>>, mdpart.get());
  }

  return tc;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::ElectronIonEquilibration
//! \brief
TaskStatus ElectronIonEquilibration(MeshData<Real> *md, Real dt) {
  using unit_system = parthenon::constants::PhysicalConstants<parthenon::constants::CGS>;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const bool do_electron_ion_coupling = options->Param<bool>("electron_ion_coupling");
  const std::string electron_ion_coupling_model =
      options->Param<std::string>("electron_ion_coupling_model");
  const Real tau_ei_const = options->Param<Real>("tau_ei");
  const std::string coulomb_logarithm = options->Param<std::string>("coulomb_logarithm");

  // pull out material eos
  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  // pack up vars we need
  auto v = riot::MakePack<cm::rho, cm::lr_cache, cm::lT_cache, ccmat::rho, ccbulk::rho,
                          ccbulk::electron_temperature, ccbulk::temperature,
                          ccbulk::electron_number_density, cm::ionization_zbar,
                          ccbulk::electron_internal_energy, ccmat::internal_energy,
                          ccbulk::internal_energy, ccmat::volume_fraction>(md);

  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  CoulombLogarithmKind logKind = ParseCoulombLogarithmKind(coulomb_logarithm);
  bool is_constant = (electron_ion_coupling_model == "constant");

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
          ElectronIonEquilibrationOne(ion_eos, electron_eos, eos_map, lambda, dt,
                                      is_constant, tau_ei_const, logKind, v, b, k, j, i);
        });
      });

  return TaskStatus::complete;

} // ElectronIonCouplingStep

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
    auto int_derived = tl.AddTask(
        none, parthenon::Update::PreCommFillDerived<MeshData<Real>>, mdpart.get());

    namespace mdname = riot::container_names;
    auto &mu0 = pm->mesh_data.AddShallow(mdname::u0, mdpart,
                                         pm->mesh_data.GetCreationFields(mdname::u0));
    auto set_bc = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
        int_derived, tl, mu0, pm->multilevel);
    tl.AddTask(set_bc, parthenon::Update::FillDerived<MeshData<Real>>, mdpart.get());
  }

  return tc;
}

template parthenon::TaskCollection
RefreshDerivedStep<TransportSpecies::Electron>(Mesh *pm, parthenon::SimTime &tm,
                                               const Real dt);
template parthenon::TaskCollection
RefreshDerivedStep<TransportSpecies::Ion>(Mesh *pm, parthenon::SimTime &tm,
                                          const Real dt);

void FillDerivedIonization(MeshData<Real> *md) {
  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const bool do_plasma_viscosity = options->Param<bool>("plasma_viscosity");

  ComputeFreeElectronNumberDensity(md);
  if (do_plasma_viscosity) CalculatePlasmaViscosity(md);
}

//----------------------------------------------------------------------------------------
//! \fn  void Ionization::ComputeFreeElectronNumberDensity
//! \brief
void ComputeFreeElectronNumberDensity(MeshData<Real> *md) {
  using PortsOfCall::Robust::ratio;
  using unit_system = parthenon::constants::PhysicalConstants<parthenon::constants::CGS>;

  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const bool fully_ionized = options->Param<bool>("fully_ionized");

  // pull out material eos
  auto &materials = pm->packages.Get("materials");
  const auto &eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  // pack up vars we need
  auto v =
      riot::MakePack<cm::rho, ccmat::rho, ccbulk::electron_temperature,
                     ccbulk::electron_number_density, ccbulk::ionization_zbar,
                     ccmat::ionization_zbar, cm::ionization_zbar, ccmat::volume_fraction>(
          md);

  const int nblocks = v.GetNBlocks();
  if (nblocks < 1) return;

  // SWJ: this needs to be computed over entire mesh because thermal diffusion
  // coefficient is calculated in the ghost zones
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        // compute ionization state for each material
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto ne =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_number_density());
        for (int m = 0; m < nmat; m++) {
          auto cm_rho = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          auto ccmat_rho = RiotLoop::make_var_view(idx_range, v, ccmat::rho(m));
          auto cm_zbar = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          auto ccmat_zbar =
              RiotLoop::make_var_view(idx_range, v, ccmat::ionization_zbar(m));
          auto &eosm = eos(eos_map[m]);
          const Real anuc = eosm.MeanAtomicMass();
          const Real one_over_mnuc = 1.0 / (anuc * unit_system::amu);
          const Real znuc = eosm.MeanAtomicNumber();
          RiotLoop::inner(idx_range, [&](const auto kji) {
            Real zbar = cm_zbar(kji);
            ComputeIonizationState(anuc, znuc, cm_rho(kji),
                                   pv(ccbulk::electron_temperature(), kji), zbar,
                                   fully_ionized);
            cm_zbar(kji) = zbar;
            ccmat_zbar(kji) = ccmat_rho(kji) * zbar;
            ne(kji) = (m == 0) ? (ccmat_zbar(kji) * one_over_mnuc)
                               : (ne(kji) + ccmat_zbar(kji) * one_over_mnuc);
          });
          if (v.Contains(b, ccbulk::ionization_zbar())) {
            idx_range.TeamBarrier();
            RiotLoop::inner(idx_range, [&](const auto kji) {
              pv(ccbulk::ionization_zbar(), kji) =
                  (m == 0) ? (ccmat_zbar(kji) * cm_zbar(kji) * one_over_mnuc)
                           : (pv(ccbulk::ionization_zbar(), kji) +
                              ccmat_zbar(kji) * cm_zbar(kji) * one_over_mnuc);
            });
          }
          idx_range.TeamBarrier();
        } // mats

        if (v.Contains(b, ccbulk::ionization_zbar())) {
          RiotLoop::inner(idx_range, [&](const auto kji) {
            pv(ccbulk::ionization_zbar(), kji) =
                ratio(pv(ccbulk::ionization_zbar(), kji), ne(kji));
          });
        }
      });

} // ComputeFreeElectronNumberDensity

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateElectronPDVWork
//! \brief
TaskStatus CalculateElectronPDVWork(MeshData<Real> *u0, MeshData<Real> *dudt) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = u0->GetParentPointer();
  const int ndim = pm->ndim;

  auto v = riot::MakePack<ccbulk::electron_pressure, ccbulk::face_velocity>(u0);
  auto dv = riot::MakePack<ccbulk::electron_internal_energy>(dudt);
  const int nblocks = v.GetNBlocks();

  auto &options = pm->packages.Get("ionization");
  const bool advect_electron_entropy = options->Param<bool>("advect_electron_entropy");
  if (advect_electron_entropy) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, u0,
                                     parthenon::TopologicalElement::CC);
  // Memory offsets to the "plus" face neighbor in each direction (zero for collapsed
  // dimensions), used to reach the i+1/j+1/k+1 face velocity via flat pack-view indexing.
  auto di = idx_space.GetDelta(X1DIR);
  auto dj = idx_space.GetDelta(X2DIR);
  auto dk = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto &coords = v.GetCoordinates(b);
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto pdv = RiotLoop::make_pack_view(idx_range, dv);

        // Compute velocity divergence via divergence theorem. Face velocities are read
        // through flat pack views (neighbor via MemoryOffset); face areas and cell
        // volume need (k, j, i), read once per cell from the cached coords.
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          const Real area1_lo = coords.template FaceArea<X1DIR>(k, j, i);
          const Real area1_hi = coords.template FaceArea<X1DIR>(k, j, i + 1);
          Real div = area1_lo * pv(ccbulk::face_velocity(0), kji) -
                     area1_hi * pv(ccbulk::face_velocity(0), kji + di); // -PdV: -1 moved

          if (ndim > 1) {
            const Real area2_lo = coords.template FaceArea<X2DIR>(k, j, i);
            const Real area2_hi = coords.template FaceArea<X2DIR>(k, j + 1, i);
            div += area2_lo * pv(ccbulk::face_velocity(4), kji) -
                   area2_hi * pv(ccbulk::face_velocity(4), kji + dj);
          }

          if (ndim > 2) {
            const Real area3_lo = coords.template FaceArea<X3DIR>(k, j, i);
            const Real area3_hi = coords.template FaceArea<X3DIR>(k + 1, j, i);
            div += area3_lo * pv(ccbulk::face_velocity(8), kji) -
                   area3_hi * pv(ccbulk::face_velocity(8), kji + dk);
          }

          pdv(ccbulk::electron_internal_energy(), kji) =
              pv(ccbulk::electron_pressure(), kji) * div / coords.CellVolume(k, j, i);
        });
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Ionization::ConvertElectronEnergyEntropyWork
//! \brief
void ConvertElectronEnergyEntropyWork(MeshData<Real> *md, const EntropyDirection dir,
                                      const IndexDomain domain) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto riot = pm->packages.Get("riot");
  const bool do_ionization = riot->Param<bool>("do_ionization");
  if (!do_ionization) return;

  auto &options = pm->packages.Get("ionization");
  const bool advect_electron_entropy = options->Param<bool>("advect_electron_entropy");
  // if ((!advect_electron_entropy) && (dir == EntropyDirection::ToEnergy)) return;
  if (!advect_electron_entropy) return;

  auto v =
      riot::MakePack<ccbulk::electron_pressure, ccbulk::rho, ccbulk::electron_entropy,
                     ccbulk::electron_internal_energy, ccmat::rho,
                     ccbulk::electron_temperature, ccbulk::electron_bulk_modulus,
                     ccbulk::electron_gruneisen_parameter>(md);
  const int nblocks = v.GetNBlocks();

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(domain, 0, nblocks, md, parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto rho = RiotLoop::make_var_view(idx_range, v, ccbulk::rho());

        // Compute bulk rho by summing material densities
        for (int m = 0; m < nmat; m++) {
          auto rmat = RiotLoop::make_var_view(idx_range, v, ccmat::rho(m));
          RiotLoop::inner(idx_range, [&](const auto kji) {
            rho(kji) = (m == 0) ? rmat(kji) : (rho(kji) + rmat(kji));
          });
          idx_range.TeamBarrier();
        }

        auto s_e = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_entropy());
        auto uu_e =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_internal_energy());
        auto p_e = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_pressure());
        auto bmod_e =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_bulk_modulus());
        auto Gamma_e =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_gruneisen_parameter());

        if (dir == EntropyDirection::ToEntropy) {
          // from electron internal energy density to electron entropy density
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real gam = bmod_e(kji) / (p_e(kji) + 1e-16);
            s_e(kji) = uu_e(kji) * Gamma_e(kji) / std::pow(rho(kji), gam); // specific
            s_e(kji) *= rho(kji);                                          // density
          });
        } else { // from electron entropy density to electron internal energy density
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real gam = bmod_e(kji) / (p_e(kji) + 1e-16);
            s_e(kji) /= rho(kji); // convert to specific
            uu_e(kji) = s_e(kji) * std::pow(rho(kji), gam) / Gamma_e(kji);
          });
        }
      });
} // ConvertElectronEnergyEntropyWork

//----------------------------------------------------------------------------------------
//! \fn  void Ionization::ConvertElectronEnergyToEntropyMesh
//! \brief
void ConvertElectronEnergyToEntropyMesh(Mesh *pm, ParameterInput *pin,
                                        parthenon::SimTime &tm) {
  auto md = pm->mesh_data.Get();
  ConvertElectronEnergyEntropyWork(md.get(), EntropyDirection::ToEntropy,
                                   IndexDomain::entire);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::ConvertElectronEnergyToEntropy
//! \brief
TaskStatus ConvertElectronEnergyToEntropy(MeshData<Real> *u0, const IndexDomain domain) {
  ConvertElectronEnergyEntropyWork(u0, EntropyDirection::ToEntropy, domain);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::ConvertElectronEntropyToEnergy
//! \brief
TaskStatus ConvertElectronEntropyToEnergy(MeshData<Real> *u0, const IndexDomain domain) {
  ConvertElectronEnergyEntropyWork(u0, EntropyDirection::ToEnergy, domain);
  return TaskStatus::complete;
}

struct ConductionPicardControl {
  Real baseline_residual_rms = std::numeric_limits<Real>::infinity();
  Real residual_rms = std::numeric_limits<Real>::infinity();
  Real temperature_floor = 0.0;
  Real step = 1.0;
  Real positivity_step = 1.0;
  Real pseudo_timestep = 0.1;
  // Inexact-Newton forcing state: residual at the start of the previous nonlinear
  // iteration and the relative linear-solve tolerance used for it.
  Real previous_baseline_residual_rms = std::numeric_limits<Real>::infinity();
  Real linear_forcing = 0.0;
  int backtracks = 0;
  int iteration = 0;
  bool retry_line_search = false;
  bool line_search_failed = false;
  bool converged = false;
  bool convergence_checked = false;
};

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
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &minimum) {
          const auto [k, j, i] = idx_range.GetKJI(idx);
          minimum = std::min(minimum,
                             star(b, Ionization::conduction_temperature_star(), k, j, i));
        });
      });
  temperature_minimum->val = std::min(temperature_minimum->val, local_minimum);
  return TaskStatus::complete;
}

template <TransportSpecies Species>
TaskStatus
EnforceConductionTemperatureFloor(MeshData<Real> *md_base,
                                  std::shared_ptr<ConductionPicardControl> control) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature>(md_base);
  const Real temperature_floor = control->temperature_floor;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          Real &temperature = Species == TransportSpecies::Electron
                                  ? state(b, ccbulk::electron_temperature(), k, j, i)
                                  : state(b, ccbulk::temperature(), k, j, i);
          if (std::isfinite(temperature)) {
            temperature = std::max(temperature_floor, temperature);
          }
        });
      });
  return TaskStatus::complete;
}

TaskStatus
SetConductionPseudoTransientDiagonal(MeshData<Real> *md,
                                     std::shared_ptr<ConductionPicardControl> control) {
  using TE = parthenon::TopologicalElement;
  const auto &pkg = md->GetParentPointer()->packages.Get("ionization");
  const bool enabled = pkg->Param<bool>("conduction_pseudo_transient");
  auto v = riot::MakePack<Ionization::diag_loc, Ionization::pseudo_transient_diag>(md);
  const Real inverse_pseudo_time = enabled ? 1.0 / control->pseudo_timestep : 0.0;
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, v.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          v(b, Ionization::pseudo_transient_diag(), k, j, i) =
              inverse_pseudo_time * v(b, Ionization::diag_loc(), k, j, i);
        });
      });
  return TaskStatus::complete;
}

TaskStatus
PrepareConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> residual_norm,
                            std::shared_ptr<parthenon::AllReduce<Real>> eos_norm,
                            std::shared_ptr<parthenon::AllReduce<Real>> flux_norm,
                            std::shared_ptr<ConductionPicardControl> control,
                            std::shared_ptr<Real> linear_tolerance, Mesh *pmesh);
TaskStatus
EvaluateConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> residual_norm,
                             std::shared_ptr<parthenon::AllReduce<Real>> physical_norm,
                             std::shared_ptr<parthenon::AllReduce<Real>> eos_norm,
                             std::shared_ptr<parthenon::AllReduce<Real>> flux_norm,
                             std::shared_ptr<ConductionPicardControl> control,
                             Mesh *pmesh);
TaskStatus
ConductionLineSearchCompletion(std::shared_ptr<ConductionPicardControl> control);
TaskStatus
SetConductionPositiveStep(std::shared_ptr<parthenon::AllReduce<Real>> positive_step,
                          std::shared_ptr<parthenon::AllReduce<Real>> correction_norm,
                          std::shared_ptr<ConductionPicardControl> control, Mesh *pmesh);
template <TransportSpecies Species>
TaskStatus CalculateConductionPositiveStep(MeshData<Real> *md_base, MeshData<Real> *md,
                                           MeshData<Real> *md_u,
                                           parthenon::AllReduce<Real> *positive_step);
TaskStatus
ConductionPicardIterationCompletion(std::shared_ptr<ConductionPicardControl> control,
                                    Mesh *pmesh, int partition);
TaskStatus
RequireConductionPicardConvergence(std::shared_ptr<ConductionPicardControl> control,
                                   Mesh *pmesh);

//----------------------------------------------------------------------------------------
//! \brief Construct one nonlinear conduction attempt.
template <TransportSpecies Species>
parthenon::TaskCollection
ConductionStepAttempt(Mesh *pmesh, parthenon::SimTime &tm, const Real dt,
                      const bool accumulate_timestep_criterion,
                      std::shared_ptr<ConductionPicardControl> &attempt_control) {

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
  const std::string conduction_jfnk_base_container = "conduction_jfnk_base";
  const std::string conduction_u_container = "conduction_u";
  const std::string conduction_rhs_container = "conduction_rhs";
  const std::string conduction_jfnk_u_container = "conduction_jfnk_u";
  const std::string conduction_jfnk_rhs_container = "conduction_jfnk_rhs";

  using solver_t = parthenon::solvers::BiCGSTABSolver<LinearizedDiffusionEquation<delta>>;
  using jfnk_equation_t = JacobianFreeConductionEquation<Species>;
  using jfnk_solver_t = parthenon::solvers::BiCGSTABSolver<
      jfnk_equation_t, AnalyticConductionPreconditioner<jfnk_equation_t>>;
  using conduction_aux_vars_tl =
      parthenon::TypeList<D, Dresponse_low, Dresponse_high, diag_loc, delta,
                          pseudo_transient_diag, conduction_energy_star,
                          conduction_complementary_energy_star, conduction_energy_iterate,
                          conduction_temperature_star, conduction_temperature_iterate,
                          conduction_nonlinear_residual, conduction_pseudo_residual,
                          conduction_residual_scale, conduction_energy_residual,
                          conduction_eos_residual, conduction_flux_residual>;

  using all_vars_tl = parthenon::concatenate_type_lists_t<
      parthenon::TypeList<ccbulk::electron_temperature, ccbulk::temperature>,
      conduction_aux_vars_tl>;

  std::shared_ptr<solver_t> bicgstab_solver =
      pkg->Param<std::shared_ptr<solver_t>>("MGBiCGSTABsolver");
  std::shared_ptr<jfnk_solver_t> jfnk_solver;
  if constexpr (Species == TransportSpecies::Electron) {
    jfnk_solver = pkg->Param<std::shared_ptr<jfnk_solver_t>>("JFNKsolver_electron");
  } else {
    jfnk_solver = pkg->Param<std::shared_ptr<jfnk_solver_t>>("JFNKsolver_ion");
  }
  const bool use_jfnk =
      pkg->Param<std::string>("conduction_linearization") == "jacobian_free";
  *pkg->MutableParam<Real>("dt") = dt;

  // With inexact-Newton forcing the relative tolerance of the linear solve is reset at
  // the start of every nonlinear iteration through this pointer (shared with the solver).
  std::shared_ptr<Real> linear_tolerance;
  if (pkg->Param<bool>("conduction_linear_forcing")) {
    linear_tolerance = use_jfnk
                           ? jfnk_solver->GetParams().relative_residual_tolerance
                           : bicgstab_solver->GetParams().relative_residual_tolerance;
  }

  const int num_partitions = pmesh->DefaultNumPartitions();
  parthenon::TaskRegion &tr = tc.AddRegion(num_partitions);
  auto picard_residual_norm = std::make_shared<parthenon::AllReduce<Real>>();
  auto picard_eos_norm = std::make_shared<parthenon::AllReduce<Real>>();
  auto picard_flux_norm = std::make_shared<parthenon::AllReduce<Real>>();
  auto picard_merit_norm = std::make_shared<parthenon::AllReduce<Real>>();
  auto picard_positive_step = std::make_shared<parthenon::AllReduce<Real>>();
  auto picard_correction_norm = std::make_shared<parthenon::AllReduce<Real>>();
  auto picard_temperature_minimum = std::make_shared<parthenon::AllReduce<Real>>();
  auto picard_control = std::make_shared<ConductionPicardControl>();
  attempt_control = picard_control;
  const int max_picard_iterations =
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
    pmesh->mesh_data.AddShallow(conduction_jfnk_base_container, md_base);
    const std::string &active_u_container =
        use_jfnk ? conduction_jfnk_u_container : conduction_u_container;
    const std::string &active_rhs_container =
        use_jfnk ? conduction_jfnk_rhs_container : conduction_rhs_container;
    auto &md_u = pmesh->mesh_data.Add(active_u_container, md, {delta::name()});

    // holds solution
    auto &md_rhs = pmesh->mesh_data.Add(active_rhs_container, md, {delta::name()});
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
    for (int level = pmesh->GetGMGMinLevel(); level <= pmesh->GetGMGMaxLevel(); ++level) {
      auto partitions = pmesh->GetMultigridBlockPartitions(level);
      if (i >= partitions.size()) continue;
      auto &md_base_mg = pmesh->mesh_data.Add("base", partitions[i]);
      pmesh->mesh_data.Add(conduction_base_container, md_base_mg,
                           parthenon::GetNames<all_vars_tl>());
      pmesh->mesh_data.AddShallow(conduction_jfnk_base_container, md_base_mg);
    }

    const bool multilevel = pmesh->multilevel;

    auto reset_temperature_minimum = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, none,
        [](parthenon::AllReduce<Real> *temperature_minimum) {
          temperature_minimum->val = std::numeric_limits<Real>::max();
          return TaskStatus::complete;
        },
        picard_temperature_minimum.get());
    auto save_star =
        tl.AddTask(reset_temperature_minimum, SaveConductionPicardState<Species>,
                   md_base.get(), md.get());
    auto local_temperature_minimum =
        tl.AddTask(TaskQualifier::local_sync, save_star,
                   CalculateConductionStartTemperatureMinimum<Species>, md.get(),
                   picard_temperature_minimum.get());
    auto start_temperature_minimum =
        tl.AddTask(TaskQualifier::once_per_region, local_temperature_minimum,
                   &parthenon::AllReduce<Real>::StartReduce,
                   picard_temperature_minimum.get(), MPI_MIN);
    auto global_temperature_minimum =
        tl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync,
                   start_temperature_minimum, &parthenon::AllReduce<Real>::CheckReduce,
                   picard_temperature_minimum.get());
    auto set_temperature_floor = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync,
        global_temperature_minimum,
        [](std::shared_ptr<parthenon::AllReduce<Real>> temperature_minimum,
           std::shared_ptr<ConductionPicardControl> control) {
          PARTHENON_REQUIRE(std::isfinite(temperature_minimum->val),
                            "The start-of-step conduction temperature minimum must be "
                            "finite");
          control->temperature_floor = temperature_minimum->val;
          return TaskStatus::complete;
        },
        picard_temperature_minimum, picard_control);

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
    auto initial_residual_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_nonlinear_residual>>(
        initial_residual, tl, picard_residual_norm.get(), md, md);
    auto initial_eos_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_eos_residual>>(initial_residual, tl,
                                                      picard_eos_norm.get(), md, md);
    auto initial_flux_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_flux_residual>>(initial_residual, tl,
                                                       picard_flux_norm.get(), md, md);

    auto [itl, picard_solve] =
        tl.AddSublist(initial_residual_norm | initial_eos_norm | initial_flux_norm,
                      {1, max_picard_iterations});
    auto prepare_line_search =
        itl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync, none,
                    PrepareConductionLineSearch, picard_residual_norm, picard_eos_norm,
                    picard_flux_norm, picard_control, linear_tolerance, pmesh);
    auto pseudo_diagonal =
        itl.AddTask(prepare_line_search, SetConductionPseudoTransientDiagonal, md.get(),
                    picard_control);

    // Solve the conductivity-aware approximate Newton Jacobian against the true
    // nonlinear residual. The local EOS derivative and the temperature response of the
    // face conductivity are both refreshed at every nonlinear iterate.
    parthenon::TaskID init_solve;
    parthenon::TaskID solve;
    if (use_jfnk) {
      init_solve = jfnk_solver->AddSetupTasks(itl, pseudo_diagonal, i, pmesh);
      solve = jfnk_solver->AddTasks(itl, init_solve, i, pmesh);
    } else {
      init_solve = bicgstab_solver->AddSetupTasks(itl, pseudo_diagonal, i, pmesh);
      solve = bicgstab_solver->AddTasks(itl, init_solve, i, pmesh);
    }
    auto exchange_correction =
        parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
            solve, itl, md_u, multilevel);
    auto correction_norm =
        parthenon::solvers::utils::DotProduct<parthenon::TypeList<delta>>(
            exchange_correction, itl, picard_correction_norm.get(), md_u, md_u);
    auto reset_positive_step = itl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, correction_norm,
        [](parthenon::AllReduce<Real> *positive_step) {
          positive_step->val = 1.0;
          return TaskStatus::complete;
        },
        picard_positive_step.get());
    auto local_positive_step =
        itl.AddTask(TaskQualifier::local_sync, reset_positive_step,
                    CalculateConductionPositiveStep<Species>, md_base.get(), md.get(),
                    md_u.get(), picard_positive_step.get());
    auto start_positive_step = itl.AddTask(
        TaskQualifier::once_per_region, local_positive_step,
        &parthenon::AllReduce<Real>::StartReduce, picard_positive_step.get(), MPI_MIN);
    auto global_positive_step = itl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, start_positive_step,
        &parthenon::AllReduce<Real>::CheckReduce, picard_positive_step.get());
    auto set_positive_step =
        itl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync,
                    global_positive_step, SetConductionPositiveStep, picard_positive_step,
                    picard_correction_norm, picard_control, pmesh);

    auto [lsl, line_search] =
        itl.AddSublist(set_positive_step, {1, max_line_search_evaluations});
    auto trial_temperature =
        lsl.AddTask(none, ApplyConductionPicardTemperature<Species>, md_base.get(),
                    md.get(), md_u.get(), picard_control);
    auto exchange_trial_temperature =
        parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
            trial_temperature, lsl, md_temperature, multilevel);
    auto floor_trial_temperature = lsl.AddTask(exchange_trial_temperature,
                                               EnforceConductionTemperatureFloor<Species>,
                                               md_base.get(), picard_control);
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
    auto pseudo_residual =
        lsl.AddTask(physical_residual, AddConductionPseudoTransientResidual<Species>,
                    md_base.get(), md.get(), md_rhs.get());
    auto merit_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_pseudo_residual>>(pseudo_residual, lsl,
                                                         picard_merit_norm.get(), md, md);
    auto physical_residual_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_nonlinear_residual>>(
        physical_residual, lsl, picard_residual_norm.get(), md, md);
    auto eos_residual_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_eos_residual>>(physical_residual, lsl,
                                                      picard_eos_norm.get(), md, md);
    auto flux_residual_norm = parthenon::solvers::utils::DotProduct<
        parthenon::TypeList<conduction_flux_residual>>(physical_residual, lsl,
                                                       picard_flux_norm.get(), md, md);
    auto evaluate_line_search = lsl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync,
        merit_norm | physical_residual_norm | eos_residual_norm | flux_residual_norm,
        EvaluateConductionLineSearch, picard_merit_norm, picard_residual_norm,
        picard_eos_norm, picard_flux_norm, picard_control, pmesh);
    lsl.AddTask(TaskQualifier::completion, evaluate_line_search,
                ConductionLineSearchCompletion, picard_control);

    auto save_iterate = itl.AddTask(line_search, SaveConductionPicardIterate<Species>,
                                    md_base.get(), md.get());
    auto sync = itl.AddTask(TaskQualifier::local_sync, save_iterate,
                            []() { return TaskStatus::complete; });
    itl.AddTask(TaskQualifier::completion, sync, ConductionPicardIterationCompletion,
                picard_control, pmesh, i);

    auto require_convergence = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, picard_solve,
        RequireConductionPicardConvergence, picard_control, pmesh);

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
  std::shared_ptr<ConductionPicardControl> attempt_control;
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

//! Face coefficients of the conduction operator from the cell coefficients: the
//! arithmetic mean D_face = 0.5 (Dcell_low + Dcell_high) and the conductivity-response
//! terms Dresponse_{low,high} = 0.5 Dcell_dT * grad(T) of the Jacobian. Shared by the
//! electron and ion conduction; only the temperature differs.
template <TransportSpecies Species>
void ComputeConductionFaceCoefficients(MeshData<Real> *md, MeshData<Real> *md_out) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using temperature_t =
      std::conditional_t<Species == TransportSpecies::Electron,
                         ccbulk::electron_temperature, ccbulk::temperature>;

  auto v = riot::MakePack<temperature_t, Ionization::Dcell, Ionization::Dcell_dT>(md);
  auto v_out = riot::MakePack<Ionization::D, Ionization::Dresponse_low,
                              Ionization::Dresponse_high>(md_out);
  const int nblocks = v.GetNBlocks();
  const int ndim = md->GetParentPointer()->ndim;

  // Dcell is cell-centered while D lives on faces, and the stencil reaches the low-side
  // neighbor, so this loop uses (k, j, i).
  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    const int ioff = dim == 0;
    const int joff = dim == 1;
    const int koff = dim == 2;
    using lt = RiotUtils::LoopType<>;
    auto idx_space_face = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, md, te);
    RiotLoop::outer(
        idx_space_face, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            v_out(b, te, Ionization::D(), k, j, i) =
                0.5 * (v(b, Ionization::Dcell(), k, j, i) +
                       v(b, Ionization::Dcell(), k - koff, j - joff, i - ioff));
            const Real temperature_gradient =
                (v(b, temperature_t(), k, j, i) -
                 v(b, temperature_t(), k - koff, j - joff, i - ioff)) /
                v_out.GetCoordinates(b).Dxc(dim + 1, k, j, i);
            v_out(b, te, Ionization::Dresponse_high(), k, j, i) =
                0.5 * v(b, Ionization::Dcell_dT(), k, j, i) * temperature_gradient;
            v_out(b, te, Ionization::Dresponse_low(), k, j, i) =
                0.5 * v(b, Ionization::Dcell_dT(), k - koff, j - joff, i - ioff) *
                temperature_gradient;
          });
        });
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateElectronThermalDiffusionCoefficient
//! \brief Electron thermal diffusion coefficient
TaskStatus CalculateElectronThermalDiffusionCoefficient(MeshData<Real> *md,
                                                        MeshData<Real> *md_out,
                                                        const Real dt) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const Real k_e_const = options->Param<Real>("electron_conductivity");
  const std::string electron_conductivity_model =
      options->Param<std::string>("electron_conductivity_model");
  const ElectronThermalConductivityModel electron_model =
      ElectronConductivityModelEnumFromString(electron_conductivity_model);
  const std::string coulomb_logarithm = options->Param<std::string>("coulomb_logarithm");
  const Real zbar_floor = options->Param<Real>("zbar_floor");
  const Real ion_number_density_floor = options->Param<Real>("ion_number_density_floor");
  const bool fully_ionized = options->Param<bool>("fully_ionized");

  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                     ccbulk::electron_temperature, ccbulk::temperature,
                     cm::ionization_zbar, ccmat::volume_fraction,
                     ccbulk::electron_number_density, Ionization::Dcell,
                     Ionization::Dcell_dT, Ionization::conduction_temperature_star>(md);
  auto v_out = riot::MakePack<Ionization::D, Ionization::Dresponse_low,
                              Ionization::Dresponse_high>(md_out);
  const int nblocks = v.GetNBlocks();
  const int ndim = pm->ndim;

  CoulombLogarithmKind logKind = ParseCoulombLogarithmKind(coulomb_logarithm);

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto d_cell = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell());
        auto d_cell_dt = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell_dT());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        auto tstar = RiotLoop::make_var_view(idx_range, v,
                                             Ionization::conduction_temperature_star());
        auto ccbulk_ne =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_number_density());

        // Compute conductivity for each material and accumulate
        for (int m = 0; m < nmat; ++m) {
          auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          // Leave the ionization state at the current (trial) electron temperature in the
          // per-material zbar field, exactly as FillDerived would, so the residual
          // evaluated at the same temperature can reuse it.
          auto zbar_m = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          const Real mu_m = ion_eos(eos_map[m]).MeanAtomicMass();
          const Real znuc_m = ion_eos(eos_map[m]).MeanAtomicNumber();
          const Real mi = CouplingModelConstants::amu * mu_m;

          if (electron_model ==
              ElectronThermalConductivityModel::SpitzerVolumeAverageHarmonic) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              Real zbar = znuc_m;
              ComputeIonizationState(mu_m, znuc_m, rhom(kji), tele(kji), zbar,
                                     fully_ionized);
              zbar_m(kji) = zbar;
              const Real nem = rhom(kji) * zbar;
              const Real k_mat =
                  SpitzerHarmConductivity(tele(kji), tion(kji), nem, ni, mi, zbar,
                                          logKind, zbar_floor, ion_number_density_floor);
              Real tB, zB;
              OneSidedDifferencePoint(mu_m, znuc_m, rhom(kji), tele(kji), tstar(kji),
                                      zbar, fully_ionized, tB, zB);
              const Real kB =
                  SpitzerHarmConductivity(tB, tion(kji), rhom(kji) * zB, ni, mi, zB,
                                          logKind, zbar_floor, ion_number_density_floor);
              d_cell(kji) =
                  (m == 0) ? (fvm(kji) / k_mat) : (d_cell(kji) + fvm(kji) / k_mat);
              const Real inverse_k_derivative =
                  (1.0 / kB - 1.0 / k_mat) / (tB - tele(kji));
              d_cell_dt(kji) = (m == 0)
                                   ? fvm(kji) * inverse_k_derivative
                                   : d_cell_dt(kji) + fvm(kji) * inverse_k_derivative;
            });
          } else if (electron_model ==
                     ElectronThermalConductivityModel::SpitzerVolumeAverageArithmetic) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              Real zbar = znuc_m;
              ComputeIonizationState(mu_m, znuc_m, rhom(kji), tele(kji), zbar,
                                     fully_ionized);
              zbar_m(kji) = zbar;
              const Real nem = zbar * ni;
              const Real k_mat =
                  SpitzerHarmConductivity(tele(kji), tion(kji), nem, ni, mi, zbar,
                                          logKind, zbar_floor, ion_number_density_floor);
              Real tB, zB;
              OneSidedDifferencePoint(mu_m, znuc_m, rhom(kji), tele(kji), tstar(kji),
                                      zbar, fully_ionized, tB, zB);
              const Real kB =
                  SpitzerHarmConductivity(tB, tion(kji), zB * ni, ni, mi, zB, logKind,
                                          zbar_floor, ion_number_density_floor);
              const Real k_derivative = (kB - k_mat) / (tB - tele(kji));
              d_cell(kji) = (m == 0) ? (dt * fvm(kji) * k_mat)
                                     : (d_cell(kji) + dt * fvm(kji) * k_mat);
              d_cell_dt(kji) = (m == 0) ? dt * fvm(kji) * k_derivative
                                        : d_cell_dt(kji) + dt * fvm(kji) * k_derivative;
            });
          } else if (electron_model == ElectronThermalConductivityModel::
                                           SpitzerElectronNumberDensityAverage) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              Real zbar = znuc_m;
              ComputeIonizationState(mu_m, znuc_m, rhom(kji), tele(kji), zbar,
                                     fully_ionized);
              zbar_m(kji) = zbar;
              const Real nem = zbar * ni;
              const Real k_mat =
                  SpitzerHarmConductivity(tele(kji), tion(kji), nem, ni, mi, zbar,
                                          logKind, zbar_floor, ion_number_density_floor);
              Real tB, zB;
              OneSidedDifferencePoint(mu_m, znuc_m, rhom(kji), tele(kji), tstar(kji),
                                      zbar, fully_ionized, tB, zB);
              const Real nem_B = zB * ni;
              const Real kB =
                  SpitzerHarmConductivity(tB, tion(kji), nem_B, ni, mi, zB, logKind,
                                          zbar_floor, ion_number_density_floor);
              const Real weighted_derivative =
                  (nem_B * kB - nem * k_mat) / (tB - tele(kji));
              d_cell(kji) =
                  (m == 0) ? (dt * fvm(kji) * nem * k_mat / ccbulk_ne(kji))
                           : (d_cell(kji) + dt * fvm(kji) * nem * k_mat / ccbulk_ne(kji));
              d_cell_dt(kji) =
                  (m == 0) ? dt * fvm(kji) * weighted_derivative / ccbulk_ne(kji)
                           : d_cell_dt(kji) +
                                 dt * fvm(kji) * weighted_derivative / ccbulk_ne(kji);
            });
          } else { // constant
            RiotLoop::inner(idx_range, [&](const auto kji) {
              d_cell(kji) = (m == 0) ? (dt * fvm(kji) * k_e_const) // folding dt in here
                                     : (d_cell(kji) + dt * fvm(kji) * k_e_const);
              d_cell_dt(kji) = 0.0;
            });
          } // electron conductivity model
          idx_range.TeamBarrier();
        } // nmat

        // Finalize harmonic average
        if (electron_model ==
            ElectronThermalConductivityModel::SpitzerVolumeAverageHarmonic) {
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real inverse_average = d_cell(kji);
            d_cell(kji) = dt / inverse_average;
            d_cell_dt(kji) = -dt * d_cell_dt(kji) / (inverse_average * inverse_average);
          });
        }
      });

  ComputeConductionFaceCoefficients<TransportSpecies::Electron>(md, md_out);
  return TaskStatus::complete;
} // CalculateElectronThermalDiffusionCoefficient

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::CalculateIonThermalDiffusionCoefficient
//! \brief Sets the local diagonal for the solve and stores the old temperature
//! for the timestep control.
//! Ion thermal diffusion coefficient
TaskStatus CalculateIonThermalDiffusionCoefficient(MeshData<Real> *md,
                                                   MeshData<Real> *md_out,
                                                   const Real dt) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const Real k_i_const = options->Param<Real>("ion_conductivity");
  const std::string ion_conductivity_model =
      options->Param<std::string>("ion_conductivity_model");
  const IonThermalConductivityModel ion_model =
      IonConductivityModelEnumFromString(ion_conductivity_model);
  const std::string coulomb_logarithm = options->Param<std::string>("coulomb_logarithm");
  const Real zbar_floor = options->Param<Real>("zbar_floor");
  const Real ion_number_density_floor = options->Param<Real>("ion_number_density_floor");

  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                     ccbulk::electron_temperature, ccbulk::temperature,
                     cm::ionization_zbar, ccmat::volume_fraction,
                     ccbulk::electron_number_density, Ionization::Dcell,
                     Ionization::Dcell_dT, Ionization::conduction_temperature_star>(md);
  const int nblocks = v.GetNBlocks();

  CoulombLogarithmKind logKind = ParseCoulombLogarithmKind(coulomb_logarithm);

  // ion thermal conductivities
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        auto d_cell = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell());
        auto d_cell_dt = RiotLoop::make_var_view(idx_range, v, Ionization::Dcell_dT());
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        auto tstar = RiotLoop::make_var_view(idx_range, v,
                                             Ionization::conduction_temperature_star());

        for (int m = 0; m < nmat; ++m) {
          auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          auto zbarm = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          const Real mu_m = ion_eos(eos_map[m]).MeanAtomicMass();
          const Real mi = CouplingModelConstants::amu * mu_m;

          if (ion_model == IonThermalConductivityModel::Braginskii) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              const Real nem = zbarm(kji) * ni;
              const Real k_mat =
                  BraginskiiConductivity(tele(kji), nem, tion(kji), ni, mi, zbarm(kji),
                                         zbar_floor, ion_number_density_floor);
              // One-sided difference, as for the electrons. zbar is fixed (it follows the
              // electron temperature), so there is no ionization state to resolve and the
              // step is just the shared direction and size.
              const Real tB =
                  tion(kji) + OneSidedDifferenceStep(tion(kji), tstar(kji), 1.e-3);
              const Real kB =
                  BraginskiiConductivity(tele(kji), nem, tB, ni, mi, zbarm(kji),
                                         zbar_floor, ion_number_density_floor);
              const Real k_derivative = (kB - k_mat) / (tB - tion(kji));
              d_cell(kji) = (m == 0) ? (fvm(kji) * dt * k_mat) // folding dt in here
                                     : (d_cell(kji) + fvm(kji) * dt * k_mat);
              d_cell_dt(kji) = (m == 0) ? fvm(kji) * dt * k_derivative
                                        : d_cell_dt(kji) + fvm(kji) * dt * k_derivative;
            });
          } else { // constant
            RiotLoop::inner(idx_range, [&](const auto kji) {
              d_cell(kji) = (m == 0) ? (fvm(kji) * dt * k_i_const) // folding dt in here
                                     : (d_cell(kji) + fvm(kji) * dt * k_i_const);
              d_cell_dt(kji) = 0.0;
            });
          }
          idx_range.TeamBarrier();
        }
      });

  ComputeConductionFaceCoefficients<TransportSpecies::Ion>(md, md_out);
  return TaskStatus::complete;
} // CalculateIonThermalDiffusionCoefficient

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::SetLocal
//! \brief
template <TransportSpecies Species>
TaskStatus SetLocal(MeshData<Real> *md, MeshData<Real> *md_out) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const bool fully_ionized = options->Param<bool>("fully_ionized");
  // The conductivity kernel run at this same temperature immediately before (the task
  // graph orders it so) has left the ionization state at T in cm::ionization_zbar. The
  // constant conductivity model never evaluates it, so compute it here in that case.
  const bool use_cached_zbar =
      (Species == TransportSpecies::Electron) &&
      (ElectronConductivityModelEnumFromString(options->Param<std::string>(
           "electron_conductivity_model")) != ElectronThermalConductivityModel::Constant);

  auto &materials = pm->packages.Get("materials");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v = riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                          ccbulk::electron_temperature, ccbulk::temperature,
                          cm::ionization_zbar, ccmat::volume_fraction,
                          Ionization::temperature_old,
                          Ionization::conduction_temperature_star>(md);
  auto v_out = riot::MakePack<Ionization::diag_loc>(md_out);
  const int nblocks = v.GetNBlocks();

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md, TE::CC);
  if (Species == TransportSpecies::Electron) {
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const int nmat = v.GetSize(b, ccmat::rho());
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            const Real tele = v(b, ccbulk::electron_temperature(), k, j, i);
            const Real tele_start =
                v(b, Ionization::conduction_temperature_star(), k, j, i);
            Real rhocve_sum = 0.0;
            RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
            for (int m = 0; m < nmat; ++m) {
              auto &eose = electron_eos(eos_map[m]);
              auto &eosi = ion_eos(eos_map[m]);
              const Real rhom = v(b, cm::rho(m), k, j, i);
              const Real fvm = v(b, ccmat::volume_fraction(m), k, j, i);
              const Real anuc = eosi.MeanAtomicMass();
              const Real znuc = eosi.MeanAtomicNumber();
              Real zA = znuc;
              if (use_cached_zbar) {
                zA = v(b, cm::ionization_zbar(m), k, j, i);
              } else {
                ComputeIonizationState(anuc, znuc, rhom, tele, zA, fully_ionized);
              }
              Real tB, zB;
              OneSidedDifferencePoint(anuc, znuc, rhom, tele, tele_start, zA,
                                      fully_ionized, tB, zB);
              RiotEOS::LambdaIndexerSimple lambda_A(zA);
              RiotEOS::LambdaIndexerSimple lambda_B(zB);
              const Real eA =
                  eose.InternalEnergyFromDensityTemperature(rhom, tele, lambda_A);
              const Real eB =
                  eose.InternalEnergyFromDensityTemperature(rhom, tB, lambda_B);
              Real cvem = (eB - eA) / (tB - tele);
              if (!(cvem > 0.0) || !std::isfinite(cvem)) {
                cvem = eose.SpecificHeatFromDensityTemperature(rhom, tele, lambda[m]);
              }

              rhocve_sum += rhom * cvem * fvm;
            }
            v_out(b, Ionization::diag_loc(), k, j, i) = rhocve_sum;
            v(b, Ionization::temperature_old(), k, j, i) = tele;
          });
        });
  } else {
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const int nmat = v.GetSize(b, ccmat::rho());
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            const Real tion = v(b, ccbulk::temperature(), k, j, i);
            Real rhocvi_sum = 0.0;
            RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
            for (int m = 0; m < nmat; ++m) {
              auto &eosi = ion_eos(eos_map[m]);
              const Real rhom = v(b, cm::rho(m), k, j, i);
              const Real fvm = v(b, ccmat::volume_fraction(m), k, j, i);
              const Real dT = 1.e-4 * std::max(std::abs(tion), Real(1.0));
              const Real tlo = std::max(tion - dT, std::numeric_limits<Real>::min());
              const Real thi = tion + dT;
              const Real elo =
                  eosi.InternalEnergyFromDensityTemperature(rhom, tlo, lambda[m]);
              const Real ehi =
                  eosi.InternalEnergyFromDensityTemperature(rhom, thi, lambda[m]);
              Real cvim = (ehi - elo) / (thi - tlo);
              if (!(cvim > 0.0) || !std::isfinite(cvim)) {
                cvim = eosi.SpecificHeatFromDensityTemperature(rhom, tion, lambda[m]);
              }

              rhocvi_sum += rhom * cvim * fvm;
            }
            v_out(b, Ionization::diag_loc(), k, j, i) = rhocvi_sum;
          });
        });
  }
  return TaskStatus::complete;
} // SetLocal

template TaskStatus SetLocal<TransportSpecies::Electron>(MeshData<Real> *md,
                                                         MeshData<Real> *md_out);
template TaskStatus SetLocal<TransportSpecies::Ion>(MeshData<Real> *md,
                                                    MeshData<Real> *md_out);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::InitializeConductionQuantities
//! \brief
TaskStatus InitializeConductionQuantities(MeshData<Real> *md_base, MeshData<Real> *md) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto pm = md->GetParentPointer();

  auto v_base = riot::MakePack<ccbulk::electron_temperature>(md_base);
  auto v = riot::MakePack<ccbulk::electron_temperature>(md);
  const int nblocks = v.GetNBlocks();

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto tele_base =
            RiotLoop::make_var_view(idx_range, v_base, ccbulk::electron_temperature());
        auto tele_out =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        RiotLoop::inner(idx_range,
                        [&](const auto kji) { tele_out(kji) = tele_base(kji); });
      });
  return TaskStatus::complete;
} // InitializeConductionQuantities

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::SaveConductionPicardState
//! \brief Save the beginning-of-step state and initialize the Picard iterate.
template <TransportSpecies Species>
TaskStatus SaveConductionPicardState(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto state =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho,
                     ccmat::volume_fraction, ccbulk::electron_temperature,
                     ccbulk::temperature, ccbulk::electron_internal_energy,
                     ccbulk::internal_energy, ccbulk::total_material_energy>(md_base);
  auto picard = riot::MakePack<Ionization::conduction_energy_star,
                               Ionization::conduction_complementary_energy_star,
                               Ionization::conduction_energy_iterate,
                               Ionization::conduction_temperature_star,
                               Ionization::conduction_temperature_iterate>(md);

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, picard.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real temperature = ConductionTemperature<Species>(state, b, k, j, i);
          const Real energy = ConductionEnergy<Species>(state, b, k, j, i);
          picard(b, Ionization::conduction_temperature_star(), k, j, i) = temperature;
          picard(b, Ionization::conduction_temperature_iterate(), k, j, i) = temperature;
          picard(b, Ionization::conduction_energy_star(), k, j, i) = energy;
          picard(b, Ionization::conduction_energy_iterate(), k, j, i) = energy;
          picard(b, Ionization::conduction_complementary_energy_star(), k, j, i) =
              state(b, ccbulk::total_material_energy(), k, j, i) - energy;
        });
      });

  return TaskStatus::complete;
}

template TaskStatus
SaveConductionPicardState<TransportSpecies::Electron>(MeshData<Real> *md_base,
                                                      MeshData<Real> *md);
template TaskStatus
SaveConductionPicardState<TransportSpecies::Ion>(MeshData<Real> *md_base,
                                                 MeshData<Real> *md);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::RestoreConductionStarTemperature
//! \brief Restart a frozen-coefficient Picard solve from the beginning-of-step state.
template <TransportSpecies Species>
TaskStatus RestoreConductionStarTemperature(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;

  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature>(md_base);
  auto picard = riot::MakePack<Ionization::conduction_temperature_star>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, picard.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          Real &temperature = Species == TransportSpecies::Electron
                                  ? state(b, ccbulk::electron_temperature(), k, j, i)
                                  : state(b, ccbulk::temperature(), k, j, i);
          temperature = picard(b, Ionization::conduction_temperature_star(), k, j, i);
        });
      });
  return TaskStatus::complete;
}

template TaskStatus
RestoreConductionStarTemperature<TransportSpecies::Electron>(MeshData<Real> *md_base,
                                                             MeshData<Real> *md);
template TaskStatus
RestoreConductionStarTemperature<TransportSpecies::Ion>(MeshData<Real> *md_base,
                                                        MeshData<Real> *md);

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Ionization::CalculateConductionPositiveStep
//! \brief Reject non-finite solver corrections before applying the temperature floor.
template <TransportSpecies Species>
TaskStatus CalculateConductionPositiveStep(MeshData<Real> *md_base, MeshData<Real> *md,
                                           MeshData<Real> *md_u,
                                           parthenon::AllReduce<Real> *positive_step) {
  using TE = parthenon::TopologicalElement;
  (void)md_base;
  (void)md;
  auto update = riot::MakePack<Ionization::delta>(md_u);
  using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
  auto idx_space =
      rt::GetIndexSpace(IndexDomain::interior, 0, update.GetNBlocks(), md_u, TE::CC);
  const Real local_positive_step = RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &minimum_step) {
          const auto [k, j, i] = idx_range.GetKJI(idx);
          const Real correction = update(b, Ionization::delta(), k, j, i);
          const Real admissible_step = std::isfinite(correction) ? 1.0 : 0.0;
          minimum_step = std::min(minimum_step, admissible_step);
        });
      });
  positive_step->val = std::min(positive_step->val, local_positive_step);
  return TaskStatus::complete;
}

template TaskStatus CalculateConductionPositiveStep<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    parthenon::AllReduce<Real> *positive_step);
template TaskStatus CalculateConductionPositiveStep<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    parthenon::AllReduce<Real> *positive_step);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::ApplyConductionPicardTemperature
//! \brief Apply a correction projected onto the global start-of-step temperature floor.
template <TransportSpecies Species>
TaskStatus
ApplyConductionPicardTemperature(MeshData<Real> *md_base, MeshData<Real> *md,
                                 MeshData<Real> *md_u,
                                 std::shared_ptr<ConductionPicardControl> control) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto update = riot::MakePack<Ionization::delta>(md_u);
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature>(md_base);
  auto iterate = riot::MakePack<Ionization::conduction_temperature_iterate>(md);
  const Real step = control->step;
  const Real temperature_floor = control->temperature_floor;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, update.GetNBlocks(), md_u, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          Real &temperature = Species == TransportSpecies::Electron
                                  ? state(b, ccbulk::electron_temperature(), k, j, i)
                                  : state(b, ccbulk::temperature(), k, j, i);
          const Real old_temperature =
              iterate(b, Ionization::conduction_temperature_iterate(), k, j, i);
          // A zero step means the correction was rejected (non-finite) or the iterate is
          // already converged; the trial is then the iterate itself. Do not multiply
          // by the correction: 0 * NaN is NaN and would poison the trial state.
          const Real proposed_temperature =
              (step == 0.0)
                  ? old_temperature
                  : old_temperature - step * update(b, Ionization::delta(), k, j, i);
          temperature = std::isfinite(proposed_temperature)
                            ? std::max(temperature_floor, proposed_temperature)
                            : proposed_temperature;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus ApplyConductionPicardTemperature<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    std::shared_ptr<ConductionPicardControl> control);
template TaskStatus ApplyConductionPicardTemperature<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_u,
    std::shared_ptr<ConductionPicardControl> control);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::ReplaceEnergyFromConductionFlux
//! \brief Conservatively replace the Picard energy iterate by E* - div(F).
template <TransportSpecies Species>
TaskStatus ReplaceEnergyFromConductionFlux(MeshData<Real> *md_base, MeshData<Real> *md,
                                           MeshData<Real> *md_flux_divergence) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto flux_divergence = riot::MakePack<Ionization::delta>(md_flux_divergence);
  auto picard = riot::MakePack<Ionization::conduction_energy_star,
                               Ionization::conduction_complementary_energy_star>(md);
  auto state =
      riot::MakePack<ccbulk::total_material_energy, ccbulk::electron_internal_energy>(
          md_base);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(
      IndexDomain::interior, 0, flux_divergence.GetNBlocks(), md_flux_divergence, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real candidate_energy =
              picard(b, Ionization::conduction_energy_star(), k, j, i) -
              flux_divergence(b, Ionization::delta(), k, j, i);
          if constexpr (Species == TransportSpecies::Electron) {
            const Real new_energy = candidate_energy;
            state(b, ccbulk::electron_internal_energy(), k, j, i) = new_energy;
            state(b, ccbulk::total_material_energy(), k, j, i) =
                picard(b, Ionization::conduction_complementary_energy_star(), k, j, i) +
                new_energy;
          } else {
            const Real new_energy = candidate_energy;
            state(b, ccbulk::total_material_energy(), k, j, i) =
                picard(b, Ionization::conduction_complementary_energy_star(), k, j, i) +
                new_energy;
          }
        });
      });
  return TaskStatus::complete;
}

template TaskStatus ReplaceEnergyFromConductionFlux<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_flux_divergence);
template TaskStatus ReplaceEnergyFromConductionFlux<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_flux_divergence);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::AddConductionEnergyResidual
//! \brief Form R(T) = E(T) - E* + div[-dt k(T) grad(T)].
template <TransportSpecies Species>
TaskStatus AddConductionEnergyResidual(MeshData<Real> *md_base, MeshData<Real> *md,
                                       MeshData<Real> *md_rhs) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  auto pm = md_base->GetParentPointer();
  const auto &options = pm->packages.Get("ionization");
  const bool fully_ionized = options->Param<bool>("fully_ionized");
  // The ionization state used by the residual is in cm::ionization_zbar:
  //  * electron conduction with a Spitzer model: the conductivity kernel that always runs
  //    at the same temperature immediately before this residual (initial iterate, every
  //    line search trial, and each JFNK perturbation) has just stored it there;
  //  * ion conduction: it is fixed by the electron temperature, which does not change
  //    during the ion step, and FillDerived has already computed it from that
  //    temperature.
  // Only electron conduction with the constant conductivity model, which never evaluates
  // it, has to compute it here.
  const ElectronThermalConductivityModel electron_model =
      ElectronConductivityModelEnumFromString(
          options->Param<std::string>("electron_conductivity_model"));
  const bool use_cached_zbar =
      (Species == TransportSpecies::Ion) ||
      (electron_model != ElectronThermalConductivityModel::Constant);
  auto &materials = pm->packages.Get("materials");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
  auto state = riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho,
                              ccmat::volume_fraction, ccbulk::electron_temperature,
                              ccbulk::temperature, cm::ionization_zbar>(md_base);
  auto nonlinear = riot::MakePack<
      Ionization::conduction_energy_star, Ionization::conduction_nonlinear_residual,
      Ionization::conduction_pseudo_residual, Ionization::conduction_residual_scale,
      Ionization::conduction_energy_residual, Ionization::conduction_eos_residual,
      Ionization::conduction_flux_residual, Ionization::diag_loc>(md);
  auto rhs = riot::MakePack<Ionization::delta>(md_rhs);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, rhs.GetNBlocks(), md_rhs, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = state.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(state, b, nmat, eos_from_matid, nphase, eos_map);
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real temperature = ConductionTemperature<Species>(state, b, k, j, i);
          Real energy = 0.0;
          for (int m = 0; m < nmat; ++m) {
            const auto &eos = Species == TransportSpecies::Electron
                                  ? electron_eos(eos_map[m])
                                  : ion_eos(eos_map[m]);
            const auto &eosi = ion_eos(eos_map[m]);
            const Real rho = state(b, cm::rho(m), k, j, i);
            const Real volume_fraction = state(b, ccmat::volume_fraction(m), k, j, i);
            Real zbar = eosi.MeanAtomicNumber();
            if (use_cached_zbar) {
              zbar = state(b, cm::ionization_zbar(m), k, j, i);
            } else {
              // electron conduction, constant conductivity: the ionizing temperature is
              // the electron temperature being solved for
              ComputeIonizationState(eosi.MeanAtomicMass(), eosi.MeanAtomicNumber(), rho,
                                     temperature, zbar, fully_ionized);
            }
            RiotEOS::LambdaIndexerSimple lambda(zbar);
            energy += volume_fraction * rho *
                      eos.InternalEnergyFromDensityTemperature(rho, temperature, lambda);
          }
          const Real flux_residual = rhs(b, Ionization::delta(), k, j, i);
          const Real eos_residual =
              energy - nonlinear(b, Ionization::conduction_energy_star(), k, j, i);
          const Real residual = flux_residual + eos_residual;
          rhs(b, Ionization::delta(), k, j, i) = residual;
          nonlinear(b, Ionization::conduction_energy_residual(), k, j, i) = residual;
          const Real scale = std::max(
              {std::abs(energy),
               std::abs(nonlinear(b, Ionization::conduction_energy_star(), k, j, i)),
               std::abs(nonlinear(b, Ionization::diag_loc(), k, j, i) * temperature),
               Real(1.e-100)});
          nonlinear(b, Ionization::conduction_nonlinear_residual(), k, j, i) =
              residual / scale;
          nonlinear(b, Ionization::conduction_eos_residual(), k, j, i) =
              eos_residual / scale;
          nonlinear(b, Ionization::conduction_flux_residual(), k, j, i) =
              flux_residual / scale;
          nonlinear(b, Ionization::conduction_pseudo_residual(), k, j, i) =
              residual / scale;
          nonlinear(b, Ionization::conduction_residual_scale(), k, j, i) = scale;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus AddConductionEnergyResidual<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_rhs);
template TaskStatus AddConductionEnergyResidual<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_rhs);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::AddConductionPseudoTransientResidual
//! \brief Form G(T;T_k) = R(T) + M_k (T - T_k) / pseudo_dt for globalization.
//!
//! The physical residual and conserved state are intentionally left untouched. At the
//! beginning of a nonlinear iteration T == T_k, so G == R and the linear right-hand
//! side is the physical residual. The matching M_k/pseudo_dt term is included in both
//! analytic and matrix-free Jacobians through pseudo_transient_diag.
template <TransportSpecies Species>
TaskStatus AddConductionPseudoTransientResidual(MeshData<Real> *md_base,
                                                MeshData<Real> *md,
                                                MeshData<Real> *md_rhs) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  const auto &pkg = md_base->GetParentPointer()->packages.Get("ionization");
  const bool enabled = pkg->Param<bool>("conduction_pseudo_transient");
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature>(md_base);
  auto nonlinear = riot::MakePack<
      Ionization::conduction_temperature_iterate, Ionization::conduction_energy_residual,
      Ionization::conduction_pseudo_residual, Ionization::conduction_residual_scale,
      Ionization::pseudo_transient_diag>(md);
  auto rhs = riot::MakePack<Ionization::delta>(md_rhs);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, rhs.GetNBlocks(), md_rhs, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real temperature = Species == TransportSpecies::Electron
                                       ? state(b, ccbulk::electron_temperature(), k, j, i)
                                       : state(b, ccbulk::temperature(), k, j, i);
          const Real anchor =
              nonlinear(b, Ionization::conduction_temperature_iterate(), k, j, i);
          const Real pseudo_term =
              enabled ? nonlinear(b, Ionization::pseudo_transient_diag(), k, j, i) *
                            (temperature - anchor)
                      : 0.0;
          const Real augmented =
              nonlinear(b, Ionization::conduction_energy_residual(), k, j, i) +
              pseudo_term;
          nonlinear(b, Ionization::conduction_pseudo_residual(), k, j, i) =
              augmented / nonlinear(b, Ionization::conduction_residual_scale(), k, j, i);
        });
      });
  return TaskStatus::complete;
}

template TaskStatus AddConductionPseudoTransientResidual<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_rhs);
template TaskStatus AddConductionPseudoTransientResidual<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_rhs);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::MeasureConductionPicardUpdate
//! \brief Store the normalized undamped Picard candidate update for convergence.
template <TransportSpecies Species>
TaskStatus MeasureConductionPicardUpdate(MeshData<Real> *md_base, MeshData<Real> *md,
                                         MeshData<Real> *md_update) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state = riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature>(md_base);
  auto iterate = riot::MakePack<Ionization::conduction_temperature_iterate>(md);
  auto update = riot::MakePack<Ionization::delta>(md_update);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, update.GetNBlocks(), md_update, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real temperature = Species == TransportSpecies::Electron
                                       ? state(b, ccbulk::electron_temperature(), k, j, i)
                                       : state(b, ccbulk::temperature(), k, j, i);
          const Real old_temperature =
              iterate(b, Ionization::conduction_temperature_iterate(), k, j, i);
          const Real scale =
              std::max({std::abs(temperature), std::abs(old_temperature), Real(1.0)});
          update(b, Ionization::delta(), k, j, i) =
              (temperature - old_temperature) / scale;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus MeasureConductionPicardUpdate<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_update);
template TaskStatus MeasureConductionPicardUpdate<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, MeshData<Real> *md_update);

template <TransportSpecies Species>
TaskStatus ApplyConductionPicardDamping(MeshData<Real> *md_base, MeshData<Real> *md,
                                        std::shared_ptr<Real> step) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state =
      riot::MakePack<ccbulk::total_material_energy, ccbulk::electron_internal_energy>(
          md_base);
  auto picard = riot::MakePack<Ionization::conduction_complementary_energy_star,
                               Ionization::conduction_energy_iterate>(md);
  const Real damping = *step;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, picard.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real candidate_energy =
              Species == TransportSpecies::Electron
                  ? state(b, ccbulk::electron_internal_energy(), k, j, i)
                  : state(b, ccbulk::total_material_energy(), k, j, i) -
                        picard(b, Ionization::conduction_complementary_energy_star(), k,
                               j, i);
          const Real iterate_energy =
              picard(b, Ionization::conduction_energy_iterate(), k, j, i);
          const Real damped_energy =
              iterate_energy + damping * (candidate_energy - iterate_energy);
          if constexpr (Species == TransportSpecies::Electron) {
            state(b, ccbulk::electron_internal_energy(), k, j, i) = damped_energy;
          }
          state(b, ccbulk::total_material_energy(), k, j, i) =
              picard(b, Ionization::conduction_complementary_energy_star(), k, j, i) +
              damped_energy;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus ApplyConductionPicardDamping<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, std::shared_ptr<Real> step);
template TaskStatus ApplyConductionPicardDamping<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, std::shared_ptr<Real> step);

template <TransportSpecies Species>
TaskStatus SaveConductionPicardIterate(MeshData<Real> *md_base, MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto state =
      riot::MakePack<ccbulk::electron_temperature, ccbulk::temperature,
                     ccbulk::internal_energy, ccbulk::electron_internal_energy>(md_base);
  auto picard = riot::MakePack<Ionization::conduction_energy_iterate,
                               Ionization::conduction_temperature_iterate>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, picard.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          picard(b, Ionization::conduction_temperature_iterate(), k, j, i) =
              ConductionTemperature<Species>(state, b, k, j, i);
          picard(b, Ionization::conduction_energy_iterate(), k, j, i) =
              ConductionEnergy<Species>(state, b, k, j, i);
        });
      });
  return TaskStatus::complete;
}

template TaskStatus
SaveConductionPicardIterate<TransportSpecies::Electron>(MeshData<Real> *md_base,
                                                        MeshData<Real> *md);
template TaskStatus
SaveConductionPicardIterate<TransportSpecies::Ion>(MeshData<Real> *md_base,
                                                   MeshData<Real> *md);

TaskStatus
PrepareConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> residual_norm,
                            std::shared_ptr<parthenon::AllReduce<Real>> eos_norm,
                            std::shared_ptr<parthenon::AllReduce<Real>> flux_norm,
                            std::shared_ptr<ConductionPicardControl> control,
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
  if (control->iteration == 0) {
    control->pseudo_timestep = pkg->Param<Real>("conduction_pseudo_timestep_initial");
  }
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
    printf("Conduction Picard initial RMS residual = %e EOS = %e flux = %e",
           control->baseline_residual_rms, std::sqrt(eos_norm->val / ncells),
           std::sqrt(flux_norm->val / ncells));
    if (pkg->Param<bool>("conduction_pseudo_transient")) {
      printf(" pseudo-time = %e", control->pseudo_timestep);
    }
    printf("\n");
  }
  return TaskStatus::complete;
}

TaskStatus
SetConductionPositiveStep(std::shared_ptr<parthenon::AllReduce<Real>> positive_step,
                          std::shared_ptr<parthenon::AllReduce<Real>> correction_norm,
                          std::shared_ptr<ConductionPicardControl> control, Mesh *pmesh) {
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
EvaluateConductionLineSearch(std::shared_ptr<parthenon::AllReduce<Real>> merit_norm,
                             std::shared_ptr<parthenon::AllReduce<Real>> physical_norm,
                             std::shared_ptr<parthenon::AllReduce<Real>> eos_norm,
                             std::shared_ptr<parthenon::AllReduce<Real>> flux_norm,
                             std::shared_ptr<ConductionPicardControl> control,
                             Mesh *pmesh) {
  const auto &pkg = pmesh->packages.Get("ionization");
  const std::size_t ncells = pmesh->GetNumberOfMeshBlockCells() * pmesh->nbtotal;
  const Real trial_merit_rms = std::sqrt(merit_norm->val / ncells);
  const Real trial_physical_rms = std::sqrt(physical_norm->val / ncells);
  const Real evaluated_step = control->step;
  control->residual_rms = trial_physical_rms;
  control->retry_line_search = false;

  const bool use_line_search = pkg->Param<bool>("conduction_line_search");
  const Real sufficient_decrease =
      pkg->Param<Real>("conduction_line_search_sufficient_decrease");
  const Real target =
      (1.0 - sufficient_decrease * evaluated_step) * control->baseline_residual_rms;
  const bool acceptable = std::isfinite(trial_merit_rms) &&
                          std::isfinite(trial_physical_rms) &&
                          (!use_line_search || trial_merit_rms <= target);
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
    } else if (!(std::isfinite(trial_merit_rms) &&
                 trial_merit_rms < control->baseline_residual_rms)) {
      control->line_search_failed = true;
    }
  }

  if (pkg->Param<bool>("conduction_print_nonlinear") &&
      parthenon::Globals::my_rank == 0) {
    printf("Conduction Picard line search step = %e RMS residual = %e EOS = %e flux = %e",
           evaluated_step, trial_physical_rms, std::sqrt(eos_norm->val / ncells),
           std::sqrt(flux_norm->val / ncells));
    if (pkg->Param<bool>("conduction_pseudo_transient")) {
      printf(" pseudo-merit = %e", trial_merit_rms);
    }
    printf("%s\n", control->retry_line_search
                       ? " (retry)"
                       : (control->line_search_failed ? " (failed)" : ""));
  }
  return TaskStatus::complete;
}

TaskStatus
ConductionLineSearchCompletion(std::shared_ptr<ConductionPicardControl> control) {
  return control->retry_line_search ? TaskStatus::iterate : TaskStatus::complete;
}

TaskStatus
ConductionPicardIterationCompletion(std::shared_ptr<ConductionPicardControl> control,
                                    Mesh *pmesh, const int partition) {
  const auto &pkg = pmesh->packages.Get("ionization");
  const Real tolerance = pkg->Param<Real>("conduction_nonlinear_tolerance");
  const bool converged =
      std::isfinite(control->residual_rms) && control->residual_rms < tolerance;
  if (partition == 0) {
    ++control->iteration;
    control->converged = converged;
    if (pkg->Param<bool>("conduction_pseudo_transient") && !converged &&
        !control->line_search_failed && std::isfinite(control->residual_rms) &&
        control->residual_rms > 0.0) {
      control->pseudo_timestep =
          std::min(pkg->Param<Real>("conduction_pseudo_timestep_max"),
                   pkg->Param<Real>("conduction_pseudo_timestep_growth") *
                       control->pseudo_timestep);
    }
  }
  return converged || control->line_search_failed ? TaskStatus::complete
                                                  : TaskStatus::iterate;
}

TaskStatus
RequireConductionPicardConvergence(std::shared_ptr<ConductionPicardControl> control,
                                   Mesh *pmesh) {
  control->convergence_checked = true;
  if (!control->converged) {
    std::stringstream msg;
    msg << "Conduction Picard iteration failed to converge after " << control->iteration
        << " iterations: RMS nonlinear residual = " << control->residual_rms;
    if (control->line_search_failed) {
      msg << " (no acceptable nonlinear trial was found)";
    }
    msg << ". The conduction step will be retried with substeps if configured.";
    if (parthenon::Globals::my_rank == 0) PARTHENON_WARN(msg.str());
  }
  return control->converged ? TaskStatus::complete : TaskStatus::fail;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Ionization::FinalizeConductionTimestepCriterion
//! \brief Base the next conduction timestep on the full converged Picard update.
template <TransportSpecies Species>
TaskStatus FinalizeConductionTimestepCriterion(MeshData<Real> *md_base,
                                               MeshData<Real> *md, const Real dt,
                                               const bool accumulate) {
  if constexpr (Species == TransportSpecies::Ion) return TaskStatus::complete;

  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  const auto &options = md_base->GetParentPointer()->packages.Get("ionization");
  const Real temperature_floor = options->Param<Real>("T_scale_floor");
  const Real fractional_scale = options->Param<Real>("fractional_change_scale");
  auto state =
      riot::MakePack<ccbulk::electron_temperature, Ionization::temp_tstep_criterion>(
          md_base);
  auto star = riot::MakePack<Ionization::conduction_temperature_star>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, state.GetNBlocks(), md_base, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real temperature = state(b, ccbulk::electron_temperature(), k, j, i);
          const Real old_temperature =
              star(b, Ionization::conduction_temperature_star(), k, j, i);
          const Real scale = std::max(temperature, old_temperature);
          const Real change = scale > temperature_floor
                                  ? std::abs(temperature - old_temperature) /
                                        ((scale + temperature_floor) * fractional_scale)
                                  : 0.0;
          const Real criterion = std::min(change, 2.0) / dt;
          Real &stored_criterion = state(b, Ionization::temp_tstep_criterion(), k, j, i);
          stored_criterion =
              accumulate ? std::max(stored_criterion, criterion) : criterion;
        });
      });
  return TaskStatus::complete;
}

template TaskStatus FinalizeConductionTimestepCriterion<TransportSpecies::Electron>(
    MeshData<Real> *md_base, MeshData<Real> *md, const Real dt, const bool accumulate);
template TaskStatus FinalizeConductionTimestepCriterion<TransportSpecies::Ion>(
    MeshData<Real> *md_base, MeshData<Real> *md, const Real dt, const bool accumulate);

// Plasma viscosity calculation
// See Arnault (2013), High Energy Density Physics
// Volume 9, Issue 4, December 2013, Pages 711-721
// and
// E. L. Vold, R. M. Rauenzahn, C. H. Aldrich, K. Molvig, A. N. Simakov, and B.
// M. Haines. Plasma transport in an Eulerian AMR code. Physics of Plasmas,
// 24(4):042702, April 2017. ISSN 1070-664X. doi: 10.1063/1.4979171. URL
// https://doi.org/10.1063/1.4979171.
void CalculatePlasmaViscosity(MeshData<Real> *md) {
  using parthenon::ScratchPad1D;
  using namespace CouplingModelConstants;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const Real ion_shear_viscosity = options->Param<Real>("ion_shear_viscosity");
  const Real ion_bulk_viscosity = options->Param<Real>("ion_bulk_viscosity");
  const std::string ion_viscosity_model =
      options->Param<std::string>("ion_viscosity_model");
  const PlasmaViscosityModel viscosity_model =
      PlasmaViscosityEnumFromString(ion_viscosity_model);
  const Real zbar_floor = options->Param<Real>("zbar_floor");
  const Real ion_number_density_floor = options->Param<Real>("ion_number_density_floor");

  auto v =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                     ccbulk::electron_temperature, ccbulk::temperature,
                     cm::ionization_zbar, ccmat::volume_fraction,
                     ccbulk::electron_number_density, ccbulk::ion_shear_viscosity>(md);
  const int nblocks = v.GetNBlocks();

  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const int max_array_size = materials->Param<int>("max_array_size");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  using lt = RiotUtils::LoopType<>;
  const int nhalo = 1;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, nhalo, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(1);

  const Real alpha_ij = 1.0;  // viscosity transport coefficients
  const Real R_alpha = 0.965; // Arnault's relaxation correction factors

  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto nui = RiotLoop::GetPerPointScratch<Real>(idx_range);
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        // zero out eta
        RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
          v(b, ccbulk::ion_shear_viscosity(), k, j, i) = 0.0;
        });
        idx_range.TeamBarrier();

        if (viscosity_model == PlasmaViscosityModel::FokkerPlanckLandau) {
          for (int m1 = 0; m1 < nmat; ++m1) {
            // zero out nui
            RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
              nui(k, j, i) = 0.0;
            });
            idx_range.TeamBarrier();

            // species 1 mass
            const Real mu_m1 = ion_eos(eos_map[m1]).MeanAtomicMass();
            const Real mi1 = CouplingModelConstants::amu * mu_m1;

            // here we calculate nui = sum_j(alpha_ij^V * nu_ij)
            for (int m2 = 0; m2 < nmat; ++m2) {

              // species 2 mass
              const Real mu_m2 = ion_eos(eos_map[m2]).MeanAtomicMass();
              const Real mi2 = CouplingModelConstants::amu * mu_m2;

              RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
                // species 1
                const Real rhom1 = v(b, ccmat::rho(m1), k, j, i);
                const Real fvm1 = v(b, ccmat::volume_fraction(m1), k, j, i);
                const Real zbarm1 = v(b, cm::ionization_zbar(m1), k, j, i);

                // species 2
                const Real rhom2 = v(b, ccmat::rho(m2), k, j, i);
                const Real fvm2 = v(b, ccmat::volume_fraction(m2), k, j, i);
                const Real zbarm2 = v(b, cm::ionization_zbar(m2), k, j, i);

                // bulk
                const Real tele = v(b, ccbulk::electron_temperature(), k, j, i);
                const Real tion = v(b, ccbulk::temperature(), k, j, i);
                const Real ccbulk_ne = v(b, ccbulk::electron_number_density(), k, j, i);

                const Real ni1 = rhom1 / mi1;
                const Real ni2 = rhom2 / mi2;
                const Real nu12 = IonIonMomentumExchangeRate(
                    tele, tion, ccbulk_ne, ni1, ni2, mi1, mi2, zbarm1, zbarm2, zbar_floor,
                    ion_number_density_floor);
                nui(k, j, i) += nu12;
              }); // inner
              idx_range.TeamBarrier();
            } // nmat2

            RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
              const Real rhom1 = v(b, ccmat::rho(m1), k, j, i);
              const Real ni1 = rhom1 / mi1;
              const Real tion = v(b, ccbulk::temperature(), k, j, i);
              v(b, ccbulk::ion_shear_viscosity(), k, j, i) +=
                  alpha_ij * ni1 * kberg * tion / (nui(k, j, i) + 1e-100);
            }); // inner
          } // nmat1
        } else { // constant viscosity
          RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
            v(b, ccbulk::ion_shear_viscosity(), k, j, i) = ion_shear_viscosity;
          });
        } // viscosity model
      }); // outer
} // CalculatePlasmaViscosity

//----------------------------------------------------------------------------------------
//! \fn  Real Ionization::EstimateTimestepMesh
//! \brief Calculates the numerical timestep associated with electron thermal conduction
Real EstimateTimestepMesh(MeshData<Real> *md) {
  using parthenon::MakePackDescriptor;
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto pm = md->GetParentPointer();
  auto &hydro_pkg = pm->packages.Get("hydro");
  auto &hydro_params = hydro_pkg->AllParams();
  auto &ionization_pkg = pm->packages.Get("ionization");
  auto &ionization_params = ionization_pkg->AllParams();

  const bool plasma_viscosity = ionization_params.Get<bool>("plasma_viscosity");
  const bool electron_thermal_conduction =
      ionization_params.Get<bool>("electron_thermal_conduction");

  Real dt_conduction = 1e20;
  Real dt_viscosity = 1e20;
  const auto timestep_control = ionization_params.Get<std::string>("timestep_control");

  auto v = riot::MakePack<Ionization::Dcell, Ionization::temp_tstep_criterion,
                          ccbulk::rho, ccbulk::ion_shear_viscosity>(md);
  const int ndim = pm->ndim;

  const auto &cfl = hydro_params.Get<Real>("cfl");

  //===========================
  // conduction time step limit
  //===========================

  if (electron_thermal_conduction) {
    if (timestep_control == "explicit") {
      // SWJ: not sure why dt is included in the diffusion coefficient, but pass dt
      // = 1
      CalculateElectronThermalDiffusionCoefficient(md, md, 1.0);

      using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
      auto idx_space = rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
                                         parthenon::TopologicalElement::CC);
      const Real min_dt = RiotLoop::outer_reduce(
          idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
            auto pv = RiotLoop::make_pack_view(idx_range, v);
            auto &coords = v.GetCoordinates(b);
            RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &ldt) {
              const auto [k, j, i] = idx_range.GetKJI(idx);
              const Real d_cell = pv(Ionization::Dcell(), idx);
              for (int d = 0; d < ndim; d++) {
                const Real dx = coords.Dxc(d + 1, k, j, i);
                ldt = std::min(ldt, 0.5 * dx * dx / (2.0 * d_cell));
              }
            });
          });
      const auto &cfl = hydro_params.Get<Real>("cfl");
      dt_conduction = cfl * min_dt;
    } else if (timestep_control == "relative") {
      auto *dt = ionization_pkg->MutableParam<Real>("dt");
      if (*dt < 0.0) {
        dt_conduction = 1.e12;
      } else {
        using rt = RiotUtils::ReductionType<Kokkos::Max<Real>>;
        auto idx_space = rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
                                           parthenon::TopologicalElement::CC);
        const Real max_delta = RiotLoop::outer_reduce(
            idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
              auto pv = RiotLoop::make_pack_view(idx_range, v);
              RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &mdt) {
                mdt = std::max(mdt, std::abs(pv(temp_tstep_criterion(), idx)));
              });
            });
        dt_conduction = 1.0 / max_delta;
      }
    }
  }

  //===========================
  // viscosity time step limit
  //===========================

  if (plasma_viscosity) {
    using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
    auto idx_space = rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
                                       parthenon::TopologicalElement::CC);
    const Real min_dt = RiotLoop::outer_reduce(
        idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
          auto pv = RiotLoop::make_pack_view(idx_range, v);
          auto &coords = v.GetCoordinates(b);
          RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &ldt) {
            const auto [k, j, i] = idx_range.GetKJI(idx);
            const Real rho = pv(ccbulk::rho(), k, j, i);
            const Real eta = pv(ccbulk::ion_shear_viscosity(), k, j, i);
            for (int d = 0; d < ndim; d++) {
              const Real dx = coords.Dxc(d + 1, k, j, i);
              ldt = std::min(ldt, rho * dx * dx / (eta + 1e-15));
            }
          });
        });
    const auto &cfl = hydro_params.Get<Real>("cfl");
    dt_viscosity = 0.5 * cfl * min_dt;
  }

  return std::min(dt_conduction, dt_viscosity);
}

// Compute fluxes to momentum and energy from plasma viscosity
TaskStatus ComputePlasmaViscousFluxes(MeshData<Real> *md) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();

  auto &ionization_pkg = pm->packages.Get("ionization");
  auto &ionization_params = ionization_pkg->AllParams();

  const bool plasma_viscosity = ionization_params.Get<bool>("plasma_viscosity");
  if (!plasma_viscosity) return TaskStatus::complete;

  // Pack up fields
  std::set<parthenon::PDOpt> opts = {parthenon::PDOpt::WithFluxes};
  auto vb = riot::MakePack<ccbulk::momentum, ccbulk::total_material_energy,
                           ccbulk::face_velocity, ccbulk::strain_rate,
                           ccbulk::ion_shear_viscosity>(md, std::vector<int>{}, opts);

  // don't launch kernel if there are no blocks
  const int nblocks = vb.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  const Real bulk_viscosity = ionization_params.Get<Real>("ion_bulk_viscosity");

  // Calculate the strain rate tensor.
  Hydro::CalculateStrainRate(md, vb);

  const int ndim = pm->ndim;

  using lt = RiotUtils::LoopType<>;
  const int nhalo = 1;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, nhalo, nblocks, md,
                                     parthenon::TopologicalElement::CC);

  // TODO(@SWJ): This currently only works for planar geometries
  // X1 fluxes
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pvb = RiotLoop::make_pack_view(idx_range, vb);
        RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
          Real &eta = pvb(ccbulk::ion_shear_viscosity(), k, j, i);
          Real &etam = pvb(ccbulk::ion_shear_viscosity(), k, j, i - 1);

          Real &vxx = pvb(ccbulk::face_velocity(0), k, j, i);
          Real &vyx = pvb(ccbulk::face_velocity(1), k, j, i);
          Real &vzx = pvb(ccbulk::face_velocity(2), k, j, i);

          Real &exx = pvb(ccbulk::strain_rate(0), k, j, i);
          Real &exxm = pvb(ccbulk::strain_rate(0), k, j, i - 1);
          Real &exy = pvb(ccbulk::strain_rate(1), k, j, i);
          Real &exym = pvb(ccbulk::strain_rate(1), k, j, i - 1);
          Real &exz = pvb(ccbulk::strain_rate(2), k, j, i);
          Real &exzm = pvb(ccbulk::strain_rate(2), k, j, i - 1);
          Real &eyy = pvb(ccbulk::strain_rate(3), k, j, i);
          Real &eyym = pvb(ccbulk::strain_rate(3), k, j, i - 1);
          Real &eyz = pvb(ccbulk::strain_rate(4), k, j, i);
          Real &ezz = pvb(ccbulk::strain_rate(5), k, j, i);
          Real &ezzm = pvb(ccbulk::strain_rate(5), k, j, i - 1);

          // these should use Riot::MakeFluxPack objects
          Real &fmomxx = vb.flux(b, X1DIR, ccbulk::momentum(0), k, j, i);
          Real &fmomyx = vb.flux(b, X1DIR, ccbulk::momentum(1), k, j, i);
          Real &fmomzx = vb.flux(b, X1DIR, ccbulk::momentum(2), k, j, i);
          Real &fEx = vb.flux(b, X1DIR, ccbulk::total_material_energy(), k, j, i);

          // stress tensor components (assuming no bulk viscosity)
          const Real sxx = 2.0 * eta * exx;
          const Real sxxm = 2.0 * etam * exxm;
          const Real syx = 2.0 * eta * exy;
          const Real syxm = 2.0 * etam * exym;
          const Real szx = 2.0 * eta * exz;
          const Real szxm = 2.0 * etam * exzm;
          // add the viscous fluxes
          // momentum
          fmomxx -= 0.5 * (sxx + sxxm);
          fmomyx -= 0.5 * (syx + syxm);
          fmomzx -= 0.5 * (szx + szxm);
          // total energy
          fEx -= 0.5 * (sxx + sxxm) * vxx + 0.5 * (syx + syxm) * vyx +
                 0.5 * (szx + szxm) * vzx;
        }); // inner
      });   // outer X1 fluxes

  if (ndim > 1) {
    // X2 fluxes
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto pvb = RiotLoop::make_pack_view(idx_range, vb);
          RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
            Real &eta = pvb(ccbulk::ion_shear_viscosity(), k, j, i);
            Real &etam = pvb(ccbulk::ion_shear_viscosity(), k, j - 1, i);

            Real &vxy = pvb(ccbulk::face_velocity(3), k, j, i);
            Real &vyy = pvb(ccbulk::face_velocity(4), k, j, i);
            Real &vzy = pvb(ccbulk::face_velocity(5), k, j, i);

            Real &exx = pvb(ccbulk::strain_rate(0), k, j, i);
            Real &exxm = pvb(ccbulk::strain_rate(0), k, j - 1, i);
            Real &exy = pvb(ccbulk::strain_rate(1), k, j, i);
            Real &exym = pvb(ccbulk::strain_rate(1), k, j - 1, i);
            Real &exz = pvb(ccbulk::strain_rate(2), k, j, i);
            Real &exzm = pvb(ccbulk::strain_rate(2), k, j - 1, i);
            Real &eyy = pvb(ccbulk::strain_rate(3), k, j, i);
            Real &eyym = pvb(ccbulk::strain_rate(3), k, j - 1, i);
            Real &eyz = pvb(ccbulk::strain_rate(4), k, j, i);
            Real &eyzm = pvb(ccbulk::strain_rate(4), k, j - 1, i);
            Real &ezz = pvb(ccbulk::strain_rate(5), k, j, i);
            Real &ezzm = pvb(ccbulk::strain_rate(5), k, j - 1, i);

            // these should use Riot::MakeFluxPack objects
            Real &fmomxy = vb.flux(b, X2DIR, ccbulk::momentum(0), k, j, i);
            Real &fmomyy = vb.flux(b, X2DIR, ccbulk::momentum(1), k, j, i);
            Real &fmomzy = vb.flux(b, X2DIR, ccbulk::momentum(2), k, j, i);
            Real &fEy = vb.flux(b, X2DIR, ccbulk::total_material_energy(), k, j, i);

            // stress tensor components (assuming no bulk viscosity)
            const Real syy = 2.0 * eta * eyy;
            const Real syym = 2.0 * etam * eyym;
            const Real sxy = 2.0 * eta * exy;
            const Real sxym = 2.0 * etam * exym;
            const Real szy = 2.0 * eta * eyz;
            const Real szym = 2.0 * etam * eyzm;
            // add the viscous fluxes
            // momentum
            fmomxy -= 0.5 * (sxy + sxym);
            fmomyy -= 0.5 * (syy + syym);
            fmomzy -= 0.5 * (szy + szym);
            // total energy
            fEy -= 0.5 * (sxy + sxym) * vxy + 0.5 * (syy + syym) * vyy +
                   0.5 * (szy + szym) * vzy;
          }); // inner
        });   // Outer X2 fluxes
  } // if (ndim > 1)

  if (ndim > 2) {
    // X3 fluxes
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto pvb = RiotLoop::make_pack_view(idx_range, vb);
          RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
            Real &eta = pvb(ccbulk::ion_shear_viscosity(), k, j, i);
            Real &etam = pvb(ccbulk::ion_shear_viscosity(), k - 1, j, i);

            Real &vxz = pvb(ccbulk::face_velocity(6), k, j, i);
            Real &vyz = pvb(ccbulk::face_velocity(7), k, j, i);
            Real &vzz = pvb(ccbulk::face_velocity(8), k, j, i);

            Real &exx = pvb(ccbulk::strain_rate(0), k, j, i);
            Real &exxm = pvb(ccbulk::strain_rate(0), k - 1, j, i);
            Real &exy = pvb(ccbulk::strain_rate(1), k, j, i);
            Real &exym = pvb(ccbulk::strain_rate(1), k - 1, j, i);
            Real &exz = pvb(ccbulk::strain_rate(2), k, j, i);
            Real &exzm = pvb(ccbulk::strain_rate(2), k - 1, j, i);
            Real &eyy = pvb(ccbulk::strain_rate(3), k, j, i);
            Real &eyym = pvb(ccbulk::strain_rate(3), k - 1, j, i);
            Real &eyz = pvb(ccbulk::strain_rate(4), k, j, i);
            Real &eyzm = pvb(ccbulk::strain_rate(4), k - 1, j, i);
            Real &ezz = pvb(ccbulk::strain_rate(5), k, j, i);
            Real &ezzm = pvb(ccbulk::strain_rate(5), k - 1, j, i);

            // these should use Riot::MakeFluxPack objects
            Real &fmomxz = vb.flux(b, X3DIR, ccbulk::momentum(0), k, j, i);
            Real &fmomyz = vb.flux(b, X3DIR, ccbulk::momentum(1), k, j, i);
            Real &fmomzz = vb.flux(b, X3DIR, ccbulk::momentum(2), k, j, i);
            Real &fEz = vb.flux(b, X3DIR, ccbulk::total_material_energy(), k, j, i);

            // stress tensor components (assuming no bulk viscosity)
            const Real szz = 2.0 * eta * ezz;
            const Real szzm = 2.0 * etam * ezzm;
            const Real sxz = 2.0 * eta * exz;
            const Real sxzm = 2.0 * etam * exzm;
            const Real syz = 2.0 * eta * eyz;
            const Real syzm = 2.0 * etam * eyzm;
            // add the viscous fluxes
            // momentum
            fmomxz -= 0.5 * (sxz + sxzm);
            fmomyz -= 0.5 * (syz + syzm);
            fmomzz -= 0.5 * (szz + szzm);
            // total energy
            fEz -= 0.5 * (sxz + sxzm) * vxz + 0.5 * (syz + syzm) * vyz +
                   0.5 * (szz + szzm) * vzz;
          }); // inner
        });   // outer X3 fluxes
  } // if (ndim > 2)

  return TaskStatus::complete;
} // ComputeViscousFluxes

//----------------------------------------------------------------------------------------
//! \fn  ElectronThermalConductivityModel
//! Ionization::ElectronConductivityModelEnumFromString
//! \brief
ElectronThermalConductivityModel
ElectronConductivityModelEnumFromString(const std::string &model) {
  if (model == "constant") {
    return ElectronThermalConductivityModel::Constant;
  } else if (model == "spitzer_volume_average_arithmetic") {
    return ElectronThermalConductivityModel::SpitzerVolumeAverageArithmetic;
  } else if (model == "spitzer_volume_average_harmonic") {
    return ElectronThermalConductivityModel::SpitzerVolumeAverageHarmonic;
  } else if (model == "spitzer_electron_number_density_average") {
    return ElectronThermalConductivityModel::SpitzerElectronNumberDensityAverage;
  } else {
    PARTHENON_FAIL("Invalid choice for ionization/electron_conductivity_model");
  }
}

//----------------------------------------------------------------------------------------
//! \fn  IonThermalConductivityModel Ionization::IonConductivityModelEnumFromString
//! \brief
IonThermalConductivityModel IonConductivityModelEnumFromString(const std::string &model) {
  if (model == "constant") {
    return IonThermalConductivityModel::Constant;
  } else if (model == "braginskii") {
    return IonThermalConductivityModel::Braginskii;
  } else {
    PARTHENON_FAIL("Invalid choice for ionization/ion_conductivity_model");
  }
}

//----------------------------------------------------------------------------------------
//! \fn  CoulombLogarithmKind Ionization::ParseCoulombLogarithmKind
//! \brief
CoulombLogarithmKind ParseCoulombLogarithmKind(std::string coulomb_logarithm) {
  if (coulomb_logarithm == "lee_moore") {
    return CoulombLogarithmKind::LeeMoore;
  } else if (coulomb_logarithm == "basic") {
    return CoulombLogarithmKind::Basic;
  } else if (coulomb_logarithm == "bps") {
    return CoulombLogarithmKind::BPS;
  } else {
    // Brysk as default since it is the most tested.
    return CoulombLogarithmKind::Brysk;
  }
} // ParseCoulombLogarithmKind

PlasmaViscosityModel PlasmaViscosityEnumFromString(const std::string &model) {
  if (model == "constant") {
    return PlasmaViscosityModel::Constant;
  } else if (model == "fokker_planck_landau") {
    return PlasmaViscosityModel::FokkerPlanckLandau;
  } else {
    PARTHENON_FAIL("Invalid choice for ionization/plasma_viscosity_model");
  }
}

} // namespace Ionization
