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
#include "ionization/conduction_solver.hpp"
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
  // Failed electron-temperature root finds, counted on the device and reported once per
  // timestep by EstimateTimestepMesh.
  physics->AddParam("electron_temperature_root_failures",
                    RootFailureCounter("electron_temperature_root_failures"));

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
  physics->AddParam("electron_conductivity_model_type",
                    ElectronConductivityModelEnumFromString(electron_conductivity_model));
  const std::string coulomb_logarithm =
      pin->GetOrAddString("ionization", "coulomb_logarithm", "brysk",
                          std::vector<std::string>{"basic", "brysk", "lee_moore", "bps"},
                          "Model to use for Coulomb logarithm");
  physics->AddParam("coulomb_logarithm", coulomb_logarithm);
  physics->AddParam("coulomb_logarithm_kind",
                    ParseCoulombLogarithmKind(coulomb_logarithm));
  const Real electron_conductivity =
      pin->GetOrAddReal("ionization", "electron_conductivity", 0e0,
                        "Electron thermal conductivity if constant model is selected");
  physics->AddParam("electron_conductivity", electron_conductivity);
  const bool electron_flux_limiter = pin->GetOrAddBoolean(
      "ionization", "electron_flux_limiter", false,
      "Limit the electron heat flux (harmonically) to electron_flux_limit_fraction times "
      "the free-streaming flux n_e k T_e (k T_e / m_e)^(1/2), with the limiter evaluated "
      "at the start-of-step temperature of each conduction solve");
  const Real electron_flux_limit_fraction = pin->GetOrAddReal(
      "ionization", "electron_flux_limit_fraction", 0.06,
      "Flux limiter f: fraction of the free-streaming electron heat flux "
      "the conductive flux may reach");
  PARTHENON_REQUIRE(electron_flux_limit_fraction > 0.0,
                    "electron_flux_limit_fraction must be positive");
  physics->AddParam("electron_flux_limiter", electron_flux_limiter);
  physics->AddParam("electron_flux_limit_fraction", electron_flux_limit_fraction);
  // Set while the residual at the start-of-step temperature is evaluated, so that the
  // face-coefficient kernel (re)computes flux_limiter_factor then.
  physics->AddParam<bool>("conduction_update_flux_limiter", false,
                          parthenon::Params::Mutability::Mutable);

  // timestep control. options:
  // explicit: explicit diffusion stability limit dt ~ dx^2 / chi, chi = k_e / (rho c_v,e)
  // relative: limit relative change in electron temperature
  std::string timestep_control =
      pin->GetOrAddString("ionization", "timestep_control", "relative",
                          std::vector<std::string>{"explicit", "relative"},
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
  physics->AddParam("ion_conductivity_model_type",
                    IonConductivityModelEnumFromString(ion_conductivity_model));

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
      "Maximum number of Newton iterations for nonlinear conduction");
  const Real conduction_nonlinear_tolerance =
      pin->GetOrAddReal("ionization", "conduction_nonlinear_tolerance", 1.e-6,
                        "RMS relative residual tolerance for nonlinear conduction");
  const bool conduction_linear_forcing = pin->GetOrAddBoolean(
      "ionization", "conduction_linear_forcing", true,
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
                           "Apply conservative backtracking to Newton updates");
  const int conduction_line_search_max_backtracks =
      pin->GetOrAddInteger("ionization", "conduction_line_search_max_backtracks", 30,
                           "Maximum number of Newton backtracking reductions");
  const Real conduction_line_search_contraction =
      pin->GetOrAddReal("ionization", "conduction_line_search_contraction", 0.5,
                        "Newton backtracking step contraction factor");
  const Real conduction_line_search_sufficient_decrease =
      pin->GetOrAddReal("ionization", "conduction_line_search_sufficient_decrease", 1.e-4,
                        "Required fractional decrease in the nonlinear residual");
  const Real conduction_line_search_min_step =
      pin->GetOrAddReal("ionization", "conduction_line_search_min_step", 1.0 / 64.0,
                        "Minimum conservative Newton damping step");
#ifndef NDEBUG
  const bool conduction_check_jacobian = pin->GetOrAddBoolean(
      "ionization", "conduction_check_jacobian", false,
      "(debug builds) Compare the analytic conduction Jacobian with a finite-difference "
      "directional derivative of the residual at the start of every solve");
  physics->AddParam("conduction_check_jacobian", conduction_check_jacobian);
#endif
  const int conduction_retry_substep_divisor = pin->GetOrAddInteger(
      "ionization", "conduction_retry_substep_divisor", 2,
      "Number of equal conduction substeps used after a failed nonlinear solve");
  const int conduction_retry_max_depth = pin->GetOrAddInteger(
      "ionization", "conduction_retry_max_depth", 4,
      "Maximum recursive depth for retrying failed conduction solves");
  PARTHENON_REQUIRE(conduction_nonlinear_max_iterations > 0,
                    "Conduction Newton maximum iterations must be positive");
  PARTHENON_REQUIRE(conduction_nonlinear_tolerance > 0.0,
                    "Conduction Newton tolerance must be positive");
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
  const std::string conduction_base_container = "conduction_base";
  const std::string conduction_u_container = "conduction_u";
  const std::string conduction_rhs_container = "conduction_rhs";

  // The conduction solver, its reductions and its fields exist only if conduction of
  // some species is enabled (fields specific to one species or option only if that is).
  const bool thermal_conduction = electron_thermal_conduction || ion_thermal_conduction;
  if (thermal_conduction) {
    // One BiCGSTAB solver (multigrid preconditioned) for all Newton linear solves of both
    // species. Its tolerances come from <ionization/linear_solver_params>; with
    // conduction_linear_forcing the relative tolerance is reset every Newton iteration.
    // initial_guess_is_zero is left false, so each solve starts from the previous
    // correction left in the conduction_u container.
    auto bicg_solver = std::make_shared<solver_t>(
        conduction_base_container, conduction_u_container, conduction_rhs_container, pin,
        "ionization/linear_solver_params");
    physics->AddParam<>("MGBiCGSTABsolver", bicg_solver);
    physics->AddParam<>("conduction_reductions",
                        std::make_shared<ConductionReductions>());
  }

  // Store the previous timestep, since for 'relative' timestep control,
  // the updated timestep change is based on the size of the previous timestep.
  Real dt = -1.0;
  physics->AddParam<>("dt", dt, parthenon::Params::Mutability::Mutable);

  static const parthenon::MetadataFlag OperatorSplit =
      Metadata::GetOrAddFlag(riot::metadata::OperatorSplit);

  if (thermal_conduction) {
    auto m_delta = Metadata({Metadata::Cell, Metadata::Derived, Metadata::FillGhost,
                             Metadata::WithFluxes, Metadata::GMGRestrict,
                             Metadata::GMGProlongate, OperatorSplit});
    // The Newton correction is prolongated like the conduction temperature (unlimited
    // linear), so that the linearized operator is the exact derivative of the residual at
    // refinement boundaries (see LinearizedDiffusionEquation::Ax).
    m_delta.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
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
    // Electron flux-limiter factor 1 / (1 + s) of every face, evaluated at the
    // start-of-step temperature of each conduction solve and held fixed during it.
    if (electron_thermal_conduction && electron_flux_limiter) {
      physics->AddField<flux_limiter_factor>(
          Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Face,
                    Metadata::CellMemAligned, OperatorSplit}));
    }

    auto m_c = Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Cell,
                         Metadata::GMGRestrict, OperatorSplit});
    m_c.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
    physics->AddField<diag_loc>(m_c);
  }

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
  // Its ghost values matter only for the conduction solve (FillDerived recomputes them
  // from the energies otherwise), where they define the coarse/fine face gradient:
  // unlimited linear prolongation keeps that flux second-order accurate and the residual
  // differentiable, unlike the default minmod-limited prolongation.
  if (electron_thermal_conduction) {
    m.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
  }
  physics->AddField<ccbulk::electron_temperature>(m);

  // Work copy of the ion temperature that ion conduction is solved for, with the same
  // prolongation as the Newton correction (see ConductionTemperatureVar). It is only
  // exchanged by the conduction solve (OperatorSplit), not by hydro.
  if (ion_thermal_conduction) {
    auto m_ion_conduction =
        Metadata({Metadata::Cell, Metadata::Intensive, Metadata::Derived,
                  Metadata::OneCopy, Metadata::FillGhost, OperatorSplit});
    m_ion_conduction.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
    physics->AddField<ion_conduction_temperature>(m_ion_conduction);
  }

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

  // timestep control (electron conduction only)
  if (electron_thermal_conduction) physics->AddField<temp_tstep_criterion>(m);
  // conduction solver state, only needed by the operator-split conduction step
  if (thermal_conduction) {
    auto m_conduction =
        Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy, OperatorSplit});
    physics->AddField<conduction_temperature_star>(m_conduction);
    physics->AddField<conduction_temperature_iterate>(m_conduction);
    physics->AddField<conduction_nonlinear_residual>(m_conduction);
  }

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
    RiotUtils::AddOperatorSplitFinalizeTasks(tl, couple, mdpart);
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

  // pull out material eos
  auto &materials = pm->packages.Get("materials");
  const auto &eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  // pack up vars we need
  auto v =
      riot::MakePack<ccmat::rho, ccbulk::electron_number_density, ccbulk::ionization_zbar,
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
          auto ccmat_rho = RiotLoop::make_var_view(idx_range, v, ccmat::rho(m));
          auto cm_zbar = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          auto ccmat_zbar =
              RiotLoop::make_var_view(idx_range, v, ccmat::ionization_zbar(m));
          auto &eosm = eos(eos_map[m]);
          const Real anuc = eosm.MeanAtomicMass();
          const Real one_over_mnuc = 1.0 / (anuc * unit_system::amu);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            // ComputeElectronTemperature (PostCommsFillDerived, which runs before this
            // over the same cells) has stored the ionization state at the electron
            // temperature it just set.
            const Real zbar = cm_zbar(kji);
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

//----------------------------------------------------------------------------------------
//! \fn  Real Ionization::EstimateTimestepMesh
//! \brief Timestep limits from electron thermal conduction and plasma viscosity.
//!
//! Also reports (once per timestep, per rank) any electron-temperature root finds that
//! failed since the previous call and fell back to the ion temperature.
Real EstimateTimestepMesh(MeshData<Real> *md) {
  using parthenon::MakePackDescriptor;
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto pm = md->GetParentPointer();
  auto &hydro_pkg = pm->packages.Get("hydro");
  auto &hydro_params = hydro_pkg->AllParams();
  auto &ionization_pkg = pm->packages.Get("ionization");
  auto &ionization_params = ionization_pkg->AllParams();

  {
    const auto &root_failures =
        ionization_params.Get<RootFailureCounter>("electron_temperature_root_failures");
    int failures = 0;
    Kokkos::deep_copy(failures, root_failures);
    if (failures > 0) {
      Kokkos::deep_copy(root_failures, 0);
      std::stringstream msg;
      msg << failures << " electron temperature root find(s) failed on rank "
          << parthenon::Globals::my_rank
          << " since the last timestep estimate. Those cells fell back to the ion "
             "temperature, leaving the electron internal energy inconsistent with it.";
      PARTHENON_WARN(msg.str());
    }
  }

  const bool plasma_viscosity = ionization_params.Get<bool>("plasma_viscosity");
  const bool electron_thermal_conduction =
      ionization_params.Get<bool>("electron_thermal_conduction");

  Real dt_conduction = 1e20;
  Real dt_viscosity = 1e20;
  const auto timestep_control = ionization_params.Get<std::string>("timestep_control");

  auto v = riot::MakePack<Ionization::Dcell, Ionization::diag_loc,
                          Ionization::temp_tstep_criterion, ccbulk::rho,
                          ccbulk::ion_shear_viscosity>(md);
  const int ndim = pm->ndim;

  const auto &cfl = hydro_params.Get<Real>("cfl");

  //===========================
  // conduction time step limit
  //===========================

  if (electron_thermal_conduction) {
    if (timestep_control == "explicit") {
      // Stability limit of explicit diffusion, dt <= 1 / (2 chi sum_d 1/dx_d^2), with the
      // electron thermal diffusivity chi = k_e / (rho c_v,e). The coefficient carries the
      // factor dt (it multiplies the conductivity in the implicit solve), so dt = 1 gives
      // Dcell = k_e; diag_loc holds rho c_v,e.
      CalculateElectronCellDiffusionCoefficient(md, 1.0);

      using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
      auto idx_space = rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
                                         parthenon::TopologicalElement::CC);
      const Real min_dt = RiotLoop::outer_reduce(
          idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
            auto pv = RiotLoop::make_pack_view(idx_range, v);
            auto &coords = v.GetCoordinates(b);
            RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &ldt) {
              const auto [k, j, i] = idx_range.GetKJI(idx);
              const Real heat_capacity = pv(Ionization::diag_loc(), idx);
              if (!(heat_capacity > 0.0)) return; // no electrons to conduct
              const Real diffusivity = pv(Ionization::Dcell(), idx) / heat_capacity;
              Real inverse_dx2 = 0.0;
              for (int d = 0; d < ndim; d++) {
                const Real dx = coords.Dxc(d + 1, k, j, i);
                inverse_dx2 += 1.0 / (dx * dx);
              }
              ldt = std::min(ldt, 0.5 / (diffusivity * inverse_dx2));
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
