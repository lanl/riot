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
#include <string>
#include <vector>

#include <parthenon/package.hpp>

#include "closure/closure.hpp"
#include "closure/relaxation.hpp"
#include "materials/materials.hpp"
#include "microphysics/pte_closure.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Closure {

//----------------------------------------------------------------------------------------
//! \fn  Relaxation GetRelaxation
//! \brief Reads the choice closure/name (velocity, pressure or thermal)
static Relaxation GetRelaxation(ParameterInput *pin, const std::string &name) {
  const std::vector<std::string> relaxation_names = {"equilibrium", "rate", "frozen"};
  const std::string choice =
      pin->GetOrAddString("closure", name, "equilibrium", relaxation_names,
                          "Relaxation of " + name + " between materials");
  if (choice == "rate") return Relaxation::rate;
  if (choice == "frozen") return Relaxation::frozen;
  return Relaxation::equilibrium;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::RelaxationMode
//! \brief True when the input selects relaxation mode
bool RelaxationMode(ParameterInput *pin) {
  return !(GetRelaxation(pin, "velocity") == Relaxation::equilibrium &&
           GetRelaxation(pin, "pressure") == Relaxation::equilibrium &&
           GetRelaxation(pin, "thermal") == Relaxation::equilibrium);
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::MaterialVelocities
//! \brief True when the input gives each material its own velocity
bool MaterialVelocities(ParameterInput *pin) {
  return GetRelaxation(pin, "velocity") != Relaxation::equilibrium;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Initialize
//! \brief Initializes the closure package, which decides how the materials in a cell
//! relate to one another
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin,
                                            StateDescriptor *mat_pkg) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  auto closure = std::make_shared<StateDescriptor>("closure");
  Params &params = closure->AllParams();

  const Relaxation velocity = GetRelaxation(pin, "velocity");
  const Relaxation pressure = GetRelaxation(pin, "pressure");
  const Relaxation thermal = GetRelaxation(pin, "thermal");
  params.Add("velocity", velocity);
  params.Add("pressure", pressure);
  params.Add("thermal", thermal);

  // pte is velocity, pressure and thermal equilibrium; every other combination is
  // relaxation mode
  const Mode mode = RelaxationMode(pin) ? Mode::relaxation : Mode::pte;
  params.Add("mode", mode);
  if (mode == Mode::pte) return closure;

  // The relaxation times for rate.  tau_v and tau_T are constants.  tau_p is a constant
  // or a per-cell model: that of Pandare et al. (2021), c_tau max_m h / c_s,m with c_tau
  // = 0.25 from Dobrev et al. (2016), or the slowest acoustic rate of layers of thickness
  // alpha_m h and impedance rho_m c_s,m (see RelaxationTask).
  TauP tau_p_model = TauP::constant;
  if (pressure == Relaxation::rate) {
    const std::string choice =
        pin->GetOrAddString("closure", "tau_p_model", "constant",
                            std::vector<std::string>{"constant", "pandare", "acoustic"},
                            "Model for the pressure relaxation time");
    if (choice == "pandare") tau_p_model = TauP::pandare;
    if (choice == "acoustic") tau_p_model = TauP::acoustic;
  }
  params.Add("tau_p_model", tau_p_model);
  params.Add("c_tau", tau_p_model == TauP::pandare
                          ? pin->GetOrAddReal("closure", "c_tau", 0.25,
                                              "c_tau of the Pandare tau_p model")
                          : Real(0.0));
  auto GetTau = [&](const std::string &name, const Relaxation x, const bool model) {
    if (x != Relaxation::rate || model) return Real(0.0);
    // tau = 0 is equilibrium, which StageWeight does not take (0 * infinity at c = 0)
    const Real tau = pin->GetReal("closure", name);
    PARTHENON_REQUIRE_THROWS(tau > 0.0, "closure/" + name +
                                            " must be > 0; for tau = 0 use equilibrium");
    return tau;
  };
  params.Add("tau_p", GetTau("tau_p", pressure, tau_p_model != TauP::constant));
  params.Add("tau_T", GetTau("tau_T", thermal, false));
  params.Add("tau_v", GetTau("tau_v", velocity, false));

  // Kinematic advection freezes the bulk state, which in relaxation mode is not the
  // state; it is only a test of the interface advection
  PARTHENON_REQUIRE_THROWS(!pin->GetOrAddBoolean("physics", "kinematic_advection", false),
                           "closure: physics/kinematic_advection requires the pte "
                           "closure");
  // With ionization the electron--ion coupling is the thermal relaxation of the ion
  // temperatures: they exchange heat through the common electrons.  A tau_T would add a
  // second channel.
  PARTHENON_REQUIRE_THROWS(!pin->GetOrAddBoolean("physics", "ionization", false) ||
                               thermal == Relaxation::frozen,
                           "closure: with physics/ionization, closure/thermal must be "
                           "frozen; the electron-ion coupling relaxes the ion "
                           "temperatures");
  // The material velocities have no transport yet: they relax only, on a fixed fluid
  const bool material_velocities = (velocity != Relaxation::equilibrium);
  PARTHENON_REQUIRE_THROWS(!material_velocities ||
                               pin->GetOrAddBoolean("physics", "fixed_fluid", false),
                           "closure: velocity relaxation requires physics/fixed_fluid");
  // Checked without adding the parameter, since hydro tests whether the user set it.
  // MHD always uses hlld.
  PARTHENON_REQUIRE_THROWS(pin->GetOrAddBoolean("physics", "mhd", false) ||
                               (pin->DoesParameterExist("hydro", "riemann") &&
                                pin->GetString("hydro", "riemann") == "chllc"),
                           "closure: relaxation mode requires hydro/riemann = chllc");
  const auto &nphase = mat_pkg->Param<std::vector<int>>("h.nphase");
  for (const int nph : nphase) {
    PARTHENON_REQUIRE_THROWS(nph == 1,
                             "closure: relaxation mode does not support multiphase EOS");
  }

  // Equilibrium solver controls
  params.Add("tol", pin->GetOrAddReal("closure/pressure_solver", "tol", 1.0e-13,
                                      "Tolerance on the strain residual |h_m|/K_m"));
  params.Add("max_iter", pin->GetOrAddInteger("closure/pressure_solver", "max_iter", 100,
                                              "Maximum equilibrium solver iterations"));

  // The material state is alpha_m (ccmat::volume_fraction), rhobar_m (ccmat::rho) and
  // E_m.  alpha_m and E_m carry the ClosureUpdate flag: UpdateMaterialState updates them,
  // not UpdateToNextStage, which updates rhobar_m as in pte mode (materials.cpp sets the
  // metadata of the first two).
  auto closure_update = Metadata::GetOrAddFlag(riot::metadata::ClosureUpdate);
  Metadata m({Metadata::Cell, Metadata::Independent, Metadata::Intensive,
              Metadata::Conserved, Metadata::Sparse, Metadata::FillGhost,
              Metadata::WithFluxes, Metadata::Restart, closure_update});
  m.SetSparseThresholds(0.0, 0.0, 0.0);
  auto energy = SparsePool::Make<ccmat::total_material_energy>(m, ccmat::rho::name());
  for (const int matid : mat_pkg->Param<std::vector<int>>("matids")) {
    energy.Add(matid);
  }
  closure->AddSparsePool(energy);

  // The material momenta rhobar_m v_m, and the velocities v_m derived from them, when the
  // velocity is not in equilibrium.  The bulk momentum is then sum_m rhobar_m v_m.
  if (material_velocities) {
    Metadata mm({Metadata::Cell, Metadata::Independent, Metadata::Intensive,
                 Metadata::Conserved, Metadata::Sparse, Metadata::FillGhost,
                 Metadata::Vector, Metadata::Restart, closure_update},
                std::vector<int>{3});
    mm.SetSparseThresholds(0.0, 0.0, 0.0);
    auto momentum = SparsePool::Make<ccmat::momentum>(mm, ccmat::rho::name());
    Metadata mv({Metadata::Cell, Metadata::Derived, Metadata::Intensive,
                 Metadata::OneCopy, Metadata::Sparse, Metadata::Vector},
                std::vector<int>{3});
    mv.SetSparseThresholds(0.0, 0.0, 0.0);
    auto velocity_m = SparsePool::Make<cm::velocity>(mv, ccmat::rho::name());
    for (const int matid : mat_pkg->Param<std::vector<int>>("matids")) {
      momentum.Add(matid);
      velocity_m.Add(matid);
    }
    closure->AddSparsePool(momentum);
    closure->AddSparsePool(velocity_m);
  }

  return closure;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::RelaxationMode
//! \brief True in relaxation mode, at run time
bool RelaxationMode(Mesh *pm) {
  return pm->packages.Get("closure")->Param<Mode>("mode") == Mode::relaxation;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::MaterialVelocities
//! \brief True when each material has its own velocity, at run time
bool MaterialVelocities(Mesh *pm) {
  return pm->packages.Get("closure")->Param<Relaxation>("velocity") !=
         Relaxation::equilibrium;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Apply
//! \brief Applies the mixed-cell closure on the given domain
void Apply(MeshData<Real> *md, IndexDomain domain) {
  if (RelaxationMode(md->GetParentPointer())) {
    DepositEnergy(md, domain);
    return;
  }
  ApplyPTE(md, domain);
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::ApplyPTE
//! \brief Applies the PTE closure on the given domain
void ApplyPTE(MeshData<Real> *md, IndexDomain domain) {
  const bool use_general_pte =
      md->GetParentPointer()->packages.Get("materials")->Param<bool>("use_general_pte");
  if (use_general_pte) {
    ApplyMixedCellClosure(md, domain);
  } else {
    ApplyIdealGasClosure(md, domain);
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::RelaxationTask
//! \brief Relaxes the material state toward p* and T*.  In pte mode there is nothing
//! to relax.
TaskStatus RelaxationTask(MeshData<Real> *md, const Real dt, const Stage stage) {
  if (!RelaxationMode(md->GetParentPointer())) return TaskStatus::complete;
  return Relax(md, dt, stage);
}

} // namespace Closure
