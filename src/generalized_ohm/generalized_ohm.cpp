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

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <bvals/boundary_conditions_generic.hpp>
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "generalized_ohm.hpp"
#include "hydro/hydro.hpp"
#include "resistivity_equation.hpp"
#include "resistivity_model.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace GeneralizedOhm {
namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace eebulk = edge_variables::edge_averaged::bulk;
namespace ffbulk = face_variables::face_averaged::bulk;

namespace {
//----------------------------------------------------------------------------------------
//! \brief Make an outflow radial boundary current free: after the outflow copy, scale
//!        the ghost B_phi so that h B_phi, with h = V / A_phi the dual length in
//!        DualCurl, is constant, and J_z vanishes on the boundary edges. With the copied
//!        B_phi, J_z = B_phi / r there, and the resistive EMF drives a Poynting flux into
//!        the domain that grows B_phi at a rate ~ eta / R^2.
template <parthenon::BoundaryFunction::BCSide SIDE>
void CurrentFreeX1(std::shared_ptr<MeshBlockData<Real>> &rc, bool coarse) {
  using TE = parthenon::TopologicalElement;
  constexpr bool inner = (SIDE == parthenon::BoundaryFunction::BCSide::Inner);
  auto pmb = rc->GetBlockPointer();
  std::set<parthenon::PDOpt> opts;
  if (coarse) opts.insert(parthenon::PDOpt::Coarse);
  auto desc = parthenon::MakePackDescriptor<ffbulk::bfield, ffbulk::resistive_bfield>(
      rc.get(), std::vector<parthenon::MetadataFlag>{Metadata::FillGhost}, opts);
  auto v = desc.GetPack(rc.get());
  const int nvar = v.GetMaxNumberOfVars();
  if (nvar == 0) return;
  const auto &bounds = coarse ? pmb->c_cellbounds : pmb->cellbounds;
  const int ref = inner ? bounds.GetBoundsI(IndexDomain::interior).s
                        : bounds.GetBoundsI(IndexDomain::interior).e;
  const auto coords = coarse ? pmb->pmr->GetCoarseCoords() : pmb->coords;
  pmb->par_for_bndry(
      "CurrentFreeX1", IndexRange{0, 0},
      inner ? IndexDomain::inner_x1 : IndexDomain::outer_x1, TE::F3, coarse, false,
      KOKKOS_LAMBDA(const int, const int k, const int j, const int i) {
        const Real h_ref = coords.template Volume<TE::CC>(k, j, ref) /
                           coords.template Volume<TE::F3>(k, j, ref);
        const Real h = coords.template Volume<TE::CC>(k, j, i) /
                       coords.template Volume<TE::F3>(k, j, i);
        for (int n = 0; n < nvar; ++n) {
          v(0, TE::F3, n, k, j, i) = v(0, TE::F3, n, k, j, ref) * h_ref / h;
        }
      });
}

//! min over the cells of 1 / sum_d 2 D / dx_d^2, with D = eta, or with anisotropic the
//! largest eigenvalue of the tensor diffusivity
template <bool anisotropic>
Real ResistiveTimestep(MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  auto v = riot::MakePack<ccbulk::Deta, ccbulk::Deta_aniso>(md);
  const int ndim = md->GetParentPointer()->ndim;
  using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
  auto idx_space =
      rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  return RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        auto eta = RiotLoop::make_var_view(idx_range, v, ccbulk::Deta());
        auto &coords = v.GetCoordinates(b);
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &ldt) {
          const auto [k, j, i] = idx_range.GetKJI(idx);
          Real d = eta(idx);
          if constexpr (anisotropic) {
            using w = ccbulk::Deta_aniso;
            d += 0.5 * (v(b, w(0), k, j, i) + v(b, w(1), k, j, i) + v(b, w(2), k, j, i));
          }
          Real denom = 0.0;
          for (int dir = 0; dir < ndim; dir++) {
            denom += 2.0 * d / SQR(coords.CellWidth(dir + 1, k, j, i));
          }
          ldt = std::min(ldt, 1.0 / denom);
        });
      });
}
//! min over the cells of 1 / sum_d |u_N,d| / dx_d, with the Nernst velocity u_N of the
//! current state
Real NernstTimestep(MeshData<Real> *md) {
  using TE = parthenon::TopologicalElement;
  using u = ccbulk::nernst_velocity;
  FillCellResistivity(md, IndexDomain::interior);
  SetNernstCellVelocity(md, 0);
  auto v = riot::MakePack<u>(md);
  const int ndim = md->GetParentPointer()->ndim;
  using rt = RiotUtils::ReductionType<Kokkos::Min<Real>>;
  auto idx_space =
      rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  return RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &ldt) {
          const auto [k, j, i] = idx_range.GetKJI(idx);
          Real rate = 0.0;
          for (int dir = 0; dir < ndim; dir++) {
            rate += std::abs(v(b, u(dir), k, j, i)) / coords.CellWidth(dir + 1, k, j, i);
          }
          ldt = std::min(ldt, rate > 0.0 ? 1.0 / rate : ldt);
        });
      });
}

//----------------------------------------------------------------------------------------
//! \brief Parameters and fields of the Ohmic resistivity
void InitializeResistivity(StateDescriptor *pkg, ParameterInput *pin) {
  Params &params = pkg->AllParams();
  const bool do_ionization = pin->GetOrAddBoolean("physics", "ionization", false);
  PARTHENON_REQUIRE_THROWS(pin->GetOrAddBoolean("physics", "mhd", false),
                           "The resistivity of the generalized Ohm's law requires MHD");

  const Real eta = pin->GetReal(
      "generalized_ohm", "eta",
      "Magnetic diffusivity D_eta (not the resistivity), in length^2/time; "
      "D_eta0 of the power law, and a multiplier of the Spitzer diffusivity");
  PARTHENON_REQUIRE_THROWS(eta > 0.0, "generalized_ohm/eta must be > 0");
  const std::string mode = pin->GetOrAddString(
      "generalized_ohm", "mode", "explicit",
      std::vector<std::string>{"explicit", "implicit"},
      "Time integration of the resistive term: explicit EMF, or an operator split "
      "backward Euler step");
  const bool implicit = (mode == "implicit");
  params.Add("implicit", implicit);
  // With ionization the Ohmic heating goes to the electrons
  params.Add("heat_electrons", do_ionization);

  // The power law diffusivity eta (rho / rho0)^-alpha (the constant model is alpha = 0),
  // or eta times the Spitzer diffusivity. Both are clamped to [eta_min, eta_max].
  const std::string model = pin->GetOrAddString(
      "generalized_ohm", "model", "constant",
      std::vector<std::string>{"constant", "power_law", "spitzer", "braginskii"},
      "Diffusivity model: constant, the power law eta (rho/rho0)^-exponent, the "
      "magnetic diffusivity of the Spitzer resistivity, or the tensor diffusivity of "
      "the magnetized resistivity parallel and perpendicular to B");
  params.Add("model", model);
  // The braginskii model adds the anisotropic part of the tensor diffusivity
  const bool anisotropic = (model == "braginskii");
  params.Add("anisotropic", anisotropic);
  // The spitzer and braginskii models are functions of the plasma state
  const bool plasma = (model == "spitzer" || anisotropic);
  params.Add("plasma", plasma);
  const bool power_law = (model == "power_law");
  const Real rho0 = power_law ? pin->GetReal("generalized_ohm", "rho0",
                                             "Reference density of the power law")
                              : 1.0;
  const Real alpha =
      power_law ? pin->GetReal("generalized_ohm", "exponent",
                               "Exponent alpha of the power law, eta ~ rho^-alpha")
                : 0.0;
  const Real eta_min = pin->GetOrAddReal("generalized_ohm", "eta_min", 0.0,
                                         "Lower bound of the magnetic diffusivity");
  const Real eta_max =
      pin->GetOrAddReal("generalized_ohm", "eta_max", std::numeric_limits<Real>::max(),
                        "Upper bound of the magnetic diffusivity, e.g. its vacuum value");
  PARTHENON_REQUIRE_THROWS(rho0 > 0.0, "generalized_ohm/rho0 must be > 0");
  PARTHENON_REQUIRE_THROWS(
      0.0 <= eta_min && eta_min <= eta_max,
      "Need 0 <= generalized_ohm/eta_min <= generalized_ohm/eta_max");
  PARTHENON_REQUIRE_THROWS(!plasma || do_ionization,
                           "The " + model +
                               " resistivity needs physics/ionization = true");
  // The cell current of the anisotropic correction is needed one cell into the ghosts
  PARTHENON_REQUIRE_THROWS(!anisotropic || parthenon::Globals::nghost > 1,
                           "The braginskii resistivity needs nghost >= 2");
  // The thermoelectric coupling: the Seebeck EMF in the B solve and the Peltier flux in
  // the electron conduction, with the beta of the braginskii model
  const bool thermoelectric = pin->GetOrAddBoolean(
      "generalized_ohm", "thermoelectric", false,
      "Thermoelectric coupling of the braginskii model: the Seebeck EMF and Peltier "
      "heat flux");
  params.Add("thermoelectric", thermoelectric);
  PARTHENON_REQUIRE_THROWS(
      !thermoelectric ||
          (anisotropic && implicit &&
           pin->GetOrAddBoolean("generalized_ohm", "electron_conduction", false)),
      "generalized_ohm/thermoelectric needs the braginskii model, mode = implicit and "
      "electron_conduction = true");
  // The Biermann battery EMF -chi k_B T_e grad ln n_e in the B solve
  const bool biermann = pin->GetOrAddBoolean(
      "generalized_ohm", "biermann", false,
      "Biermann battery: the EMF of the electron pressure gradient in the B solve");
  params.Add("biermann", biermann);
  PARTHENON_REQUIRE_THROWS(
      !biermann || (implicit && do_ionization),
      "generalized_ohm/biermann needs mode = implicit and physics/ionization = true");
  // The Nernst EMF -chi k_B beta_wedge bhat x grad T_e of the braginskii model, upwinded,
  // in the B solve
  const bool nernst = pin->GetOrAddBoolean(
      "generalized_ohm", "nernst", false,
      "Nernst effect of the braginskii model: the advection of B down grad T_e");
  params.Add("nernst", nernst);
  PARTHENON_REQUIRE_THROWS(
      !nernst || (anisotropic && implicit),
      "generalized_ohm/nernst needs the braginskii model and mode = implicit");
  // The Ettingshausen heat flux, the cross-field part of the Peltier flux, with the
  // coefficient of the Nernst effect
  const bool ettingshausen = pin->GetOrAddBoolean(
      "generalized_ohm", "ettingshausen", false,
      "Ettingshausen effect of the braginskii model: the cross-field Peltier heat flux");
  params.Add("ettingshausen", ettingshausen);
  PARTHENON_REQUIRE_THROWS(!ettingshausen || thermoelectric,
                           "generalized_ohm/ettingshausen needs thermoelectric = true");
  params.Add("power_law", PowerLaw{eta, rho0, alpha, eta_min, eta_max});
  params.Add("spitzer", Spitzer{eta, eta_min, eta_max});

  // The magnetic diffusivity, filled from the state before each use. In the implicit step
  // the edge and face values are coefficients of the solve, restricted to the multigrid
  // levels.
  static const parthenon::MetadataFlag OperatorSplit =
      Metadata::GetOrAddFlag(riot::metadata::OperatorSplit);
  std::vector<parthenon::MetadataFlag> flags{Metadata::Derived, Metadata::OneCopy};
  if (implicit) flags.push_back(OperatorSplit);
  auto metadata = [&](const parthenon::MetadataFlag topo) {
    const bool restrict = implicit && topo != Metadata::Cell;
    auto f = flags;
    f.push_back(topo);
    if (restrict) f.push_back(Metadata::GMGRestrict);
    Metadata m(f);
    if (restrict) {
      m.RegisterRefinementOps<parthenon::refinement_ops::ProlongateSharedLinear,
                              parthenon::refinement_ops::RestrictAverage>();
    }
    return m;
  };
  pkg->AddField<ccbulk::Deta>(metadata(Metadata::Cell));
  pkg->AddField<eebulk::Deta>(metadata(Metadata::Edge));
  pkg->AddField<ffbulk::Deta>(metadata(Metadata::Face));
  if (anisotropic) {
    // Deta_aniso is the correction W = (D_perp - D_par) (I - bhat bhat) to the
    // isotropic D_par, not the full tensor. In the implicit step it is a coefficient of
    // the solve, restricted to the multigrid levels and exchanged there.
    auto f = flags;
    f.push_back(Metadata::Cell);
    auto fw = f;
    if (implicit) fw.insert(fw.end(), {Metadata::GMGRestrict, Metadata::FillGhost});
    Metadata mw(fw, std::vector<int>{6});
    if (implicit) {
      mw.RegisterRefinementOps<parthenon::refinement_ops::ProlongateSharedLinear,
                               parthenon::refinement_ops::RestrictAverage>();
    }
    pkg->AddField<ccbulk::Deta_aniso>(mw);
    pkg->AddField<ccbulk::aniso_resistive_emf>(Metadata(f, std::vector<int>{3}));
    if (thermoelectric) {
      // Also read by the electron conduction step
      pkg->AddField<ccbulk::thermoelectric_perp>(Metadata(f));
      pkg->AddField<ccbulk::thermoelectric_aniso>(Metadata(f, std::vector<int>{3}));
      pkg->AddField<ccbulk::seebeck_emf>(Metadata(f, std::vector<int>{3}));
    }
    if (nernst || ettingshausen) pkg->AddField<ccbulk::nernst_coefficient>(Metadata(f));
    if (nernst) pkg->AddField<ccbulk::nernst_velocity>(Metadata(f, std::vector<int>{3}));
  }

  if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
    using parthenon::BoundaryFunction::BCSide;
    if (pin->GetOrAddString("parthenon/mesh", "ix1_bc", "outflow") == "outflow" &&
        pin->GetReal("parthenon/mesh", "x1min") > 0.0) {
      pkg->UserBoundaryFunctions[parthenon::BoundaryFace::inner_x1].push_back(
          CurrentFreeX1<BCSide::Inner>);
    }
    if (pin->GetOrAddString("parthenon/mesh", "ox1_bc", "outflow") == "outflow") {
      pkg->UserBoundaryFunctions[parthenon::BoundaryFace::outer_x1].push_back(
          CurrentFreeX1<BCSide::Outer>);
    }
  }

  if (implicit) {
    PARTHENON_REQUIRE_THROWS(
        pin->GetOrAddBoolean("parthenon/mesh", "multigrid", false),
        "Implicit resistivity requires parthenon/mesh/multigrid = true");
    // Unknown of the implicit resistive solve, out of the RK containers. The edge
    // fluxes hold eta curl B.
    Metadata m({Metadata::Face, Metadata::Derived, Metadata::WithFluxes,
                Metadata::FillGhost, Metadata::Vector, Metadata::GMGRestrict,
                Metadata::GMGProlongate, OperatorSplit});
    m.RegisterRefinementOps<parthenon::refinement_ops::ProlongateSharedLinear,
                            parthenon::refinement_ops::RestrictAverage,
                            parthenon::refinement_ops::ProlongateInternalTothAndRoe>();
    pkg->AddField<ffbulk::resistive_bfield>(m);

    params.Add("dt", 0.0, Params::Mutability::Mutable);
    // Iterations of the most recent implicit solve, for the history output
    params.Add("iterations", 0, Params::Mutability::Mutable);
    params.Add("solver", std::make_shared<ResistiveSolver>(
                             "resistivity_base", "resistivity_u", "resistivity_rhs", pin,
                             "generalized_ohm/solver_params", ResistiveEquation()));

    parthenon::HstVar_list scalar_histories{};
    scalar_histories.emplace_back(parthenon::UserHistoryOperation::max,
                                  resistivity_iterations, "resistivity_iterations");
    pkg->AddParam<>(parthenon::hist_param_key, scalar_histories, true);
  } else if (do_ionization) {
    pkg->RegisterMeshDataSubset("dudt", RiotUtils::MakePackageDudtRequirements(
                                            {ccbulk::electron_internal_energy::name()}));
  }
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  std::shared_ptr<StateDescriptor> GeneralizedOhm::Initialize
//! \brief Parameters and fields of the generalized Ohm's law package
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin) {
  auto pkg = std::make_shared<StateDescriptor>("generalized_ohm");
  Params &params = pkg->AllParams();

  const bool resistivity = pin->GetOrAddBoolean("generalized_ohm", "resistivity", true,
                                                "Ohmic resistivity in the induction "
                                                "equation");
  params.Add("resistivity", resistivity);
  if (resistivity) {
    InitializeResistivity(pkg.get(), pin);
  } else {
    params.Add("implicit", false);
    params.Add("thermoelectric", false);
    params.Add("biermann", false);
    params.Add("nernst", false);
    params.Add("ettingshausen", false);
  }
  // The resistive EMF of the hydro step
  const bool explicit_resistivity = resistivity && !params.Get<bool>("implicit");
  params.Add("explicit_resistivity", explicit_resistivity);
  const bool electron_conduction = InitializeElectronConduction(pkg.get(), pin);
  // The flux limiter of kappa and beta, |q| / (f q_fs) of the start of the step, zero
  // (no limiting) unless the electron step has a limiter. Exchanged by the steps.
  if (electron_conduction || params.Get<bool>("nernst")) {
    static const parthenon::MetadataFlag OperatorSplit =
        Metadata::GetOrAddFlag(riot::metadata::OperatorSplit);
    pkg->AddField<ConductionVars::heat_flux_ratio>(
        Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy,
                  Metadata::FillGhost, OperatorSplit}));
  }
  if (explicit_resistivity || electron_conduction || params.Get<bool>("nernst")) {
    pkg->EstimateTimestepMesh = EstimateTimestepMesh;
  }

  return pkg;
}

//----------------------------------------------------------------------------------------
//! \fn  Real GeneralizedOhm::EstimateTimestepMesh
//! \brief With explicit resistivity, the explicit resistive limit, cfl / sum_d 2 eta /
//!        dx_d^2 with the hydro cfl and eta in the cells from the current state. With the
//!        braginskii model eta is the largest eigenvalue D_perp of the tensor, D_par plus
//!        half the trace of its anisotropic part. With electron conduction, the limit on
//!        the change of T_e (ElectronConductionTimestep). With the Nernst effect, the
//!        limit of its upwinded advection, cfl / sum_d |u_N,d| / dx_d. With the
//!        Righi-Leduc effect, cfl times the limit of its explicit flux
//!        (RighiLeducTimestep).
Real EstimateTimestepMesh(MeshData<Real> *md) {
  auto pm = md->GetParentPointer();
  auto &pkg = pm->packages.Get("generalized_ohm");
  Real dt = std::numeric_limits<Real>::max();
  if (pkg->Param<bool>("explicit_resistivity")) {
    FillCellResistivity(md, IndexDomain::interior);
    const Real min_dt = pkg->Param<bool>("anisotropic") ? ResistiveTimestep<true>(md)
                                                        : ResistiveTimestep<false>(md);
    dt = pm->packages.Get("hydro")->Param<Real>("cfl") * min_dt;
  }
  if (pkg->Param<bool>("nernst")) {
    dt = std::min(dt, pm->packages.Get("hydro")->Param<Real>("cfl") * NernstTimestep(md));
  }
  if (pkg->Param<bool>("electron_conduction")) {
    dt = std::min(dt, ElectronConductionTimestep(md));
  }
  if (pkg->Param<bool>("righi_leduc")) {
    dt = std::min(dt,
                  pm->packages.Get("hydro")->Param<Real>("cfl") * RighiLeducTimestep(md));
  }
  return dt;
}

//----------------------------------------------------------------------------------------
//! \fn  Real GeneralizedOhm::resistivity_iterations
//! \brief Iterations of the most recent implicit resistive solve (history output)
Real resistivity_iterations(MeshData<Real> *md) {
  return md->GetMeshPointer()->packages.Get("generalized_ohm")->Param<int>("iterations");
}

//----------------------------------------------------------------------------------------
//! \fn  TaskCollection GeneralizedOhm::ResistiveStep
//! \brief Operator split backward Euler step of Ohmic resistivity. Solve A B* = B^n (see
//!        resistivity_equation.hpp), then set the edge EMF to eta curl B* and update B^n
//!        with constrained transport, B^{n+1} = B^n - dt curl E. With ionization the
//!        Ohmic heating goes to the electrons (UpdateResistiveEnergy). With the
//!        thermoelectric coupling, the Biermann battery and the Nernst effect, their
//!        source EMF E_s of the state at the start of the step is added to E, and so
//!        -dt curl E_s to the right hand side of the solve.
parthenon::TaskCollection ResistiveStep(Mesh *pmesh, parthenon::SimTime &tm,
                                        const Real dt) {
  using parthenon::TaskID;
  using rbfield = ffbulk::resistive_bfield;
  parthenon::TaskCollection tc;
  TaskID none(0);

  auto &pkg = pmesh->packages.Get("generalized_ohm");
  pkg->UpdateParam("dt", dt);
  auto solver = pkg->Param<std::shared_ptr<ResistiveSolver>>("solver");
  const bool multilevel = pmesh->multilevel;
  const bool heat_electrons = pkg->Param<bool>("heat_electrons");
  const bool anisotropic = pkg->Param<bool>("anisotropic");
  const bool thermoelectric = pkg->Param<bool>("thermoelectric");
  const bool biermann = pkg->Param<bool>("biermann");
  const bool nernst = pkg->Param<bool>("nernst");
  const bool electron_conduction = pkg->Param<bool>("electron_conduction");

  const int num_partitions = pmesh->DefaultNumPartitions();
  parthenon::TaskRegion &tr = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &tl = tr[i];
    auto &md_base = pmesh->mesh_data.GetOrAdd("base", i);
    std::vector<std::string> base_fields{rbfield::name(), eebulk::Deta::name(),
                                         ffbulk::Deta::name()};
    if (anisotropic) {
      base_fields.insert(base_fields.end(), {ccbulk::Deta_aniso::name(),
                                             ccbulk::aniso_resistive_emf::name()});
    }
    auto &md = pmesh->mesh_data.Add("resistivity_base", md_base, base_fields);
    auto &md_u = pmesh->mesh_data.Add("resistivity_u", md, {rbfield::name()});
    auto &md_rhs = pmesh->mesh_data.Add("resistivity_rhs", md, {rbfield::name()});
    auto &md_flx = pmesh->mesh_data.AddShallow(
        "resistivity_fluxes", md_base,
        {ffbulk::bfield::name(), ccbulk::total_material_energy::name()});
    // The solver base container on the multigrid levels, which setup fills with the
    // restricted eta
    RiotUtils::AddMultigridSolverContainers(pmesh, i, "resistivity_base", base_fields);

    // The step of the generalized Ohm's law starts here, with the flux limiter of T_e^n
    auto begin =
        electron_conduction ? AddStartElectronStepTasks(tl, none, md_base) : none;
    auto fill = tl.AddTask(begin, FillResistivity, md_base.get());
    auto copy =
        tl.AddTask(fill, CopyBToResistiveSolve, md_base.get(), md_u.get(), md_rhs.get());
    if (thermoelectric || biermann || nernst) {
      // B^n - dt curl E_s on the right hand side, with the source EMF E_s (Seebeck,
      // Biermann and Nernst) of the state at the start of the step
      auto emf = tl.AddTask(copy, SetSourceEMF, md_base.get(), md_rhs.get());
      auto start = tl.AddTask(copy, parthenon::StartReceiveFluxCorrections, md_rhs);
      auto send = tl.AddTask(emf, parthenon::LoadAndSendFluxCorrections, md_rhs);
      auto recv = tl.AddTask(start, parthenon::ReceiveFluxCorrections, md_rhs);
      auto set = tl.AddTask(send | recv, parthenon::SetFluxCorrections, md_rhs);
      copy = tl.AddTask(set, AddSourceRHS, md_rhs.get(), dt);
    }
    auto setup = solver->AddSetupTasks(tl, copy, i, pmesh);
    auto solve = solver->AddTasks(tl, setup, i, pmesh);
    if (i == 0) {
      tl.AddTask(solve, [pkg, solver]() {
        pkg->UpdateParam("iterations", solver->GetFinalIterations());
        return TaskStatus::complete;
      });
    }

    // CT update of B^n with E = eta curl B*, and the energy update with the Poynting
    // flux eta J* x B*
    auto comm = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
        solve, tl, md_u, multilevel);
    auto flx = tl.AddTask(comm, SetImplicitResistiveFluxes, md_u.get(), md_base.get());
    auto start = tl.AddTask(none, parthenon::StartReceiveFluxCorrections, md_flx);
    auto send = tl.AddTask(flx, parthenon::LoadAndSendFluxCorrections, md_flx);
    auto recv = tl.AddTask(start, parthenon::ReceiveFluxCorrections, md_flx);
    auto set = tl.AddTask(send | recv, parthenon::SetFluxCorrections, md_flx);
    // The cell field of B^n, for the Ohmic heating of the electrons
    auto cell_b = set;
    if (heat_electrons) {
      cell_b = tl.AddTask(set, Hydro::FaceToCellB, md_base.get(), IndexDomain::interior);
    }
    auto update_b = tl.AddTask(cell_b, Hydro::UpdateFaceFields, md_base.get(),
                               md_base.get(), 1.0, 0.0, dt);
    auto update = tl.AddTask(update_b, UpdateResistiveEnergy, md_base.get(), dt);
    RiotUtils::AddOperatorSplitFinalizeTasks(tl, update, md_base);
  }
  return tc;
}

} // namespace GeneralizedOhm
