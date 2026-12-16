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
#ifndef RADIATION_ALGORITHMS_RADIATION_SHARED_HPP_
#define RADIATION_ALGORITHMS_RADIATION_SHARED_HPP_
// This file was made in part with generative AI.

// C++ headers
#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <vector>

// Parthenon headers
#include <bvals/comms/bvals_in_one.hpp>
#include <interface/update.hpp>
#include <parthenon/package.hpp>

// Riot headers
#include "closure/closure.hpp"
#include "ionization/ionization.hpp"
#include "materials/materials.hpp"
#include "radiation_transport/angular_grids/geodesic_grid.hpp"
#include "radiation_transport/angular_grids/latlon_grid.hpp"
#include "radiation_transport/transport_utils/transport_utils.hpp"
#include "riot_utils/riot_utils.hpp"

using namespace parthenon::package::prelude;

//----------------------------------------------------------------------------------------
// Shared parameters for the radiation transport packages (explicit, jacobi).
// AddSharedParams() populates the package Params with everything common to both solvers
// in one call, so that each solver's Initialize only needs to add its algorithm-specific
// params and fields.
//----------------------------------------------------------------------------------------
namespace RadiationShared {

template <class Pack>
KOKKOS_INLINE_FUNCTION void
ShareElectronFeedback(const RiotEOS::EOS_Array_t &eos,
                      const parthenon::ParArray1D<int> &eos_from_matid, Real delta,
                      const Pack &v, int b, int k, int j, int i) {
  if (delta == 0.0) return;
  namespace ccmat = cell_variables::cell_averaged::mat;
  std::array<int, RiotLimits::MAX_MATERIALS> map;
  for (int m = 0; m < v.GetSize(b, ccmat::rho()); ++m) {
    const auto &field = v(b, ccmat::rho(m));
    map[m] = eos_from_matid(field.sparse_id) + field.v;
  }
  RiotEOS::LambdaIndexerMulti<Pack> lambda(v, b, k, j, i);
  Ionization::SplitEnergyToMaterials(eos, map, lambda, delta, 0.0, v, b, k, j, i);
}

//----------------------------------------------------------------------------------------
//! \brief Finish a radiation update before the next operator or subcycle.
//! Electron feedback already updated the material energies. Otherwise Apply uses
//! the updated bulk internal energy directly for PTE or deposits it into E_m.
template <class temperature>
void AddFluidFeedbackTasks(parthenon::TaskList &tl, parthenon::TaskID feedback,
                           std::shared_ptr<MeshData<Real>> &md) {
  if constexpr (CoupledFields<temperature>::electrons) {
    RiotUtils::AddOperatorSplitFinalizeTasks(tl, feedback, md, md);
  } else {
    auto applied = tl.AddTask(
        feedback,
        [](MeshData<Real> *state) {
          Closure::Apply<cell_variables::cell_averaged::rad::material_temperature>(
              state, IndexDomain::interior);
          return TaskStatus::complete;
        },
        md.get());
    auto ready = Closure::AddPostSplitTask(tl, applied, md.get());
    auto bc = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
        ready, tl, md, md->GetMeshPointer()->multilevel);
    tl.AddTask(bc, parthenon::Update::FillDerived<MeshData<Real>>, md.get());
  }
}

//----------------------------------------------------------------------------------------
//! \struct SharedParams
//! \brief The subset of the shared parameters that a solver's Initialize needs directly
//! (the rest are consumed later via the package Params).
struct SharedParams {
  int nangles; // number of discrete angles in the angular mesh
  int ngroups; // number of frequency groups (owned by the materials package)
};

// The input block from which the shared radiation parameters are read.  Algorithm-
// specific parameters are read from nested blocks (e.g. "radiation_transport/explicit").
constexpr char radiation_block[] = "radiation_transport";

// Individual shared configuration options.  Each reads one group of related parameters
// from the <radiation_transport> input block and stores them on the package.
// AddSharedParams below composes them; callers use that aggregate rather than these
// directly.
namespace ConfigOption {

//----------------------------------------------------------------------------------------
//! \fn void AddCfl
//! \brief Store the CFL number for the radiation transport integration.
inline void AddCfl(ParameterInput *pin, Params &params) {
  params.Add("cfl",
             pin->GetOrAddReal(radiation_block, "cfl", 0.8,
                               "CFL number for thermal radiation transport integration"));
}

//----------------------------------------------------------------------------------------
//! \fn void AddUnitUtils
//! \brief Build the UnitUtils (CGS by default, or a custom units system for testing) and
//! store them under the "unit_utils" param.
inline void AddUnitUtils(ParameterInput *pin, Params &params) {
  UnitUtils uutils;
  using parthenon::constants::CGS;
  using parthenon::constants::PhysicalConstants;
  uutils.c = PhysicalConstants<CGS>::speed_of_light;
  uutils.arad = (4.0 / uutils.c) * PhysicalConstants<CGS>::stefan_boltzmann;
  uutils.boltzmann = PhysicalConstants<CGS>::boltzmann;
  uutils.planck = PhysicalConstants<CGS>::planck;
  const bool units_override = pin->GetOrAddBoolean(
      radiation_block, "units_override", false,
      "Override useage of CGS units and invoke a custom units system for testing");
  if (units_override) {
    uutils.c = pin->GetOrAddReal(radiation_block, "c", 1.0,
                                 "Sets speed of light when units_override==true");
    uutils.arad = pin->GetOrAddReal(radiation_block, "arad", 1.0,
                                    "Sets radiation constant when units_override==true");
    uutils.boltzmann = pin->GetOrAddReal(
        radiation_block, "kb", 1.0, "Sets boltzmann constant when units_override==true");
    uutils.planck = pin->GetOrAddReal(radiation_block, "h", 1.0,
                                      "Sets Planck constant when units_override==true");
  }
  params.Add("unit_utils", uutils);
}

//----------------------------------------------------------------------------------------
//! \fn bool AddCouplingParams
//! \brief Read the radiation source-term coupling flags, validate them against hydro, and
//! store them.  Returns whether coupling is enabled.
inline bool AddCouplingParams(ParameterInput *pin, Params &params) {
  const bool hydro_enabled = pin->GetOrAddBoolean("physics", "hydro", true);
  const bool coupling = pin->GetOrAddBoolean(
      radiation_block, "coupling", true,
      "Enables thermal radiation source term (emission, absorption, scattering)");
  const bool affect_fluid =
      pin->GetOrAddBoolean(radiation_block, "affect_fluid", coupling,
                           "Enables radiation source term feedback on the fluid");
  if (coupling) PARTHENON_REQUIRE(hydro_enabled, "Radiation coupling requires hydro.");
  if (affect_fluid) PARTHENON_REQUIRE(coupling, "Fluid feedback requires coupling.");
  params.Add("coupling", coupling);
  params.Add("affect_fluid", affect_fluid);
  params.Add(
      "fixed_temp_rhs",
      pin->GetOrAddBoolean(
          radiation_block, "fixed_temp_rhs", false,
          "Do not solve for an advanced temperature in the radiation source term"));
  return coupling;
}

//----------------------------------------------------------------------------------------
//! \fn void AddCouplingUtils
//! \brief Build the temperature root-find utility struct (only populated when coupling
//! is enabled) and store it.
inline void AddCouplingUtils(ParameterInput *pin, Params &params, const bool coupling) {
  RootUtils rutils;
  if (coupling) {
    // Root find params
    rutils.tol = pin->GetOrAddReal(
        radiation_block, "troot_tol", 1.0e-8,
        "Relative temperature tolerance for non-linear temperature root find");
    rutils.titer = pin->GetOrAddInteger(
        radiation_block, "troot_max_iter", 25,
        "Maximum #iter permitted for non-linear temperature root find");
    PARTHENON_REQUIRE(rutils.tol > 0.0, "Temp rootfind tolerance must be > 0!");
    PARTHENON_REQUIRE(rutils.titer > 0, "Temp rootfind iterations must be > 0!");
  }
  params.Add("root_utils", rutils);
}

//----------------------------------------------------------------------------------------
//! \fn int AddAngularMesh
//! \brief Construct the requested angular mesh (geodesic or latlon), store it and the
//! "angular_mesh" selector, and return the number of angles.
inline int AddAngularMesh(ParameterInput *pin, Params &params) {
  // Angular resolution
  const int nlevel = pin->GetOrAddInteger(
      radiation_block, "nlevel", 1,
      "Angular resolution: geodesic nangles = 10*nlevel^2 + 2; lat-lon "
      "uses nangles = 2*nlevel in 1D spherical, 4*nlevel^2 in RZ, 8*nlevel^2 otherwise");
  params.Add("nlevel", nlevel);

  // Angular mesh (curvilinear coordinates require the lat-lon mesh, whose angular flux
  // edges chain along the angular drift, see AngularWeight)
  constexpr bool curvilinear = parthenon::IsCoord<parthenon::UniformCylindrical>() ||
                               parthenon::IsCoord<parthenon::UniformSpherical>();
  const std::string default_amesh = curvilinear ? "latlon" : "geodesic";
  const std::string amesh =
      pin->GetOrAddString(radiation_block, "angular_mesh", default_amesh,
                          "Choose which angular mesh to use for SN (latlon only in "
                          "curvilinear coordinates)");
  PARTHENON_REQUIRE(!(curvilinear) || (amesh == "latlon"),
                    "Curvilinear coordinates require the latlon angular mesh");
  params.Add("angular_mesh", amesh);
  const bool fv_fix = pin->GetOrAddBoolean(
      radiation_block, "fv_fix", true,
      "Compute solid-angle-averaged (i.e., FV) unit normals on the angular mesh");
  int nangles = 0;
  if (amesh == "geodesic") {
    const int rotate =
        pin->GetOrAddInteger(radiation_block, "rotate_geo", 1,
                             "0: do not rotate geodesic grid, 1: automatically rotate "
                             "geodesic grid to dissuade alignment with spatial mesh, 2: "
                             "User supplies rotation angles for geodesic grid");
    const Real qnan = std::numeric_limits<Real>::quiet_NaN();
    const Real zpole =
        pin->GetOrAddReal(radiation_block, "zpole", qnan,
                          "Zeta rotation angle for manual geodesic grid rotation");
    const Real ppole =
        pin->GetOrAddReal(radiation_block, "ppole", qnan,
                          "Psi rotation angle for manual geodesic grid rotation");
    std::shared_ptr<GeodesicGrid> prgeo =
        std::make_unique<GeodesicGrid>(nlevel, rotate, zpole, ppole, fv_fix);
    params.Add("geodesic_grid", prgeo);
    nangles = prgeo->nangles;
  } else if (amesh == "latlon") {
    std::shared_ptr<LatLonGrid> prlatlon = std::make_unique<LatLonGrid>(nlevel, fv_fix);
    params.Add("latlon_grid", prlatlon);
    nangles = prlatlon->nangles;
  } else {
    PARTHENON_THROW("Invalid angular mesh choice!");
  }
  params.Add("nangles", nangles);

  // Angular edge upwind weights along the lat-lon chains (see AngularWeight), which are
  // unique on chains but not on the geodesic grid, whose angular flux edges form cycles
  // (the geodesic grid is hence not allowed in curvilinear coordinates, see above)
  params.Add("chain_length",
             (amesh == "latlon")
                 ? params.Get<std::shared_ptr<LatLonGrid>>("latlon_grid")->chain_length
                 : 0);
  return nangles;
}

//----------------------------------------------------------------------------------------
//! \fn int AddGroupStructure
//! \brief Source the frequency group structure from the materials package (which owns
//! it), store "ngroups" and the frequency-bound arrays ("fbnd", "fbnd_d", "fbnd_h"), and
//! return the number of groups.
//!
//! NOTE(@pdmullen): The materials package owns the group structure (i.e., the number of
//! groups and the frequency [Hz] boundaries).  It resolves this structure either from the
//! <materials> input block, from singularity-opac tables, or a gray default, and ensures
//! all material opacity models agree.  We source it here rather than constructing our
//! own, so the radiation transport is consistent with the opacities.
inline int AddGroupStructure(StateDescriptor *materials, Params &params) {
  const int ngroups = materials->Param<int>("ngroups");
  const auto group_bounds = materials->Param<std::vector<Real>>("group_bounds");
  PARTHENON_REQUIRE(static_cast<int>(group_bounds.size()) == (ngroups + 1),
                    "materials group_bounds must have ngroups+1 edges.");
  params.Add("ngroups", ngroups);

  // Group boundaries (frequency bounds in Hz, sourced from materials)
  std::vector<Real> fbnd(group_bounds);
  auto fbnd_d = ParArray1D<Real>("fbnd_d", fbnd.size());
  auto fbnd_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), fbnd_d);
  for (int bin = 0; bin < fbnd.size(); ++bin) {
    fbnd_h(bin) = fbnd[bin];
  }
  Kokkos::deep_copy(fbnd_d, fbnd_h);
  params.Add("fbnd_d", fbnd_d, true);
  params.Add("fbnd_h", fbnd_h, true);
  params.Add("fbnd", fbnd, true);
  return ngroups;
}

//----------------------------------------------------------------------------------------
//! \fn void AddMixFrac
//! \brief Store the phenomenological opacity mixing parameter.  mix_frac in [0,1]
//! interpolates the multi-material extinction coefficient between the Amagat closure
//! (mix_frac = 0, each material at its intrinsic density rho_m weighted by its volume
//! fraction f_m) and the homogeneous closure (mix_frac = 1, each material evaluated at
//! the partial density f_m*rho_m).
inline void AddMixFrac(ParameterInput *pin, Params &params) {
  const Real mix_frac = pin->GetOrAddReal(
      radiation_block, "mix_frac", 0.0,
      "Phenomenological opacity mixing parameter in [0,1] interpolating between the "
      "Amagat (0) and homogeneous (1) opacity closures");
  PARTHENON_REQUIRE(mix_frac >= 0.0 && mix_frac <= 1.0, "mix_frac must be in [0,1]!");
  params.Add("mix_frac", mix_frac);
}

//----------------------------------------------------------------------------------------
//! \fn void AddOpacFloors
//! \brief Store the density/temperature floors applied to opacity evaluations.
inline void AddOpacFloors(ParameterInput *pin, Params &params) {
  const Real opac_rho_min =
      pin->GetOrAddReal(radiation_block, "opac_rho_min", 0.0,
                        "Density floor [g/cc] for opacity evaluations");
  const Real opac_temp_min =
      pin->GetOrAddReal(radiation_block, "opac_temp_min", 0.0,
                        "Temperature floor [K] for opacity evaluations");
  const Real opac_rho_max = pin->GetOrAddReal(
      radiation_block, "opac_rho_max", std::numeric_limits<Real>::infinity(),
      "Density ceiling [g/cc] for opacity evaluations");
  const Real opac_temp_max = pin->GetOrAddReal(
      radiation_block, "opac_temp_max", std::numeric_limits<Real>::infinity(),
      "Temperature ceiling [K] for opacity evaluations");
  PARTHENON_REQUIRE(opac_rho_min >= 0.0, "opac_rho_min must be >= 0!");
  PARTHENON_REQUIRE(opac_temp_min >= 0.0, "opac_temp_min must be >= 0!");
  PARTHENON_REQUIRE(opac_rho_max > opac_rho_min, "opac_rho_max must be > opac_rho_min!");
  PARTHENON_REQUIRE(opac_temp_max > opac_temp_min,
                    "opac_temp_max must be > opac_temp_min!");
  params.Add("opac_rho_min", opac_rho_min);
  params.Add("opac_temp_min", opac_temp_min);
  params.Add("opac_rho_max", opac_rho_max);
  params.Add("opac_temp_max", opac_temp_max);
}

//----------------------------------------------------------------------------------------
//! \fn void AddFixedPgenOpac
//! \brief Store the flag that fixes opacities to the values set in the ProblemGenerator.
inline void AddFixedPgenOpac(ParameterInput *pin, Params &params) {
  params.Add("fixed_pgen_opac",
             pin->GetOrAddBoolean(
                 radiation_block, "fixed_pgen_opac", false,
                 "Fix the opacities to the values set in the ProblemGenerator"));
}

} // namespace ConfigOption

//----------------------------------------------------------------------------------------
//! \fn SharedParams AddSharedParams
//! \brief Populate a radiation package's Params with all parameters common to the
//! explicit and jacobi solvers: the sparse-physics guard, CFL number, unit system,
//! coupling flags and utils, angular mesh, group structure, and fixed-opacity flag.
//! These are all read from the shared <radiation_transport> input block and are ordering-
//! independent.  Returns the angle/group counts the caller needs for field sizing.
inline SharedParams AddSharedParams(ParameterInput *pin, StateDescriptor *materials,
                                    Params &params) {
  const bool sparse_physics = pin->GetOrAddBoolean("physics", "sparse_physics", true);
  PARTHENON_REQUIRE(!(sparse_physics), "Radiation incompatible with sparse physics.");

  ConfigOption::AddCfl(pin, params);
  ConfigOption::AddUnitUtils(pin, params);
  const bool coupling = ConfigOption::AddCouplingParams(pin, params);
  ConfigOption::AddCouplingUtils(pin, params, coupling);
  ConfigOption::AddMixFrac(pin, params);
  ConfigOption::AddOpacFloors(pin, params);
  ConfigOption::AddFixedPgenOpac(pin, params);
  SharedParams shared;
  shared.nangles = ConfigOption::AddAngularMesh(pin, params);
  shared.ngroups = ConfigOption::AddGroupStructure(materials, params);
  return shared;
}

//----------------------------------------------------------------------------------------
//! \fn void AddMaterialFields
//! \brief With separate temperatures every material absorbs and emits
//! at its own temperature.  Registers the part of the cell absorption opacity from each
//! material, ccrad::rad_absorption, and the material temperatures of the local solve,
//! ccrad::material_temperature.
inline void AddMaterialFields(StateDescriptor *materials, StateDescriptor *pkg,
                              const int ngroups) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace ccrad = cell_variables::cell_averaged::rad;
  using parthenon::SparsePool;
  Params &params = pkg->AllParams();
  if (!Materials::SeparateTemperatures(*materials)) return;

  // The material opacities are evaluated, so they cannot be fixed by the pgen
  PARTHENON_REQUIRE_THROWS(!params.Get<bool>("fixed_pgen_opac"),
                           "Radiation: fixed_pgen_opac is not supported in relaxation "
                           "mode");
  Metadata m({Metadata::Cell, Metadata::Derived, Metadata::OneCopy, Metadata::Sparse},
             std::vector<int>({ngroups}));
  auto rad_absorption = SparsePool::Make<ccrad::rad_absorption>(m, ccmat::rho::name());
  m = Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy, Metadata::Sparse});
  auto material_temperature =
      SparsePool::Make<ccrad::material_temperature>(m, ccmat::rho::name());
  for (const int matid : materials->Param<std::vector<int>>("matids")) {
    rad_absorption.Add(matid, std::vector<int>{ngroups});
    material_temperature.Add(matid);
  }
  pkg->AddSparsePool(rad_absorption);
  pkg->AddSparsePool(material_temperature);
}

} // namespace RadiationShared

#endif // RADIATION_ALGORITHMS_RADIATION_SHARED_HPP_
