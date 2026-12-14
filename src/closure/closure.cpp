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
#include <array>
#include <cmath>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <parthenon/package.hpp>

#include "closure/closure.hpp"
#include "hydro/hydro.hpp"
#include "ionization/ionization.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/pte_closure.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "resistivity/resistivity.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Closure {

namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace ccmat = cell_variables::cell_averaged::mat;
namespace cm = cell_variables::material_averaged;
using RiotLimits::MAX_MATERIALS;

//----------------------------------------------------------------------------------------
//! \fn  std::shared_ptr<StateDescriptor> Closure::Initialize
//! \brief Initializes the closure package, which decides how the materials in a cell
//! relate to one another
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin,
                                            StateDescriptor *mat_pkg) {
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

  // The relaxation times for rate.  tau_v is constant.  tau_p is a constant
  // or a per-cell model: that of Pandare et al. (2021), c_tau max_m h / c_s,m with c_tau
  // = 0.25 from Dobrev et al. (2016), or the slowest acoustic rate of layers of thickness
  // alpha_m h and impedance rho_m c_s,m (see Relax).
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
  ThermalTimeModel tau_T_model = ThermalTimeModel::constant;
  Real k0 = 0.0, thermal_time_multiplier = 1.0;
  if (thermal == Relaxation::rate) {
    const auto choice =
        pin->GetOrAddString("closure", "tau_T_model", "constant",
                            std::vector<std::string>{"constant", "conduction",
                                                     "scaled_acoustic", "scaled_pandare"},
                            "Model for the thermal relaxation time");
    if (choice == "conduction") {
      tau_T_model = ThermalTimeModel::conduction;
      k0 = pin->GetReal("closure", "k0");
      PARTHENON_REQUIRE_THROWS(k0 >= 0.0, "closure/k0 must be nonnegative");
    } else if (choice == "scaled_acoustic" || choice == "scaled_pandare") {
      const bool acoustic = choice == "scaled_acoustic";
      tau_T_model =
          acoustic ? ThermalTimeModel::scaled_acoustic : ThermalTimeModel::scaled_pandare;
      const std::string name = acoustic ? "acoustic_multiplier" : "pandare_multiplier";
      thermal_time_multiplier = pin->GetOrAddReal(
          "closure", name, 1.0, "Dimensionless thermal time multiplier");
      PARTHENON_REQUIRE_THROWS(thermal_time_multiplier > 0.0,
                               "closure/" + name + " must be positive");
    }
  }
  params.Add("tau_T_model", tau_T_model);
  params.Add("k0", k0);
  params.Add("thermal_time_multiplier", thermal_time_multiplier);
  const bool use_pandare =
      tau_p_model == TauP::pandare || tau_T_model == ThermalTimeModel::scaled_pandare;
  params.Add("c_tau", use_pandare ? pin->GetOrAddReal(
                                        "closure", "c_tau", 0.25,
                                        "Coefficient of the Pandare sound-crossing time")
                                  : Real(0.0));
  auto GetTau = [&](const std::string &name, const Relaxation x, const bool model) {
    if (x != Relaxation::rate || model) return Real(0.0);
    const Real tau = pin->GetReal("closure", name);
    PARTHENON_REQUIRE_THROWS(tau > 0.0, "closure/" + name +
                                            " must be > 0; for tau = 0 use equilibrium");
    return tau;
  };
  params.Add("tau_p", GetTau("tau_p", pressure, tau_p_model != TauP::constant));
  params.Add("tau_T",
             GetTau("tau_T", thermal, tau_T_model != ThermalTimeModel::constant));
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
  PARTHENON_REQUIRE_THROWS(pin->GetOrAddBoolean("physics", "fixed_fluid", false) ||
                               pin->GetOrAddBoolean("physics", "mhd", false) ||
                               (pin->DoesParameterExist("hydro", "riemann") &&
                                pin->GetString("hydro", "riemann") == "chllc"),
                           "closure: relaxation mode requires hydro/riemann = chllc");
  const auto &nphase = mat_pkg->Param<std::vector<int>>("h.nphase");
  for (const int nph : nphase) {
    PARTHENON_REQUIRE_THROWS(nph == 1,
                             "closure: relaxation mode does not support multiphase EOS");
  }

  params.Add("tol", pin->GetOrAddReal("closure/pressure_solver", "tol", 1.0e-13,
                                      "Tolerance on dimensionless relaxation residuals"));
  params.Add("max_iter",
             pin->GetOrAddInteger("closure/pressure_solver", "max_iter", 100,
                                  "Maximum iterations per relaxation solve attempt"));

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
//! \fn  Stage Closure::MakeStage
//! \brief Build the relaxation stage from the one-based integrator stage number.
Stage MakeStage(const parthenon::LowStorageIntegrator &integrator, int stage) {
  // Apply the register update to time itself: the saved register is at t = 0
  // in units of dt, and each derivative evaluation advances time by beta.
  Real start = 0.0;
  const int s = stage - 1;
  for (int i = 0; i < s; ++i) {
    start = integrator.gam0[i] * start + integrator.beta[i];
  }
  const Real end = integrator.gam0[s] * start + integrator.beta[s];
  return {integrator.dt,
          integrator.gam0[s],
          integrator.gam1[s],
          integrator.beta[s],
          start,
          end};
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
//! \fn  parthenon::TaskCollection Closure::FixedFluidRelaxationTasks
//! \brief Build the fixed-fluid source and relaxation tasks.
parthenon::TaskCollection
FixedFluidRelaxationTasks(Mesh *pm, Real dt,
                          std::initializer_list<RiotUtils::FixedFluidTask> sources) {
  auto relax = [](MeshData<Real> *md, Real dt) {
    return Relax(md, Stage{dt, 1.0, 0.0, 1.0, 0.0, 1.0});
  };
  return RiotUtils::FixedFluidTasks(pm, riot::container_names::u0, dt, relax, sources);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::UpdateMaterialState
//! \brief Advance alpha_m and E_m before UpdateToNextStage changes the densities.
//! Sum material volume fluxes for div u. Subtract the advected material
//! energy fluxes from the bulk energy flux to obtain the work flux.
static TaskStatus UpdateMaterialState(MeshData<Real> *umd, MeshData<Real> *u0md,
                                      const Real gam0, const Real gam1,
                                      const Real beta_dt) {
  using parthenon::X1DIR;
  using parthenon::X2DIR;
  using parthenon::X3DIR;

  auto pm = umd->GetParentPointer();
  const bool multi_d = (pm->ndim > 1);
  const bool three_d = (pm->ndim > 2);

  const std::set<parthenon::PDOpt> with_fluxes{parthenon::PDOpt::WithFluxes};
  auto v =
      riot::MakePack<ccmat::volume_fraction, ccmat::rho, ccmat::total_material_energy,
                     cm::pressure, ccbulk::total_material_energy>(umd, std::vector<int>{},
                                                                  with_fluxes);
  const auto v0 =
      riot::MakePack<ccmat::volume_fraction, ccmat::total_material_energy>(u0md);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(4);
  auto di = idx_space.GetDelta(X1DIR);
  auto dj = idx_space.GetDelta(X2DIR);
  auto dk = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        const int nmat = v.GetSize(b, ccmat::rho());

        auto material_fluxes = [&](int m) {
          return std::array{RiotLoop::make_sparse_flux_pack_view(idx_range, v, X1DIR, m),
                            RiotLoop::make_sparse_flux_pack_view(idx_range, v, X2DIR, m),
                            RiotLoop::make_sparse_flux_pack_view(idx_range, v, X3DIR, m)};
        };
        // Inflow minus outflow, in the same order as sparse_update::UpdateToNextStage.
        auto flux_difference = [&](const auto &f, auto field, auto kji, int k, int j,
                                   int i) {
          const Real dx =
              Kokkos::fma(coords.FaceArea<X1DIR>(k, j, i), f[0](field, kji), Real(0)) -
              Kokkos::fma(coords.FaceArea<X1DIR>(k, j, i + 1), f[0](field, kji + di),
                          Real(0));
          Real dy = 0.;
          if (multi_d) {
            dy = Kokkos::fma(coords.FaceArea<X2DIR>(k, j, i), f[1](field, kji), Real(0)) -
                 Kokkos::fma(coords.FaceArea<X2DIR>(k, j + 1, i), f[1](field, kji + dj),
                             Real(0));
          }
          Real dudt = dx + dy;
          if (three_d) {
            dudt +=
                Kokkos::fma(coords.FaceArea<X3DIR>(k, j, i), f[2](field, kji), Real(0)) -
                Kokkos::fma(coords.FaceArea<X3DIR>(k + 1, j, i), f[2](field, kji + dk),
                            Real(0));
          }
          return dudt;
        };

        // Stage sums. ndivw holds the material flux sum until we subtract it below.
        auto ndivu = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto ndivw = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto rsum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto psum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          ndivu(kji) = 0.0;
          ndivw(kji) = 0.0;
          rsum(kji) = 0.0;
          psum(kji) = 0.0;
        });
        idx_range.TeamBarrier();
        for (int m = 0; m < nmat; m++) {
          auto u = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          auto f = material_fluxes(m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            ndivu(kji) +=
                ivol * flux_difference(f, ccmat::volume_fraction(), kji, k, j, i);
            ndivw(kji) +=
                flux_difference(f, ccmat::total_material_energy(), kji, k, j, i);
            rsum(kji) += u(ccmat::rho(), kji);
            psum(kji) += u(ccmat::volume_fraction(), kji) * u(cm::pressure(), kji);
          });
          idx_range.TeamBarrier();
        }
        const std::array bulk_flux{RiotLoop::make_flux_pack_view(idx_range, v, X1DIR),
                                   RiotLoop::make_flux_pack_view(idx_range, v, X2DIR),
                                   RiotLoop::make_flux_pack_view(idx_range, v, X3DIR)};
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          const Real ivol = 1.0 / coords.CellVolume(k, j, i);
          const Real bulk =
              flux_difference(bulk_flux, ccbulk::total_material_energy(), kji, k, j, i);
          ndivw(kji) = ivol * (bulk - ndivw(kji));
        });
        idx_range.TeamBarrier();

        for (int m = 0; m < nmat; m++) {
          auto u = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          auto u0 = RiotLoop::make_sparse_pack_view(idx_range, v0, m);
          auto f = material_fluxes(m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            const Real da = flux_difference(f, ccmat::volume_fraction(), kji, k, j, i);
            const Real de =
                flux_difference(f, ccmat::total_material_energy(), kji, k, j, i);
            Real &a = u(ccmat::volume_fraction(), kji);
            Real &energy = u(ccmat::total_material_energy(), kji);
            const Real y = u(ccmat::rho(), kji) / rsum(kji);
            const Real l_alpha = ivol * da - a * ndivu(kji);
            const Real l_energy =
                ivol * de + y * ndivw(kji) +
                (a * u(cm::pressure(), kji) - y * psum(kji)) * ndivu(kji);
            a = gam0 * a + gam1 * u0(ccmat::volume_fraction(), kji) + beta_dt * l_alpha;
            energy = gam0 * energy + gam1 * u0(ccmat::total_material_energy(), kji) +
                     beta_dt * l_energy;
          });
        }
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AccumulateCellDelta
//! \brief Adds the change of alpha_m and E_m over the stage to ccbulk::cell_delta, after
//! UpdateToNextStage has set it from the other fields and the material sources are in.
TaskStatus AccumulateCellDelta(MeshData<Real> *umd, MeshData<Real> *u0md) {
  auto pm = umd->GetParentPointer();
  if (!pm->packages.Get("riot")->Param<bool>("sparse_physics"))
    return TaskStatus::complete;
  auto v = riot::MakePack<ccmat::volume_fraction, ccmat::total_material_energy>(umd);
  const auto v0 =
      riot::MakePack<ccmat::volume_fraction, ccmat::total_material_energy>(u0md);
  auto delta = riot::MakePack<ccbulk::cell_delta>(umd);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto vd = RiotLoop::make_var_view(idx_range, delta, 0);
        for (int n = v.GetLowerBound(b); n <= v.GetUpperBound(b); n++) {
          auto u = RiotLoop::make_var_view(idx_range, v, n);
          auto u0 = RiotLoop::make_var_view(idx_range, v0, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            vd(kji) += std::abs(u(kji) - u0(kji)) / (std::abs(u(kji)) + 1.0);
          });
          idx_range.TeamBarrier();
        }
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Apply
//! \brief Deposit the change in bulk internal energy from radiation into E_m.
//! Use each material's EOS energy change at fixed density, then distribute
//! the residual by heat capacity or, if its sum is nonpositive, by mass.
template <typename MaterialTemperature>
void Apply(MeshData<Real> *md, IndexDomain domain) {
  using closure_impl::LocalEosIndexer;

  auto pm = md->GetParentPointer();
  if (!RelaxationMode(pm)) {
    ApplyPTE(md, domain);
    return;
  }
  auto &materials = pm->packages.Get("materials");
  auto &eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  auto &eos_from_matid = materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v =
      riot::MakePack<ccmat::total_material_energy, ccmat::rho, ccmat::internal_energy,
                     cm::rho, cm::temperature, MaterialTemperature, cm::lr_cache,
                     cm::lT_cache, cm::ionization_zbar, ccbulk::internal_energy>(md);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return;
  using LambdaIndexer_t = RiotEOS::LambdaIndexerMultiCoord<decltype(v)>;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space =
      lt::GetIndexSpace(domain, 0, nblocks, md, parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          auto S = [&](const int m) -> Real & {
            return v(b, ccmat::total_material_energy(m), k, j, i);
          };

          // The change, summed in the order of the derived fill so that it is zero when
          // nothing changed
          std::array<int, MAX_MATERIALS> slice;
          int n = 0;
          Real usum = 0.0;
          for (int m = 0; m < nmat; m++) {
            usum += v(b, ccmat::internal_energy(m), k, j, i);
            if (v(b, ccmat::rho(m), k, j, i) > 0.0) slice[n++] = m;
          }
          const Real dE = pv(ccbulk::internal_energy(), kji) - usum;
          if (n == 0) return;
          if (n == 1) {
            S(slice[0]) += dE;
            return;
          }

          if (dE == 0.0) {
            bool exchanged_energy = false;
            for (int s = 0; s < n; ++s) {
              const int m = slice[s];
              exchanged_energy |= v(b, MaterialTemperature(m), k, j, i) !=
                                  v(b, cm::temperature(m), k, j, i);
            }
            if (!exchanged_energy) return;
          }

          // The energies of the local solve and the heat capacities at T_m^rad
          LocalEosIndexer<RiotEOS::EOS> eos_c(slice.data(), eos_map.data(), eos);
          LambdaIndexer_t lambda_c(v, slice.data(), b, k, j, i);
          MaterialArray s_s, c_s;
          Real ssum = 0.0, csum = 0.0;
          for (int s = 0; s < n; s++) {
            const int m = slice[s];
            const Real rhob = v(b, ccmat::rho(m), k, j, i);
            const Real rho = v(b, cm::rho(m), k, j, i);
            const Real T0 = v(b, cm::temperature(m), k, j, i);
            const Real T1 = v(b, MaterialTemperature(m), k, j, i);
            const Real e0 =
                eos_c[s].InternalEnergyFromDensityTemperature(rho, T0, lambda_c[s]);
            const Real e1 =
                eos_c[s].InternalEnergyFromDensityTemperature(rho, T1, lambda_c[s]);
            s_s[s] = (T1 == T0) ? 0.0 : rhob * (e1 - e0);
            c_s[s] =
                rhob * eos_c[s].SpecificHeatFromDensityTemperature(rho, T1, lambda_c[s]);
            ssum += s_s[s];
            csum += c_s[s];
          }
          // The rest by C_m, or by mass if those fail
          if (!(csum > 0.0)) {
            csum = 0.0;
            for (int s = 0; s < n; s++) {
              c_s[s] = v(b, ccmat::rho(slice[s]), k, j, i);
              csum += c_s[s];
            }
          }
          const Real rest = dE - ssum;
          for (int s = 0; s < n; s++)
            S(slice[s]) += s_s[s] + rest * c_s[s] / csum;
        });
      });
}

template void
Apply<cell_variables::cell_averaged::rad::material_temperature>(MeshData<Real> *,
                                                                IndexDomain);
template void
Apply<RadiationDiffusion::MultiGroupVars::material_temperature>(MeshData<Real> *,
                                                                IndexDomain);

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::BulkKineticEnergy
//! \brief Specific kinetic energy at the bulk velocity.
template <typename View, typename Index>
KOKKOS_INLINE_FUNCTION static Real BulkKineticEnergy(const View &pv, Index kji) {
  return 0.5 * (SQR(pv(ccbulk::velocity(0), kji)) + SQR(pv(ccbulk::velocity(1), kji)) +
                SQR(pv(ccbulk::velocity(2), kji)));
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AddMaterialSources
//! \brief Apply reaction sources after UpdateToNextStage updates rhobar_m.
//! Subtract kinetic and reactant terms from the bulk source to recover the
//! product energy. Share it by updated mass times the initial specific heat
//! for equal first-order temperature changes, falling back to mass weights.
TaskStatus AddMaterialSources(MeshData<Real> *umd, MeshData<Real> *src,
                              const Real beta_dt) {
  auto v = riot::MakePack<ccmat::rho, ccmat::total_material_energy, cm::specific_heat,
                          ccbulk::velocity>(umd);
  auto vs = riot::MakePack<ccmat::rho, ccmat::total_material_energy,
                           ccbulk::total_material_energy>(src);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto pvs = RiotLoop::make_pack_view(idx_range, vs);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          // Use the updated mass. Keep all four source sums local to the cell.
          auto rhobar = [&](const int m) { return v(b, ccmat::rho(m), k, j, i); };
          auto c = [&](const int m) {
            return rhobar(m) * v(b, cm::specific_heat(m), k, j, i);
          };
          auto react = [&](const int m) {
            return vs(b, ccmat::total_material_energy(m), k, j, i);
          };
          const Real ke = BulkKineticEnergy(pv, kji);
          Real gsum = 0.0, rsum = 0.0, csum = 0.0, msum = 0.0;
          for (int m = 0; m < nmat; m++) {
            gsum += vs(b, ccmat::rho(m), k, j, i);
            rsum += react(m);
            csum += c(m);
            msum += std::max(rhobar(m), 0.0);
          }
          // sum Gamma^+, the energy the products deposit, shared by rhobar_m c_v,m, else
          // by mass
          const Real deposit =
              pvs(ccbulk::total_material_energy(), kji) - ke * gsum - rsum;
          const bool use_c = csum > 0.0;
          for (int m = 0; m < nmat; m++) {
            const Real w =
                use_c ? c(m) / csum
                      : (msum > 0.0 ? std::max(rhobar(m), 0.0) / msum : 1.0 / nmat);
            v(b, ccmat::total_material_energy(m), k, j, i) +=
                beta_dt * (ke * vs(b, ccmat::rho(m), k, j, i) + react(m) + w * deposit);
          }
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AddMaterialEnergySources
//! \brief Add material work from gravity or strength after UpdateToNextStage.
//! Bulk energy is reconstructed from the material energies.
TaskStatus AddMaterialEnergySources(MeshData<Real> *umd, MeshData<Real> *src,
                                    const Real beta_dt) {
  auto v = riot::MakePack<ccmat::total_material_energy>(umd);
  auto vs = riot::MakePack<ccmat::total_material_energy>(src);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;
  PARTHENON_REQUIRE(vs.GetNBlocks() == nblocks,
                    "AddMaterialEnergySources: source pack does not match the state");

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::total_material_energy());
        for (int m = 0; m < nmat; m++) {
          auto energy =
              RiotLoop::make_var_view(idx_range, v, ccmat::total_material_energy(m));
          auto source =
              RiotLoop::make_var_view(idx_range, vs, ccmat::total_material_energy(m));
          RiotLoop::inner(idx_range,
                          [&](const auto kji) { energy(kji) += beta_dt * source(kji); });
        }
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AddMagneticWork
//! \brief After the bulk energy and face field updates, share the remaining magnetic
//! work by mass so that sum E_m = E - B^2/2 in each cell.
TaskStatus AddMagneticWork(MeshData<Real> *umd) {
  Hydro::FaceToCellB(umd, IndexDomain::interior);
  auto v = riot::MakePack<ccmat::rho, ccmat::total_material_energy,
                          ccbulk::total_material_energy, ccbulk::bfield>(umd);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(2);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto excess = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto msum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          excess(kji) =
              -pv(ccbulk::total_material_energy(), kji) +
              0.5 * (SQR(pv(ccbulk::bfield(0), kji)) + SQR(pv(ccbulk::bfield(1), kji)) +
                     SQR(pv(ccbulk::bfield(2), kji)));
          msum(kji) = 0.0;
        });
        idx_range.TeamBarrier();
        for (int m = 0; m < nmat; m++) {
          auto pv_m = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            excess(kji) += pv_m(ccmat::total_material_energy(), kji);
            msum(kji) += std::max(pv_m(ccmat::rho(), kji), 0.0);
          });
          idx_range.TeamBarrier();
        }
        for (int m = 0; m < nmat; m++) {
          auto pv_m = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real y = (msum(kji) > 0.0)
                               ? std::max(pv_m(ccmat::rho(), kji), 0.0) / msum(kji)
                               : 1.0 / nmat;
            pv_m(ccmat::total_material_energy(), kji) -= y * excess(kji);
          });
        }
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Closure::AddMaterialUpdateTasks
//! \brief Advance material volumes and energies using the stage densities.
parthenon::TaskID AddMaterialUpdateTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID before_update,
                                         parthenon::TaskID &field_deps,
                                         MeshData<Real> *umd, MeshData<Real> *u0md,
                                         Real gam0, Real gam1, Real beta_dt,
                                         bool do_explicit_resistivity) {
  auto update =
      tl.AddTask(before_update, UpdateMaterialState, umd, u0md, gam0, gam1, beta_dt);
  if (do_explicit_resistivity) {
    // The correction reads the stage magnetic field before UpdateFaceFields.
    update = tl.AddTask(update, Resistivity::ExplicitCorrection, umd, beta_dt);
    field_deps = update;
  }
  return update;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Closure::AddMaterialSourceTasks
//! \brief Apply the stage sources to the material energies, then record the cell delta.
parthenon::TaskID AddMaterialSourceTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID update,
                                         parthenon::TaskID update_b, MeshData<Real> *umd,
                                         MeshData<Real> *u0md, int partition,
                                         Real beta_dt) {
  auto *pm = umd->GetParentPointer();
  const auto &packages = pm->packages.AllPackages();
  // Each source writes the same material energies.
  auto add_source = [&](const char *name, auto &task) {
    const auto pkg = packages.find(name);
    if (pkg == packages.end()) return;
    auto *dudt =
        RiotUtils::GetOrAddSubsetPartition(pm, pkg->second, "dudt", partition).get();
    update = tl.AddTask(update, task, umd, dudt, beta_dt);
  };
  add_source("TNBurn", AddMaterialSources);
  add_source("gravity", AddMaterialEnergySources);
  add_source("strength", AddMaterialEnergySources);
  add_source("laser", Ionization::AddSourcesToMaterials);
  if (!update_b.empty()) {
    update = tl.AddTask(update | update_b, AddMagneticWork, umd);
  }
  return tl.AddTask(update, AccumulateCellDelta, umd, u0md);
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::SeedState
//! \brief Initialize E_m after problem generation, skipping restarts.
//! Without initial PTE, keep the energies set by the regions. Masked
//! materials lose their energy and any separately evolved momentum.
void SeedState(MeshBlock *pmb, ParameterInput *pin) {
  const bool apply_closure = pin->GetOrAddBoolean("regions", "apply_closure", true);
  auto pmbd = pmb->meshblock_data.Get();
  parthenon::BlockList_t block_list{pmbd->GetBlockSharedPointer()};
  MeshData<Real> md_block("SeedState::temp", block_list, pmbd->GetMeshPointer());
  md_block.GetBlockData(0) = pmbd;
  auto md = &md_block;
  if (apply_closure) {
    Multiphysics::FillInteriorDerivedFromBulk(md);
    ApplyPTE(md, IndexDomain::interior);
    Multiphysics::PostCommsFillDerivedBulk(md);
  }

  auto v = riot::MakePack<ccmat::total_material_energy, ccmat::rho, cm::sie,
                          ccbulk::velocity, ccmat::momentum>(md);
  const bool has_material_momenta = MaterialVelocities(pin);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return;
  // Preserve the host memory sweep, including inter-row ghosts in this block.
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        for (int m = 0; m < nmat; m++) {
          auto pv_m = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real ke = BulkKineticEnergy(pv, kji);
            const Real rhobar = pv_m(ccmat::rho(), kji);
            if (apply_closure) {
              pv_m(ccmat::total_material_energy(), kji) =
                  rhobar * (pv_m(cm::sie(), kji) + ke);
            } else if (rhobar == 0.0) {
              pv_m(ccmat::total_material_energy(), kji) = 0.0;
            }
            if (has_material_momenta && rhobar == 0.0) {
              for (int d = 0; d < 3; d++)
                pv_m(ccmat::momentum(d), kji) = 0.0;
            }
          });
        }
      });
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::MaskMaterialMomentumAndFillVelocity
//! \brief Return the kinetic energy per unit material mass after applying the cell mask.
template <typename MaterialView, typename Index>
KOKKOS_INLINE_FUNCTION static Real
MaskMaterialMomentumAndFillVelocity(const MaterialView &pv_m, Index kji, Real mask,
                                    Real rhobar) {
  Real ke = 0.0;
  for (int d = 0; d < 3; ++d) {
    Real &momentum = pv_m(ccmat::momentum(d), kji);
    momentum *= mask;
    const Real velocity = mask > 0.0 ? momentum / rhobar : 0.0;
    pv_m(cm::velocity(d), kji) = velocity;
    ke += 0.5 * velocity * velocity;
  }
  return ke;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::PostCommsFillDerivedMaterial
//! \brief Normalize volumes, mask trace materials and recover primitives, including
//! ghosts. Use material velocities when evolved separately. With ionization, subtract the
//! electron share before evaluating the ion EOS. Temperature and specific heat are ion
//! values. Pressure, bulk modulus and internal energy are totals.
void PostCommsFillDerivedMaterial(MeshData<Real> *md) {
  using RiotEOS::EOS_Array_t;
  auto pm = md->GetParentPointer();

  auto &materials = pm->packages.Get("materials");
  const auto &eos = materials->Param<EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");

  auto &hydro = pm->packages.Get("hydro");
  const Real mass_frac_thresh = hydro->Param<Real>("mass_frac_thresh");
  const Real vol_frac_thresh = hydro->Param<Real>("vol_frac_thresh");

  // The electrons, with ionization
  const bool electrons = pm->packages.Get("riot")->Param<bool>("do_ionization");
  EOS_Array_t electron_eos;
  parthenon::ParArray1D<int> nphase;
  Real Te_root_tol = 0.0;
  if (electrons) {
    electron_eos = materials->Param<EOS_Array_t>("d.d.electron_EOS");
    nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
    Te_root_tol = pm->packages.Get("ionization")->Param<Real>("Te_root_tol");
  }

  auto v = riot::MakePack<
      ccmat::total_material_energy, ccmat::rho, ccmat::volume_fraction,
      ccmat::internal_energy, cm::rho, cm::sie, cm::internal_energy, cm::temperature,
      cm::pressure, cm::bulk_modulus, cm::specific_heat, cm::lr_cache, cm::lT_cache,
      cm::ionization_zbar, ccbulk::rho, ccbulk::momentum, ccbulk::velocity,
      ccbulk::internal_energy, ccbulk::total_material_energy, ccbulk::pressure,
      ccbulk::bulk_modulus, ccbulk::temperature, ccmat::electron_internal_energy,
      cm::electron_sie, cm::electron_internal_energy, ccbulk::electron_internal_energy,
      ccbulk::electron_temperature, ccbulk::electron_pressure,
      ccbulk::electron_bulk_modulus, ccbulk::electron_gruneisen_parameter,
      ccmat::momentum, cm::velocity, ccbulk::bfield>(md);
  if (v.GetNBlocks() == 0) return;
  // With MHD the bulk total energy also holds the magnetic energy, which E_m does not
  const bool do_mhd = pm->packages.Get("hydro")->Param<bool>("do_mhd");
  if (do_mhd) Hydro::FaceToCellB(md, IndexDomain::entire);
  const bool has_material_momenta = MaterialVelocities(pm);

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, v.GetNBlocks(), md,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(2);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto vfrac_sum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto heat_sum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        const int nmat = v.GetSize(b, ccmat::rho());

        // Renormalize alpha and recompute the bulk density
        Multiphysics::derived::RenormalizeVolumeFractions(idx_range, v, b, nmat,
                                                          vol_frac_thresh, vfrac_sum);

        // Mask materials below the mass and volume fraction thresholds, and evaluate the
        // material primitives
        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            Real &alpha = pv_n(ccmat::volume_fraction(), kji);
            Real &rhobar = pv_n(ccmat::rho(), kji);
            Real &energy = pv_n(ccmat::total_material_energy(), kji);
            const Real mask = Multiphysics::derived::MaterialMask(
                pv, pv_n, kji, mass_frac_thresh, vol_frac_thresh);
            alpha *= mask;
            rhobar *= mask;
            energy *= mask;
            pv_n(cm::rho(), kji) = mask > 0.0 ? rhobar / alpha : 0.0;
            const Real ke =
                has_material_momenta
                    ? MaskMaterialMomentumAndFillVelocity(pv_n, kji, mask, rhobar)
                    : BulkKineticEnergy(pv, kji);
            pv_n(cm::sie(), kji) = (mask > 0.0) ? energy / rhobar - ke : 0.0;
          });
        }
        idx_range.TeamBarrier();

        // The electron temperature and shares, and the electron pressure and bulk modulus
        // of each material, which the ion ones are added to below
        if (electrons) {
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            std::array<int, MAX_MATERIALS> slice;
            MaterialArray rhobar_s, alpha_s, s_s;
            int ns = 0;
            for (int n = 0; n < nmat; n++) {
              v(b, cm::electron_sie(n), k, j, i) = 0.0;
              v(b, cm::electron_internal_energy(n), k, j, i) = 0.0;
              v(b, ccmat::electron_internal_energy(n), k, j, i) = 0.0;
              v(b, cm::pressure(n), k, j, i) = 0.0;
              v(b, cm::bulk_modulus(n), k, j, i) = 0.0;
              if (v(b, ccmat::rho(n), k, j, i) > 0.0) {
                slice[ns] = n;
                rhobar_s[ns] = v(b, ccmat::rho(n), k, j, i);
                alpha_s[ns] = v(b, ccmat::volume_fraction(n), k, j, i);
                ns++;
              }
            }
            closure_impl::LocalEosIndexer<RiotEOS::EOS> eos_e(
                slice.data(), eos_map.data(), electron_eos);
            RiotEOS::LambdaIndexerMultiCoord<decltype(v)> lambda(v, slice.data(), b, k, j,
                                                                 i);
            Real &T_e = pv(ccbulk::electron_temperature(), kji);
            T_e = ElectronShares(ns, eos_e, lambda, rhobar_s.data(), alpha_s.data(),
                                 pv(ccbulk::electron_internal_energy(), kji), T_e,
                                 pv(ccbulk::temperature(), kji), Te_root_tol, s_s.data());
            Real p_e = 0.0, K_e = 0.0, Gamma_e = 0.0;
            for (int q = 0; q < ns; q++) {
              const int n = slice[q];
              const Real rho_m = rhobar_s[q] / alpha_s[q];
              const Real sie_e = s_s[q] / rhobar_s[q];
              v(b, cm::electron_sie(n), k, j, i) = sie_e;
              v(b, cm::electron_internal_energy(n), k, j, i) = rho_m * sie_e;
              v(b, ccmat::electron_internal_energy(n), k, j, i) = s_s[q];
              v(b, cm::pressure(n), k, j, i) =
                  eos_e[q].PressureFromDensityTemperature(rho_m, T_e, lambda[q]);
              v(b, cm::bulk_modulus(n), k, j, i) =
                  eos_e[q].BulkModulusFromDensityTemperature(rho_m, T_e, lambda[q]);
              p_e += alpha_s[q] * v(b, cm::pressure(n), k, j, i);
              K_e += alpha_s[q] * v(b, cm::bulk_modulus(n), k, j, i);
              Gamma_e += alpha_s[q] * eos_e[q].GruneisenParamFromDensityTemperature(
                                          rho_m, T_e, lambda[q]);
            }
            pv(ccbulk::electron_pressure(), kji) = p_e;
            pv(ccbulk::electron_bulk_modulus(), kji) = K_e;
            pv(ccbulk::electron_gruneisen_parameter(), kji) = Gamma_e;
          });
          idx_range.TeamBarrier();
        }

        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          const int mat_id = v(b, ccmat::rho(n)).sparse_id;
          const int phase_id = v(b, ccmat::rho(n)).v;
          auto &eosm = eos(eos_from_matid(mat_id) + phase_id);
          auto eosmloop = [&](const auto &eosm_c) {
            RiotLoop::inner(idx_range, [&](const auto kji) {
              RiotEOS::LambdaIndexerSingle lambda(pv_n, kji);
              const Real rho_val = pv_n(cm::rho(), kji);
              const Real sie = pv_n(cm::sie(), kji);
              const bool present = (rho_val > 0.0);
              // The ion part, and the electron pressure and bulk modulus set above
              const Real sie_i = electrons ? sie - pv_n(cm::electron_sie(), kji) : sie;
              const Real p_e = electrons ? pv_n(cm::pressure(), kji) : 0.0;
              const Real K_e = electrons ? pv_n(cm::bulk_modulus(), kji) : 0.0;
              Real p = 0.0, K = 0.0;
              if (present) {
                p = eosm_c.PressureFromDensityInternalEnergy(rho_val, sie_i, lambda);
                K = eosm_c.BulkModulusFromDensityInternalEnergy(rho_val, sie_i, lambda);
              }
              pv_n(cm::pressure(), kji) = electrons ? p + p_e : p;
              pv_n(cm::bulk_modulus(), kji) = electrons ? K + K_e : K;
              pv_n(cm::temperature(), kji) =
                  present ? eosm_c.TemperatureFromDensityInternalEnergy(rho_val, sie_i,
                                                                        lambda)
                          : 0.0;
              pv_n(cm::specific_heat(), kji) =
                  present ? eosm_c.SpecificHeatFromDensityInternalEnergy(rho_val, sie_i,
                                                                         lambda)
                          : 0.0;
              pv_n(ccmat::internal_energy(), kji) = pv_n(ccmat::rho(), kji) * sie;
              pv_n(cm::internal_energy(), kji) = rho_val * sie;
            });
          };
          eosm.EvaluateDevice(eosmloop);
        }
        idx_range.TeamBarrier();

        // Bulk sums: those of pte mode, then the total energy, pressure and the heat
        // capacity weighted temperature
        Multiphysics::derived::SumBulk(idx_range, v, nmat);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv(ccbulk::total_material_energy(), kji) = 0.0;
          pv(ccbulk::pressure(), kji) = 0.0;
          pv(ccbulk::temperature(), kji) = 0.0;
          heat_sum(kji) = 0.0;
          if (has_material_momenta) {
            for (int d = 0; d < 3; ++d)
              pv(ccbulk::momentum(d), kji) = 0.0;
          }
        });
        idx_range.TeamBarrier();
        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real alpha = pv_n(ccmat::volume_fraction(), kji);
            const Real heat = pv_n(ccmat::rho(), kji) * pv_n(cm::specific_heat(), kji);
            pv(ccbulk::total_material_energy(), kji) +=
                pv_n(ccmat::total_material_energy(), kji);
            pv(ccbulk::pressure(), kji) += alpha * pv_n(cm::pressure(), kji);
            pv(ccbulk::temperature(), kji) += heat * pv_n(cm::temperature(), kji);
            heat_sum(kji) += heat;
            if (has_material_momenta) {
              for (int d = 0; d < 3; ++d)
                pv(ccbulk::momentum(d), kji) += pv_n(ccmat::momentum(d), kji);
            }
          });
          idx_range.TeamBarrier();
        }
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv(ccbulk::temperature(), kji) /= heat_sum(kji);
          if (do_mhd) {
            pv(ccbulk::total_material_energy(), kji) +=
                0.5 * (SQR(pv(ccbulk::bfield(0), kji)) + SQR(pv(ccbulk::bfield(1), kji)) +
                       SQR(pv(ccbulk::bfield(2), kji)));
          }
          if (has_material_momenta) {
            const Real irho = 1.0 / (pv(ccbulk::rho(), kji) + 1.e-100);
            for (int d = 0; d < 3; ++d)
              pv(ccbulk::velocity(d), kji) = pv(ccbulk::momentum(d), kji) * irho;
          } else {
            Multiphysics::derived::SyncBulkMomentum(pv, kji);
          }
        });
      });

  // Recompute the electron pseudo-entropy from the electron internal energy, as in pte
  // mode
  if (electrons) {
    Ionization::ConvertElectronEnergyEntropyWork(
        md, Ionization::EntropyDirection::ToEntropy, IndexDomain::entire);
  }
}

} // namespace Closure
