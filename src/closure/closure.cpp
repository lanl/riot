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
#include <type_traits>
#include <vector>

#include <parthenon/package.hpp>

#include "closure/closure.hpp"
#include "closure/pte_closure.hpp"
#include "hydro/hydro.hpp"
#include "ionization/ionization.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "multiphysics/fill_shared_derived.hpp"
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
//! \brief Read the pressure and thermal relaxation settings.
Model::Model(ParameterInput *pin) {
  auto read = [&](const std::string &name) {
    const auto choice =
        pin->GetOrAddString("closure", name, "equilibrium",
                            std::vector<std::string>{"equilibrium", "rate", "frozen"},
                            "Relaxation of " + name + " between materials");
    if (choice == "rate") return Relaxation::rate;
    if (choice == "frozen") return Relaxation::frozen;
    return Relaxation::equilibrium;
  };
  pressure = read("pressure");
  thermal = read("thermal");
  schedule = pin->GetOrAddString("closure", "schedule", "stage",
                                 std::vector<std::string>{"stage", "cycle"},
                                 "Apply the closure after every stage, split task and "
                                 "remesh, or once a cycle") == "cycle"
                 ? Schedule::cycle
                 : Schedule::stage;
}

//----------------------------------------------------------------------------------------
//! \fn  std::shared_ptr<StateDescriptor> Closure::Initialize
//! \brief Validate the model against the materials and configure the relaxation rates.
std::shared_ptr<StateDescriptor>
Initialize(ParameterInput *pin, const StateDescriptor &materials, const Model &model) {
  auto closure = std::make_shared<StateDescriptor>("closure");
  Params &params = closure->AllParams();
  const auto pressure = model.pressure;
  const auto thermal = model.thermal;
  params.Add("pressure", pressure);
  params.Add("thermal", thermal);
  const auto mode =
      pressure == Relaxation::equilibrium && thermal == Relaxation::equilibrium
          ? Mode::pte
          : Mode::relaxation;
  params.Add("mode", mode);
  params.Add("schedule", model.schedule);
  params.Add("cycle_dt", Real(0.0), Params::Mutability::Restart);
  // The exchange terms of the material volume and energy equations
  closure->RegisterMeshDataSubset("dudt", RiotUtils::MakePackageDudtRequirements(
                                              {ccmat::volume_fraction::name(),
                                               ccmat::total_material_energy::name()}));
  if (mode == Mode::pte) return closure;

  // The pressure relaxation time tau_p is a constant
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

  // With ionization the electron--ion coupling is the thermal relaxation of the ion
  // temperatures: they exchange heat through the common electrons.  A tau_T would add a
  // second channel.
  PARTHENON_REQUIRE_THROWS(!pin->GetOrAddBoolean("physics", "ionization", false) ||
                               thermal == Relaxation::frozen,
                           "closure: with physics/ionization, closure/thermal must be "
                           "frozen; the electron-ion coupling relaxes the ion "
                           "temperatures");

  params.Add("tol", pin->GetOrAddReal("closure/pressure_solver", "tol", 1.0e-13,
                                      "Tolerance on dimensionless relaxation residuals"));
  params.Add("max_iter",
             pin->GetOrAddInteger("closure/pressure_solver", "max_iter", 100,
                                  "Maximum iterations per relaxation solve attempt"));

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
//! \brief Applies the PTE closure over the interior, before communication
void ApplyPTE(MeshData<Real> *md) {
  const bool use_general_pte =
      md->GetParentPointer()->packages.Get("materials")->Param<bool>("use_general_pte");
  if (use_general_pte) {
    ApplyMixedCellClosure(md);
  } else {
    ApplyIdealGasClosure(md);
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::RelaxInstantly
void RelaxInstantly(MeshData<Real> *md) {
  auto pm = md->GetParentPointer();
  if (RelaxationMode(pm) && !OncePerCycle(pm)) Relax(md, Stage{});
}

static Stage Duration(const Real dt) {
  return (dt > 0.0) ? Stage{dt, 1.0, 0.0, 1.0, 0.0, 1.0} : Stage{};
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::RelaxCycle
void RelaxCycle(MeshData<Real> *md, const Real dt) {
  if (RelaxationMode(md->GetParentPointer())) Relax(md, Duration(dt));
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Closure::AddStageTask
parthenon::TaskID AddStageTask(parthenon::TaskList &tl, parthenon::TaskID dep,
                               MeshData<Real> *md, const Stage &stage) {
  auto pm = md->GetParentPointer();
  if (!RelaxationMode(pm) || OncePerCycle(pm)) return dep;
  return tl.AddTask(dep, Relax, md, stage);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Closure::AddPostSplitTask
//! \brief Relax over relaxation_dt. A zero-duration stage keeps cleanup and instantaneous
//! constraints active.
parthenon::TaskID AddPostSplitTask(parthenon::TaskList &tl, parthenon::TaskID dep,
                                   MeshData<Real> *md, Real relaxation_dt) {
  return AddStageTask(tl, dep, md, Duration(relaxation_dt));
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::ExchangeSource
//! \brief The exchange terms of alpha_m and E_m from the incoming stage state and the
//! corrected fluxes: the compression -alpha_m div u, the mass share of the work flux
//! divergence, and the pdV exchange. The stage update adds the flux divergences. When E_m
//! holds the ion energy alone, the work excludes the electron energy flux and the
//! electron pdV source S_e of u_e (read from ion_src), and the pdV exchange uses the ion
//! pressures p_m - p_e,m, with p_e,m as the derived fill evaluated it, so that
//! sum_m E_m + u_e sees the bulk work.
template <bool mhd>
static TaskStatus ExchangeSource(MeshData<Real> *umd, MeshData<Real> *u0md,
                                 MeshData<Real> *src, MeshData<Real> *ion_src,
                                 const Real gamma0, const Real gamma1,
                                 const Real beta_dt_stage) {
  namespace ffbulk = face_variables::face_averaged::bulk;
  using parthenon::X1DIR;
  using parthenon::X2DIR;
  using parthenon::X3DIR;

  auto pm = umd->GetParentPointer();
  const bool multi_d = (pm->ndim > 1);
  const bool three_d = (pm->ndim > 2);
  const bool do_ionization = pm->packages.Get("riot")->Param<bool>("do_ionization");

  const std::set<parthenon::PDOpt> with_fluxes{parthenon::PDOpt::WithFluxes};
  auto v =
      riot::MakePack<ccmat::volume_fraction, ccmat::rho, ccmat::total_material_energy,
                     cm::pressure, cm::electron_pressure, ccbulk::total_energy,
                     ccbulk::electron_internal_energy, ccbulk::bfield,
                     ccbulk::magnetic_energy, ffbulk::bfield>(
          umd, std::vector<int>{}, with_fluxes);
  const auto v0 = riot::MakePack<ffbulk::bfield, ccbulk::magnetic_energy>(u0md);
  auto vs = riot::MakePack<ccmat::volume_fraction, ccmat::total_material_energy>(src);
  // Without ion energies the closure dudt stands in; S_e is then never read
  const auto ve =
      riot::MakePack<ccbulk::electron_internal_energy>(do_ionization ? ion_src : src);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt =
      std::conditional_t<mhd, RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>,
                         RiotUtils::LoopType<>>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(4);
  auto di = idx_space.GetDelta(X1DIR);
  auto dj = idx_space.GetDelta(X2DIR);
  auto dk = idx_space.GetDelta(X3DIR);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const typename lt::idx_range_t &idx_range, const int b) {
        const Real gam0 = gamma0, gam1 = gamma1, beta_dt = beta_dt_stage;
        [[maybe_unused]] auto pv0 = RiotLoop::make_pack_view(idx_range, v0);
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
          const Real dx = Kokkos::fma(coords.template FaceArea<X1DIR>(k, j, i),
                                      f[0](field, kji), Real(0)) -
                          Kokkos::fma(coords.template FaceArea<X1DIR>(k, j, i + 1),
                                      f[0](field, kji + di), Real(0));
          Real dy = 0.;
          if (multi_d) {
            dy = Kokkos::fma(coords.template FaceArea<X2DIR>(k, j, i), f[1](field, kji),
                             Real(0)) -
                 Kokkos::fma(coords.template FaceArea<X2DIR>(k, j + 1, i),
                             f[1](field, kji + dj), Real(0));
          }
          Real dudt = dx + dy;
          if (three_d) {
            dudt += Kokkos::fma(coords.template FaceArea<X3DIR>(k, j, i),
                                f[2](field, kji), Real(0)) -
                    Kokkos::fma(coords.template FaceArea<X3DIR>(k + 1, j, i),
                                f[2](field, kji + dk), Real(0));
          }
          return dudt;
        };

        // Accumulate advected energy before extracting the work from the bulk flux.
        auto ndivu = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto work = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto rsum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        auto psum = RiotLoop::GetPerPointScratch<Real>(idx_range);
        RiotLoop::inner(idx_range, [&](const auto kji) {
          ndivu(kji) = 0.0;
          work(kji) = 0.0;
          rsum(kji) = 0.0;
          psum(kji) = 0.0;
        });
        idx_range.TeamBarrier();
        for (int m = 0; m < nmat; m++) {
          auto u = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          auto s = RiotLoop::make_sparse_pack_view(idx_range, vs, m);
          auto f = material_fluxes(m);
          if (do_ionization) {
            // The source holds alpha_m p_i,m until the exchange below. The ionization
            // fill updates zbar after p_e,m was evaluated, so use the stored p_e,m.
            RiotLoop::inner(idx_range, [&](const auto kji) {
              s(ccmat::total_material_energy(), kji) =
                  u(ccmat::volume_fraction(), kji) *
                  (u(cm::pressure(), kji) - u(cm::electron_pressure(), kji));
            });
            idx_range.TeamBarrier();
          }
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            ndivu(kji) +=
                ivol * flux_difference(f, ccmat::volume_fraction(), kji, k, j, i);
            work(kji) += flux_difference(f, ccmat::total_material_energy(), kji, k, j, i);
            rsum(kji) += u(ccmat::rho(), kji);
            if (do_ionization) {
              psum(kji) += s(ccmat::total_material_energy(), kji);
            } else {
              psum(kji) += u(ccmat::volume_fraction(), kji) * u(cm::pressure(), kji);
            }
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
              flux_difference(bulk_flux, ccbulk::total_energy(), kji, k, j, i);
          if (do_ionization) {
            const Real electron = flux_difference(
                bulk_flux, ccbulk::electron_internal_energy(), kji, k, j, i);
            work(kji) = ivol * (bulk - work(kji) - electron) -
                        ve(b, ccbulk::electron_internal_energy(), k, j, i);
          } else {
            work(kji) = ivol * (bulk - work(kji));
          }
          if constexpr (mhd) {
            auto pv = RiotLoop::make_pack_view(idx_range, v);
            const Real dmag =
                Hydro::StageMagneticEnergy(coords, pv, pv0, kji, di, dj, dk, gam0, gam1);
            work(kji) -= dmag / beta_dt;
          }
        });
        idx_range.TeamBarrier();
        for (int m = 0; m < nmat; m++) {
          auto u = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          auto s = RiotLoop::make_sparse_pack_view(idx_range, vs, m);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real alpha = u(ccmat::volume_fraction(), kji);
            const Real y = u(ccmat::rho(), kji) / rsum(kji);
            s(ccmat::volume_fraction(), kji) = -alpha * ndivu(kji);
            if (do_ionization) {
              const Real ap = s(ccmat::total_material_energy(), kji);
              s(ccmat::total_material_energy(), kji) =
                  y * work(kji) + (ap - y * psum(kji)) * ndivu(kji);
            } else {
              s(ccmat::total_material_energy(), kji) =
                  y * work(kji) +
                  (alpha * u(cm::pressure(), kji) - y * psum(kji)) * ndivu(kji);
            }
          });
        }
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::BulkKineticEnergy
//! \brief Specific kinetic energy at the bulk velocity.
template <typename View, typename Index>
KOKKOS_INLINE_FUNCTION static Real BulkKineticEnergy(const View &pv, Index kji) {
  return 0.5 * (SQR(pv(ccbulk::velocity(0), kji)) + SQR(pv(ccbulk::velocity(1), kji)) +
                SQR(pv(ccbulk::velocity(2), kji)));
}

//----------------------------------------------------------------------------------------
//! \fn  TaskID Closure::AddExchangeSourceTasks
//! \brief Write the exchange sources of alpha_m and E_m into the closure dudt from the
//! incoming stage state, after the flux corrections and the CT face update.
parthenon::TaskID AddExchangeSourceTasks(parthenon::TaskList &tl,
                                         parthenon::TaskID before_update,
                                         MeshData<Real> *umd, MeshData<Real> *u0md,
                                         int partition, Real gam0, Real gam1,
                                         Real beta_dt) {
  auto *pm = umd->GetParentPointer();
  auto *dudt = RiotUtils::GetOrAddSubsetPartition(pm, pm->packages.Get("closure"), "dudt",
                                                  partition)
                   .get();
  // The electron pdV source of u_e, from Ionization::CalculateElectronPDVWork
  MeshData<Real> *ion_dudt =
      pm->packages.Get("riot")->Param<bool>("do_ionization")
          ? RiotUtils::GetOrAddSubsetPartition(pm, pm->packages.Get("ionization"), "dudt",
                                               partition)
                .get()
          : nullptr;
  const bool mhd = pm->packages.Get("hydro")->Param<bool>("do_mhd");
  return tl.AddTask(before_update, mhd ? ExchangeSource<true> : ExchangeSource<false>,
                    umd, u0md, dudt, ion_dudt, gam0, gam1, beta_dt);
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::FillMaterialStates
//! \brief The material states of relaxation mode, the counterpart of ApplyPTE. Before
//! communication, normalize volumes, mask trace materials and recover the interior
//! material temperatures and pressures from E_m. With ionization E_m holds only the ion
//! energy, so temperatures and pressures are ion values. The bulk temperature is the heat
//! capacity weighted material temperature and the bulk pressure the volume weighted one,
//! which masked materials take.
static void FillMaterialStates(MeshData<Real> *md) {
  using RiotEOS::EOS_Array_t;
  auto pm = md->GetParentPointer();

  auto &materials = pm->packages.Get("materials");
  const auto &eos = materials->Param<EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");

  auto &hydro = pm->packages.Get("hydro");
  const Real mass_frac_thresh = hydro->Param<Real>("mass_frac_thresh");
  const Real vol_frac_thresh = hydro->Param<Real>("vol_frac_thresh");

  auto v =
      riot::MakePack<ccmat::total_material_energy, ccmat::rho, ccmat::volume_fraction,
                     cm::rho, cm::sie, cm::temperature, cm::pressure, ccbulk::pressure,
                     cm::specific_heat, cm::lr_cache, cm::lT_cache, cm::ionization_zbar,
                     ccbulk::rho, ccbulk::velocity, ccbulk::temperature>(md);
  if (v.GetNBlocks() == 0) return;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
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

        // Mask materials below the mass and volume fraction thresholds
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
            pv_n(cm::rho(), kji) = (mask > 0.0) ? rhobar / alpha : 0.0;
            const Real ke = BulkKineticEnergy(pv, kji);
            pv_n(cm::sie(), kji) = (mask > 0.0) ? energy / rhobar - ke : 0.0;
          });
        }
        idx_range.TeamBarrier();

        // The ion temperature, pressure and specific heat of each present material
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
              pv_n(cm::temperature(), kji) =
                  present ? eosm_c.TemperatureFromDensityInternalEnergy(rho_val, sie,
                                                                        lambda)
                          : 0.0;
              pv_n(cm::pressure(), kji) =
                  present ? eosm_c.PressureFromDensityInternalEnergy(rho_val, sie, lambda)
                          : 0.0;
              pv_n(cm::specific_heat(), kji) =
                  present ? eosm_c.SpecificHeatFromDensityInternalEnergy(rho_val, sie,
                                                                         lambda)
                          : 0.0;
            });
          };
          eosm.EvaluateDevice(eosmloop);
        }
        idx_range.TeamBarrier();

        // The heat capacity weighted temperature and the ion pressure, which masked
        // materials take
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv(ccbulk::temperature(), kji) = 0.0;
          pv(ccbulk::pressure(), kji) = 0.0;
          heat_sum(kji) = 0.0;
        });
        idx_range.TeamBarrier();
        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real heat = pv_n(ccmat::rho(), kji) * pv_n(cm::specific_heat(), kji);
            pv(ccbulk::temperature(), kji) += heat * pv_n(cm::temperature(), kji);
            pv(ccbulk::pressure(), kji) +=
                pv_n(ccmat::volume_fraction(), kji) * pv_n(cm::pressure(), kji);
            heat_sum(kji) += heat;
          });
          idx_range.TeamBarrier();
        }
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv(ccbulk::temperature(), kji) /= heat_sum(kji);
        });
        idx_range.TeamBarrier();
        for (int n = 0; n < nmat; n++) {
          auto pv_n = RiotLoop::make_sparse_pack_view(idx_range, v, n);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            if (pv_n(ccmat::rho(), kji) == 0.0) {
              pv_n(cm::temperature(), kji) = pv(ccbulk::temperature(), kji);
              pv_n(cm::pressure(), kji) = pv(ccbulk::pressure(), kji);
            }
          });
        }
      });
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::FillInteriorDerived
//! \brief The material states from the conserved variables, before communication. In
//! pte mode, from rhobar_m and the cell energy under pressure-temperature equilibrium. In
//! relaxation mode, from each material's own alpha_m, rhobar_m and E_m, since Relax
//! exchanges them as a source over the stage. Once a cycle, pte mode also takes the
//! material states except at the cycle closure.
void FillInteriorDerived(MeshData<Real> *md, const bool cycle) {
  auto pm = md->GetParentPointer();
  if (RelaxationMode(pm) || (OncePerCycle(pm) && !cycle)) {
    FillMaterialStates(md);
  } else {
    ApplyPTE(md);
  }
}

} // namespace Closure
