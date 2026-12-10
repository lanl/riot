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

// Relaxation mode of the closure package: the material state (alpha_m, rhobar_m, E_m) =
// (ccmat::volume_fraction, ccmat::rho, ccmat::total_material_energy), its stage update
// (the advection of the material equations), the relaxation toward p* and T*, and the
// derived fields filled from it.

#include <array>
#include <limits>
#include <set>
#include <vector>

#include <parthenon/package.hpp>
#include <singularity-eos/closure/mixed_cell_models.hpp>
#include <singularity-eos/eos/eos.hpp>

#include "closure/closure.hpp"
#include "closure/relaxation.hpp"
#include "hydro/hydro.hpp"
#include "ionization/ionization.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/pte_closure.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;
using RiotLimits::MAX_MATERIALS;

namespace Closure {

namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace ccmat = cell_variables::cell_averaged::mat;
namespace cm = cell_variables::material_averaged;

namespace relaxation_impl {

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::MaterialAdmissible
//! \brief Admissibility of one material: every value finite, 0 < alpha <= 1, rho > 0, and
//! every EOS evaluation finite.  A bulk modulus <= 0 is not rejected.
template <typename EOS_t, typename Lambda_t>
KOKKOS_INLINE_FUNCTION bool MaterialAdmissible(const EOS_t &eos, Lambda_t &&lambda,
                                               const Real rhobar, const Real alpha,
                                               const Real sie) {
  const Real rho = rhobar / alpha;
  if (!(alpha > 0.0 && alpha <= 1.0) || !(rho > 0.0) || !Kokkos::isfinite(rho) ||
      !Kokkos::isfinite(sie)) {
    return false;
  }
  const Real p = eos.PressureFromDensityInternalEnergy(rho, sie, lambda);
  const Real T = eos.TemperatureFromDensityInternalEnergy(rho, sie, lambda);
  const Real K = eos.BulkModulusFromDensityInternalEnergy(rho, sie, lambda);
  const Real cv = eos.SpecificHeatFromDensityInternalEnergy(rho, sie, lambda);
  if (!Kokkos::isfinite(p) || !Kokkos::isfinite(T) || !Kokkos::isfinite(K) ||
      !Kokkos::isfinite(cv)) {
    return false;
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::Admissible
//! \brief Admissibility: every value finite, 0 < alpha <= 1, rho > 0, and every EOS
//! evaluation finite.  A bulk modulus <= 0 is not rejected.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool Admissible(const int n, const EosIndexer_t &eos,
                                       const LambdaIndexer_t &lambda, const Real *rhobar,
                                       const Real *alpha, const Real *sie) {
  for (int m = 0; m < n; m++) {
    if (!MaterialAdmissible(eos[m], lambda[m], rhobar[m], alpha[m], sie[m])) return false;
  }
  return true;
}

template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
IdealGasProjection(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
                   const Real *rhobar, const Real rhoe, const Real tfloor, Real *alpha,
                   Real *sie) {
  Real heat_capacity = 0.0, pressure_per_temperature = 0.0;
  for (int m = 0; m < n; ++m) {
    const auto coeff = closure_impl::GetIdealGasCoefficients(eos[m], lambda[m]);
    sie[m] = coeff.cv;
    alpha[m] = rhobar[m] * coeff.gm1_cv;
    heat_capacity += rhobar[m] * coeff.cv;
    pressure_per_temperature += alpha[m];
  }
  if (!(heat_capacity > 0.0 && pressure_per_temperature > 0.0)) return false;
  const Real T = rhoe / heat_capacity;
  if (!(T > tfloor) || !Kokkos::isfinite(T)) return false;
  for (int m = 0; m < n; ++m) {
    alpha[m] /= pressure_per_temperature;
    sie[m] *= T;
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  bool Closure::relaxation_impl::Projection
//! \brief Rung 1: the PTE state P(X*) with the cell's masses and total internal energy
//! rhoe.  The volume fractions and temperature come from the existing PTE solver.  The
//! material energies are e_m(rho_m, T), with the residual distributed by the heat
//! capacities C_m = rhobar_m c_v,m, so that the partial internal energies sum to rhoe.
template <typename EosIndexer_t, typename LambdaIndexer_t>
KOKKOS_INLINE_FUNCTION bool
Projection(const int n, const EosIndexer_t &eos, const LambdaIndexer_t &lambda,
           const Real *rhobar, const Real *a_star, const Real rhoe, const Real Tguess,
           const Real tfloor, const singularity::MixParams &pte_params, Real *alpha,
           Real *sie) {
  std::array<Real, MAX_MATERIALS> rho_s, temp_s, press_s, cv_s;
  std::array<Real, singularity::PTESolverRhoTRequiredScratch(MAX_MATERIALS)> scratch;
  Real rho = 0.0;
  for (int m = 0; m < n; m++) {
    alpha[m] = a_star[m];
    rho_s[m] = rhobar[m] / a_star[m];
    temp_s[m] = Tguess;
    press_s[m] = eos[m].PressureFromDensityTemperature(rho_s[m], Tguess, lambda[m]);
    sie[m] = eos[m].InternalEnergyFromDensityTemperature(rho_s[m], Tguess, lambda[m]);
    rho += rhobar[m];
  }
  constexpr Real vfrac_tot = 1.0;
  EosIndexer_t eos_pte = eos;
  LambdaIndexer_t lambda_pte = lambda;
  std::array<Real *, 5> scr{rho_s.data(), alpha, sie, temp_s.data(), press_s.data()};
  singularity::PTESolverRhoT<EosIndexer_t, Real *, LambdaIndexer_t> method(
      n, eos_pte, vfrac_tot, rhoe / rho, scr[0], scr[1], scr[2], scr[3], scr[4],
      lambda_pte, scratch.data(), Tguess, pte_params);
  const auto status = singularity::PTESolver(method);
  if (!status.converged || !(temp_s[0] > tfloor)) return false;

  // Distribute the energy residual by heat capacity
  Real resid = rhoe, csum = 0.0;
  for (int m = 0; m < n; m++) {
    cv_s[m] = rhobar[m] * eos[m].SpecificHeatFromDensityTemperature(rhobar[m] / alpha[m],
                                                                    temp_s[0], lambda[m]);
    resid -= rhobar[m] * sie[m];
    csum += cv_s[m];
  }
  for (int m = 0; m < n; m++) {
    sie[m] += resid * cv_s[m] / (csum * rhobar[m]);
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Closure::relaxation_impl::FluxDifference
//! \brief Inflow minus outflow of the area-weighted face fluxes of one field, with the
//! arithmetic of sparse_update::UpdateToNextStage
template <typename Coords_t, typename Flux_t, typename Idx_t, typename Delta_t>
KOKKOS_FORCEINLINE_FUNCTION Real FluxDifference(
    const Coords_t &coords, const Flux_t &f1, const Flux_t &f2, const Flux_t &f3,
    const Idx_t &kji, const int k, const int j, const int i, const Delta_t &di,
    const Delta_t &dj, const Delta_t &dk, const bool multi_d, const bool three_d) {
  using parthenon::X1DIR;
  using parthenon::X2DIR;
  using parthenon::X3DIR;
  const Real flux_x_left =
      Kokkos::fma(coords.template FaceArea<X1DIR>(k, j, i), f1(kji), Real(0.0));
  const Real flux_x_right =
      Kokkos::fma(coords.template FaceArea<X1DIR>(k, j, i + 1), f1(kji + di), Real(0.0));
  const Real dudt_x = flux_x_left - flux_x_right;
  Real dudt_y = 0.0;
  if (multi_d) {
    const Real flux_y_left =
        Kokkos::fma(coords.template FaceArea<X2DIR>(k, j, i), f2(kji), Real(0.0));
    const Real flux_y_right = Kokkos::fma(coords.template FaceArea<X2DIR>(k, j + 1, i),
                                          f2(kji + dj), Real(0.0));
    dudt_y = flux_y_left - flux_y_right;
  }
  Real dudt = dudt_x + dudt_y;
  if (three_d) {
    const Real flux_z_left =
        Kokkos::fma(coords.template FaceArea<X3DIR>(k, j, i), f3(kji), Real(0.0));
    const Real flux_z_right = Kokkos::fma(coords.template FaceArea<X3DIR>(k + 1, j, i),
                                          f3(kji + dk), Real(0.0));
    dudt += flux_z_left - flux_z_right;
  }
  return dudt;
}

} // namespace relaxation_impl

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::UpdateMaterialState
//! \brief The stage update of the material state, the advection part of the material
//! equations (alpha_m, E_m), u = gam0 u + gam1 u0 + beta dt L(u).  The volume flux
//! Phi = sum F_alpha and the work flux Omega = F_E - sum F_E,m (the bulk energy flux less
//! the advective material ones) give the cell terms.  rhobar_m is updated by
//! UpdateToNextStage, as in pte mode; this runs before it, so that y_m = rhobar_m / rho
//! is that of the stage state.
TaskStatus UpdateMaterialState(MeshData<Real> *umd, MeshData<Real> *u0md, const Real gam0,
                               const Real gam1, const Real beta_dt) {
  using parthenon::X1DIR;
  using parthenon::X2DIR;
  using parthenon::X3DIR;
  using relaxation_impl::FluxDifference;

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
        // -div u, -div Omega, sum rhobar and p = sum alpha p_m, from the stage state.
        // ndivw first sums the material energy flux differences.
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
          auto alpha = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          auto rhobar = RiotLoop::make_var_view(idx_range, v, ccmat::rho(m));
          auto press = RiotLoop::make_var_view(idx_range, v, cm::pressure(m));
          auto fa1 =
              RiotLoop::make_flux_view(idx_range, v, X1DIR, ccmat::volume_fraction(m));
          auto fa2 =
              RiotLoop::make_flux_view(idx_range, v, X2DIR, ccmat::volume_fraction(m));
          auto fa3 =
              RiotLoop::make_flux_view(idx_range, v, X3DIR, ccmat::volume_fraction(m));
          auto fe1 = RiotLoop::make_flux_view(idx_range, v, X1DIR,
                                              ccmat::total_material_energy(m));
          auto fe2 = RiotLoop::make_flux_view(idx_range, v, X2DIR,
                                              ccmat::total_material_energy(m));
          auto fe3 = RiotLoop::make_flux_view(idx_range, v, X3DIR,
                                              ccmat::total_material_energy(m));
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            ndivu(kji) += ivol * FluxDifference(coords, fa1, fa2, fa3, kji, k, j, i, di,
                                                dj, dk, multi_d, three_d);
            ndivw(kji) += FluxDifference(coords, fe1, fe2, fe3, kji, k, j, i, di, dj, dk,
                                         multi_d, three_d);
            rsum(kji) += rhobar(kji);
            psum(kji) += alpha(kji) * press(kji);
          });
          idx_range.TeamBarrier();
        }
        {
          auto fb1 = RiotLoop::make_flux_view(idx_range, v, X1DIR,
                                              ccbulk::total_material_energy());
          auto fb2 = RiotLoop::make_flux_view(idx_range, v, X2DIR,
                                              ccbulk::total_material_energy());
          auto fb3 = RiotLoop::make_flux_view(idx_range, v, X3DIR,
                                              ccbulk::total_material_energy());
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            ndivw(kji) = ivol * (FluxDifference(coords, fb1, fb2, fb3, kji, k, j, i, di,
                                                dj, dk, multi_d, three_d) -
                                 ndivw(kji));
          });
          idx_range.TeamBarrier();
        }

        for (int m = 0; m < nmat; m++) {
          auto press = RiotLoop::make_var_view(idx_range, v, cm::pressure(m));
          auto rhobar = RiotLoop::make_var_view(idx_range, v, ccmat::rho(m));
          std::array<decltype(RiotLoop::make_var_view(idx_range, v, 0)), 2> u;
          std::array<decltype(RiotLoop::make_var_view(idx_range, v0, 0)), 2> u0;
          std::array<decltype(RiotLoop::make_flux_view(idx_range, v, X1DIR, 0)), 2> f1,
              f2, f3;
          // the advected components, alpha_m (0) and E_m (1)
          for (int c = 0; c < 2; c++) {
            const int c_v = (c == 0) ? v.GetIndex(b, ccmat::volume_fraction(m))
                                     : v.GetIndex(b, ccmat::total_material_energy(m));
            const int c_v0 = (c == 0) ? v0.GetIndex(b, ccmat::volume_fraction(m))
                                      : v0.GetIndex(b, ccmat::total_material_energy(m));
            u[c] = RiotLoop::make_var_view(idx_range, v, c_v);
            u0[c] = RiotLoop::make_var_view(idx_range, v0, c_v0);
            f1[c] = RiotLoop::make_flux_view(idx_range, v, X1DIR, c_v);
            f2[c] = RiotLoop::make_flux_view(idx_range, v, X2DIR, c_v);
            f3[c] = RiotLoop::make_flux_view(idx_range, v, X3DIR, c_v);
          }
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            const Real ivol = 1.0 / coords.CellVolume(k, j, i);
            std::array<Real, 2> dudt;
            for (int c = 0; c < 2; c++) {
              dudt[c] = FluxDifference(coords, f1[c], f2[c], f3[c], kji, k, j, i, di, dj,
                                       dk, multi_d, three_d);
            }
            const Real a = u[0](kji);
            const Real y = rhobar(kji) / rsum(kji);
            const Real l_alpha = ivol * dudt[0] - a * ndivu(kji);
            const Real l_energy = ivol * dudt[1] + y * ndivw(kji) +
                                  (a * press(kji) - y * psum(kji)) * ndivu(kji);

            // the literature writes this as: u0 = gam0 u0 + gam1 u1 + beta dt dudt
            // here, u is u0, and u0 is u1 (which is just the initial state of u)
            u[0](kji) = gam0 * u[0](kji) + gam1 * u0[0](kji) + beta_dt * l_alpha;
            u[1](kji) = gam0 * u[1](kji) + gam1 * u0[1](kji) + beta_dt * l_energy;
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
  if (!pm->packages.Get("riot")->Param<bool>("sparse_physics")) {
    return TaskStatus::complete;
  }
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
        }
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::Relax
//! \brief The relaxation terms R_m and Q_m over one integrator stage.  In each interior
//! cell: threshold masking, then thermal relaxation toward T* at fixed volume fractions
//! and pressure relaxation toward p*, each with the stage weight w of its tau (one for
//! equilibrium, none for frozen) (rung 0).  The volume moved does work at the common
//! pressure.  An inadmissible result falls back to the PTE projection as the pressure
//! target (rung 1), the advected state (rung 2), a forced thermal reset of the
//! inadmissible materials (rung 3), deletion of the lightest material (rung 4), and abort
//! (rung 5).  Mass, momentum and kinetic energy are unchanged except by masking and
//! deletion.
TaskStatus Relax(MeshData<Real> *md, const Stage stage) {
  using closure_impl::LocalEosIndexer;
  using relaxation_impl::Admissible;
  using relaxation_impl::MaterialAdmissible;
  using relaxation_impl::Projection;
  using relaxation_impl::SolvePressureEquilibrium;
  using relaxation_impl::SolveResult;
  using relaxation_impl::ThermalRelaxation;

  auto pm = md->GetParentPointer();
  auto &closure = pm->packages.Get("closure");
  const Real tol = closure->Param<Real>("tol");
  const int max_iter = closure->Param<int>("max_iter");

  // Stage weights of pressure and thermal relaxation
  auto Weight = [&](const Relaxation x, const Real tau) {
    if (x == Relaxation::equilibrium) return Real(1.0);
    if (x == Relaxation::frozen) return Real(0.0);
    return StageWeight(tau, stage);
  };
  const Relaxation pressure = closure->Param<Relaxation>("pressure");
  const Relaxation thermal = closure->Param<Relaxation>("thermal");
  const bool pressure_step = (pressure != Relaxation::frozen);
  const bool thermal_step = (thermal != Relaxation::frozen);
  const TauP tau_p_model = closure->Param<TauP>("tau_p_model");
  const Real w_p0 = tau_p_model == TauP::constant
                        ? Weight(pressure, closure->Param<Real>("tau_p"))
                        : Real(0.0);
  const Real w_T = Weight(thermal, closure->Param<Real>("tau_T"));

  // Velocity relaxation, with the material momenta in ccmat::momentum
  const Relaxation velocity = closure->Param<Relaxation>("velocity");
  const bool has_material_momenta = (velocity != Relaxation::equilibrium);
  const Real w_v =
      has_material_momenta ? Weight(velocity, closure->Param<Real>("tau_v")) : Real(0.0);

  // The per-cell tau_p models (closure.cpp)
  const Real c_tau = closure->Param<Real>("c_tau");
  const int ndim = pm->ndim;

  auto &materials = pm->packages.Get("materials");
  auto &eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  auto &eos_from_matid = materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");
  const bool use_general_pte = materials->Param<bool>("use_general_pte");
  singularity::MixParams pte_params;
  if (use_general_pte) {
    pte_params = materials->Param<singularity::MixParams>("pte_params");
    pte_params.verbose = false;
  }

  auto &hydro = pm->packages.Get("hydro");
  const Real mfrac_thr = hydro->Param<Real>("mass_frac_thresh");
  const Real vfrac_thr = hydro->Param<Real>("vol_frac_thresh");
  const Real tfloor = hydro->Param<Real>("temp_floor");

  const bool sparse_physics = pm->packages.Get("riot")->Param<bool>("sparse_physics");

  // With ionization the relaxation acts on the ions: E_m less the electron share s_m
  const bool electrons = pm->packages.Get("riot")->Param<bool>("do_ionization");
  RiotEOS::EOS_Array_t electron_eos;
  Real Te_root_tol = 0.0;
  if (electrons) {
    electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
    Te_root_tol = pm->packages.Get("ionization")->Param<Real>("Te_root_tol");
  }

  auto v =
      riot::MakePack<ccmat::volume_fraction, ccmat::rho, ccmat::total_material_energy,
                     ccbulk::momentum, ccbulk::temperature, cm::lr_cache, cm::lT_cache,
                     cm::ionization_zbar>(md);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;
  auto vm = riot::MakePack<ccmat::momentum>(md);
  auto ve =
      riot::MakePack<ccbulk::electron_internal_energy, ccbulk::electron_temperature>(md);
  auto delta = riot::MakePack<ccbulk::cell_delta>(md);
  using LambdaIndexer_t = RiotEOS::LambdaIndexerMultiCoord<decltype(v)>;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        auto &coords = v.GetCoordinates(b);

        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          auto S = [&](const int m, const int c) -> Real & {
            if (c == comp::alpha) return v(b, ccmat::volume_fraction(m), k, j, i);
            if (c == comp::rhobar) return v(b, ccmat::rho(m), k, j, i);
            return v(b, ccmat::total_material_energy(m), k, j, i);
          };
          auto M = [&](const int m, const int d) -> Real & {
            return vm(b, ccmat::momentum(3 * m + d), k, j, i);
          };

          // Bulk density and velocity after the update
          Real rho = 0.0;
          std::array<Real, MAX_MATERIALS * comp::size> old;
          for (int m = 0; m < nmat; m++) {
            rho += std::max(S(m, comp::rhobar), 0.0);
            for (int c = 0; c < comp::size; c++) {
              old[comp::size * m + c] = S(m, c);
            }
          }
          const Real irho = 1.0 / (rho + 1.e-100);
          const Real ux = v(b, ccbulk::momentum(0), k, j, i) * irho;
          const Real uy = v(b, ccbulk::momentum(1), k, j, i) * irho;
          const Real uz = v(b, ccbulk::momentum(2), k, j, i) * irho;
          const Real ke = 0.5 * (ux * ux + uy * uy + uz * uz);

          // The electron shares s_m of u_e, over the materials present
          std::array<Real, MAX_MATERIALS> share;
          Real u_e = 0.0, T_e = 0.0;
          if (electrons) {
            u_e = ve(b, ccbulk::electron_internal_energy(), k, j, i);
            std::array<int, MAX_MATERIALS> present;
            std::array<Real, MAX_MATERIALS> rb_p, a_p, s_p;
            int np = 0;
            for (int m = 0; m < nmat; m++) {
              share[m] = 0.0;
              if (S(m, comp::rhobar) > 0.0 && S(m, comp::alpha) > 0.0) {
                present[np] = m;
                rb_p[np] = S(m, comp::rhobar);
                a_p[np] = S(m, comp::alpha);
                np++;
              }
            }
            LocalEosIndexer<RiotEOS::EOS> eos_p(present.data(), eos_map.data(),
                                                electron_eos);
            LambdaIndexer_t lambda_p(v, present.data(), b, k, j, i);
            T_e = relaxation_impl::ElectronShares(
                np, eos_p, lambda_p, rb_p.data(), a_p.data(), u_e,
                ve(b, ccbulk::electron_temperature(), k, j, i),
                v(b, ccbulk::temperature(), k, j, i), Te_root_tol, s_p.data());
            for (int q = 0; q < np; q++) {
              share[present[q]] = s_p[q];
            }
          }

          // Removes material m from the cell (and its electron share from u_e)
          bool removed = false;
          auto remove = [&](const int m) {
            if (electrons) {
              u_e -= share[m];
              share[m] = 0.0;
            }
            removed = removed || S(m, comp::rhobar) != 0.0 || S(m, comp::energy) != 0.0;
            S(m, comp::alpha) = 0.0;
            S(m, comp::rhobar) = 0.0;
            S(m, comp::energy) = 0.0;
            if (has_material_momenta) {
              for (int d = 0; d < 3; d++) {
                M(m, d) = 0.0;
              }
            }
          };

          // Threshold masking, as in PostCommsFillDerived
          std::array<int, MAX_MATERIALS> slice;
          int n = 0;
          for (int m = 0; m < nmat; m++) {
            if (S(m, comp::rhobar) > mfrac_thr * rho && S(m, comp::alpha) > vfrac_thr) {
              slice[n++] = m;
            } else {
              remove(m);
            }
          }

          // The kinetic energy per mass of each material: that of the bulk velocity, or
          // of v_m after velocity relaxation toward v* = sum_m rhobar_m v_m / rho (eq:M).
          // The drag -rhobar_m (v_m - v*) / tau_v is integrated exactly at fixed rhobar_m
          // and v*, and E_m gains v* . d(rhobar_m v_m), so that momentum and total energy
          // are conserved and material m is heated by rhobar_m (1 - (1 - w)^2) |v_m -
          // v*|^2 / 2.
          std::array<Real, MAX_MATERIALS> ke_m;
          for (int m = 0; m < nmat; m++) {
            ke_m[m] = ke;
          }
          if (has_material_momenta && n > 0) {
            Real rsum = 0.0;
            std::array<Real, 3> vstar = {0.0, 0.0, 0.0};
            for (int s = 0; s < n; s++) {
              rsum += S(slice[s], comp::rhobar);
              for (int d = 0; d < 3; d++) {
                vstar[d] += M(slice[s], d);
              }
            }
            for (int d = 0; d < 3; d++) {
              vstar[d] /= rsum;
            }
            for (int s = 0; s < n; s++) {
              const int m = slice[s];
              const Real rb = S(m, comp::rhobar);
              Real vv = 0.0;
              for (int d = 0; d < 3; d++) {
                const Real v_old = M(m, d) / rb;
                const Real v_new = vstar[d] + (1.0 - w_v) * (v_old - vstar[d]);
                M(m, d) = rb * v_new;
                S(m, comp::energy) += rb * vstar[d] * (v_new - v_old);
                vv += v_new * v_new;
              }
              ke_m[m] = 0.5 * vv;
            }
          }

          std::array<Real, MAX_MATERIALS> rhobar_s, a_star_s, e_star_s, e_th_s, alpha_s,
              sie_s, de_s, T_s, C_s;
          LocalEosIndexer<RiotEOS::EOS> eos_c(slice.data(), eos_map.data(), eos);
          LocalEosIndexer<RiotEOS::EOS> eos_e(slice.data(), eos_map.data(), electron_eos);
          LambdaIndexer_t lambda_c(v, slice.data(), b, k, j, i);

          // The stage weight of pressure relaxation in this cell
          Real w_p = w_p0;

          // The tau_p models at the advected state, with h the smallest cell width.
          // Pandare's is c_tau max_m h / c_s,m.  The acoustic model takes material m to
          // be a layer of thickness alpha_m h with impedance Z_m = rho_m c_s,m, in
          // acoustic contact with the cell at the interface pressure that keeps the
          // volume, p_I = sum_m (p_m / Z_m) / sum_m (1 / Z_m).  Then dp_m/dt = -r_m (p_m
          // - p_I), r_m = c_s,m / (alpha_m h), and tau_p = 1 / lambda, with lambda the
          // slowest nonzero rate, the root of sum_m r_m / (Z_m (r_m - lambda)) = sum_m 1
          // / Z_m between the two smallest r_m.  For two materials lambda = (Z_1 r_1 +
          // Z_2 r_2) / (Z_1 + Z_2), the rate of the stiffer layer unless the impedances
          // are close.  With ionization the sound speed is that of the total bulk modulus
          // K_i,m + K_e,m (doc eq. ion-p).  A material with K_m <= 0 has no sound speed,
          // and tau_p = infinity.
          auto tau_p_weight = [&]() {
            Real h = coords.CellWidth(parthenon::X1DIR, k, j, i);
            if (ndim > 1) h = std::min(h, coords.CellWidth(parthenon::X2DIR, k, j, i));
            if (ndim > 2) h = std::min(h, coords.CellWidth(parthenon::X3DIR, k, j, i));
            Real tau = 0.0;
            std::array<Real, MAX_MATERIALS> r, iz;
            for (int s = 0; s < n; s++) {
              const Real rho_m = rhobar_s[s] / a_star_s[s];
              Real K = eos_c[s].BulkModulusFromDensityInternalEnergy(rho_m, e_star_s[s],
                                                                     lambda_c[s]);
              if (electrons) {
                K += eos_e[s].BulkModulusFromDensityInternalEnergy(
                    rho_m, share[slice[s]] / rhobar_s[s], lambda_c[s]);
              }
              if (!(K > 0.0) || !Kokkos::isfinite(K)) return Real(0.0);
              const Real cs = std::sqrt(K / rho_m);
              tau = std::max(tau, c_tau * h / cs);
              r[s] = cs / (a_star_s[s] * h);
              iz[s] = 1.0 / (rho_m * cs);
            }
            if (tau_p_model == TauP::pandare) return StageWeight(tau, stage);

            // Bisection on the bracket (r_(1), r_(2)), where the secular function rises
            // monotonically from -infinity to +infinity, until the midpoint is no longer
            // inside it.  An empty bracket (r_(1) = r_(2)) is a repeated root.
            Real lo = std::numeric_limits<Real>::infinity();
            Real hi = lo;
            Real izsum = 0.0;
            for (int s = 0; s < n; s++) {
              izsum += iz[s];
              if (r[s] < lo) {
                hi = lo;
                lo = r[s];
              } else if (r[s] < hi) {
                hi = r[s];
              }
            }
            while (true) {
              const Real mid = 0.5 * (lo + hi);
              if (!(mid > lo && mid < hi)) break;
              Real f = -izsum;
              for (int s = 0; s < n; s++) {
                f += iz[s] * r[s] / (r[s] - mid);
              }
              if (f < 0.0) {
                lo = mid;
              } else {
                hi = mid;
              }
            }
            return StageWeight(1.0 / lo, stage);
          };

          // Blends pressure relaxation from (a*, e_base) by w_p
          auto blend = [&](const Real *e_base) {
            if (w_p == 1.0) return;
            for (int s = 0; s < n; s++) {
              alpha_s[s] = a_star_s[s] + w_p * (alpha_s[s] - a_star_s[s]);
              sie_s[s] = e_base[s] + w_p * (sie_s[s] - e_base[s]);
            }
          };

          bool accepted = false;
          while (!accepted && n > 0) {
            Real asum = 0.0;
            for (int s = 0; s < n; s++) {
              asum += S(slice[s], comp::alpha);
            }
            Real rhoe = 0.0;
            for (int s = 0; s < n; s++) {
              const int m = slice[s];
              rhobar_s[s] = S(m, comp::rhobar);
              a_star_s[s] = S(m, comp::alpha) / asum;
              e_star_s[s] = electrons
                                ? (S(m, comp::energy) - share[m]) / rhobar_s[s] - ke_m[m]
                                : S(m, comp::energy) / rhobar_s[s] - ke_m[m];
              e_th_s[s] = e_star_s[s];
              rhoe += rhobar_s[s] * e_star_s[s];
            }

            // Rung 0: the state itself for one material
            if (n == 1) {
              alpha_s[0] = 1.0;
              sie_s[0] = e_star_s[0];
              accepted = Admissible(1, eos_c, lambda_c, rhobar_s.data(), alpha_s.data(),
                                    sie_s.data());
            } else {
              if (pressure_step && tau_p_model != TauP::constant) w_p = tau_p_weight();

              // Rung 0: thermal relaxation toward T* at a*, with C_m = rhobar_m c_v,m
              bool thermal_ok = true;
              if (thermal_step && w_T > 0.0) {
                for (int s = 0; s < n; s++) {
                  const Real rho_m = rhobar_s[s] / a_star_s[s];
                  T_s[s] = eos_c[s].TemperatureFromDensityInternalEnergy(
                      rho_m, e_star_s[s], lambda_c[s]);
                  C_s[s] = rhobar_s[s] * eos_c[s].SpecificHeatFromDensityInternalEnergy(
                                             rho_m, e_star_s[s], lambda_c[s]);
                  thermal_ok = thermal_ok && Kokkos::isfinite(T_s[s]) &&
                               Kokkos::isfinite(C_s[s]) && C_s[s] > 0.0;
                }
                if (thermal_ok) {
                  ThermalRelaxation(n, C_s.data(), T_s.data(), w_T, de_s.data());
                  for (int s = 0; s < n; s++) {
                    e_th_s[s] = e_star_s[s] + de_s[s] / rhobar_s[s];
                  }
                }
              }

              // Then pressure relaxation toward p*
              if (thermal_ok) {
                bool step_ok = true;
                if (pressure_step) {
                  Real pi;
                  const auto result = SolvePressureEquilibrium(
                      n, eos_c, lambda_c, rhobar_s.data(), a_star_s.data(), e_th_s.data(),
                      tol, max_iter, alpha_s.data(), de_s.data(), pi);
                  step_ok = (result != SolveResult::failed);
                  if (step_ok) {
                    for (int s = 0; s < n; s++) {
                      sie_s[s] = e_th_s[s] + de_s[s] / rhobar_s[s];
                    }
                    blend(e_th_s.data());
                  }
                } else {
                  for (int s = 0; s < n; s++) {
                    alpha_s[s] = a_star_s[s];
                    sie_s[s] = e_th_s[s];
                  }
                }
                if (step_ok) {
                  accepted = Admissible(n, eos_c, lambda_c, rhobar_s.data(),
                                        alpha_s.data(), sie_s.data());
                }
              }

              // Rung 1: the PTE projection as the pressure target
              if (!accepted && pressure_step) {
                if (use_general_pte) {
                  const Real Tguess =
                      std::max(v(b, ccbulk::temperature(), k, j, i), tfloor);
                  accepted = Projection(n, eos_c, lambda_c, rhobar_s.data(),
                                        a_star_s.data(), rhoe, Tguess, tfloor, pte_params,
                                        alpha_s.data(), sie_s.data());
                } else {
                  accepted = relaxation_impl::IdealGasProjection(
                      n, eos_c, lambda_c, rhobar_s.data(), rhoe, tfloor, alpha_s.data(),
                      sie_s.data());
                }
                if (accepted) {
                  blend(thermal_ok ? e_th_s.data() : e_star_s.data());
                  accepted = Admissible(n, eos_c, lambda_c, rhobar_s.data(),
                                        alpha_s.data(), sie_s.data());
                }
              }

              // Rung 2: the advected state, without relaxation
              if (!accepted) {
                for (int s = 0; s < n; s++) {
                  alpha_s[s] = a_star_s[s];
                  sie_s[s] = e_star_s[s];
                }
                accepted = Admissible(n, eos_c, lambda_c, rhobar_s.data(), alpha_s.data(),
                                      sie_s.data());
              }

              // Rung 3: the inadmissible materials are reset to the C-weighted mean
              // temperature of the admissible ones, which give up the energy by C weights
              if (!accepted) {
                std::array<bool, MAX_MATERIALS> ok_s;
                Real csum = 0.0, ct = 0.0;
                int nbad = 0;
                for (int s = 0; s < n; s++) {
                  ok_s[s] = MaterialAdmissible(eos_c[s], lambda_c[s], rhobar_s[s],
                                               alpha_s[s], sie_s[s]);
                  if (ok_s[s]) {
                    const Real rho_m = rhobar_s[s] / alpha_s[s];
                    T_s[s] = eos_c[s].TemperatureFromDensityInternalEnergy(
                        rho_m, sie_s[s], lambda_c[s]);
                    C_s[s] = rhobar_s[s] * eos_c[s].SpecificHeatFromDensityInternalEnergy(
                                               rho_m, sie_s[s], lambda_c[s]);
                    csum += C_s[s];
                    ct += C_s[s] * T_s[s];
                  } else {
                    nbad++;
                  }
                }
                if (nbad < n && csum > 0.0) {
                  const Real T_target = ct / csum;
                  Real dE = 0.0;
                  for (int s = 0; s < n; s++) {
                    if (ok_s[s]) continue;
                    const Real e = eos_c[s].InternalEnergyFromDensityTemperature(
                        rhobar_s[s] / alpha_s[s], T_target, lambda_c[s]);
                    dE += rhobar_s[s] * (e - sie_s[s]);
                    sie_s[s] = e;
                  }
                  for (int s = 0; s < n; s++) {
                    if (ok_s[s]) sie_s[s] -= dE * C_s[s] / (csum * rhobar_s[s]);
                  }
                  accepted = Kokkos::isfinite(dE) &&
                             Admissible(n, eos_c, lambda_c, rhobar_s.data(),
                                        alpha_s.data(), sie_s.data());
                }
              }
            }

            if (accepted) {
              // The electron shares at the relaxed densities, from the same u_e
              if (electrons && n > 1) {
                std::array<Real, MAX_MATERIALS> s_new;
                T_e = relaxation_impl::ElectronShares(
                    n, eos_e, lambda_c, rhobar_s.data(), alpha_s.data(), u_e, T_e,
                    v(b, ccbulk::temperature(), k, j, i), Te_root_tol, s_new.data());
                for (int s = 0; s < n; s++) {
                  share[slice[s]] = s_new[s];
                }
              }
              for (int s = 0; s < n; s++) {
                const int m = slice[s];
                // Temperature floor: a material below temp_floor is reset to the energy
                // at temp_floor and its density
                const Real rho_m = rhobar_s[s] / alpha_s[s];
                const bool floored = eos_c[s].TemperatureFromDensityInternalEnergy(
                                         rho_m, sie_s[s], lambda_c[s]) < tfloor;
                if (floored) {
                  const Real sie_f = eos_c[s].InternalEnergyFromDensityTemperature(
                      rho_m, tfloor, lambda_c[s]);
                  sie_s[s] = sie_f;
                }
                S(m, comp::alpha) = alpha_s[s];
                if (n > 1 || floored) {
                  S(m, comp::energy) = rhobar_s[s] * (sie_s[s] + ke_m[m]);
                  if (electrons) S(m, comp::energy) += share[m];
                }
              }
            } else if (n > 1) {
              // Rung 4: delete the material with the least mass and try again
              int smin = 0;
              for (int s = 1; s < n; s++) {
                if (rhobar_s[s] < rhobar_s[smin]) smin = s;
              }
              remove(slice[smin]);
              for (int s = smin; s < n - 1; s++) {
                slice[s] = slice[s + 1];
              }
              n--;
            } else {
              break;
            }
          }

          // Rung 5: nothing admissible is left
          if (!accepted) {
            printf("closure: no admissible state  b=%d k=%d j=%d i=%d  x=%g y=%g z=%g  "
                   "rho=%g u=(%g %g %g)\n",
                   b, k, j, i, coords.template Xc<parthenon::X1DIR>(i),
                   coords.template Xc<parthenon::X2DIR>(j),
                   coords.template Xc<parthenon::X3DIR>(k), rho, ux, uy, uz);
            for (int m = 0; m < nmat; m++) {
              printf("  m=%d alpha=%.17g rhobar=%.17g rhobarE=%.17g\n", m,
                     S(m, comp::alpha), S(m, comp::rhobar), S(m, comp::energy));
            }
            PARTHENON_FAIL("closure: aborting on a cell with no admissible state");
          }

          // A material compressed below the volume fraction threshold is masked here
          // rather than later in PostCommsFillDerived
          int n_kept = 0;
          Real asum = 0.0;
          for (int s = 0; s < n; s++) {
            const int m = slice[s];
            if (S(m, comp::alpha) > vfrac_thr) {
              slice[n_kept++] = m;
              asum += S(m, comp::alpha);
            } else {
              remove(m);
            }
          }
          if (n_kept < n) {
            for (int s = 0; s < n_kept; s++) {
              S(slice[s], comp::alpha) /= asum;
            }
          }

          if (electrons) {
            ve(b, ccbulk::electron_internal_energy(), k, j, i) = u_e;
            ve(b, ccbulk::electron_temperature(), k, j, i) = T_e;
          }

          // The bulk momentum is the sum of the material momenta, or else keeps the
          // velocity when mass is removed
          if (has_material_momenta) {
            for (int d = 0; d < 3; d++) {
              Real msum = 0.0;
              for (int m = 0; m < nmat; m++) {
                msum += M(m, d);
              }
              v(b, ccbulk::momentum(d), k, j, i) = msum;
            }
          } else if (removed) {
            Real rho_new = 0.0;
            for (int m = 0; m < nmat; m++) {
              rho_new += S(m, comp::rhobar);
            }
            v(b, ccbulk::momentum(0), k, j, i) = rho_new * ux;
            v(b, ccbulk::momentum(1), k, j, i) = rho_new * uy;
            v(b, ccbulk::momentum(2), k, j, i) = rho_new * uz;
          }

          // Accumulate the change into delta, as UpdateMaterialState does, so that a
          // block which is still relaxing stays active
          if (sparse_physics) {
            Real d = 0.0;
            for (int m = 0; m < nmat; m++) {
              for (int c = 0; c < comp::size; c++) {
                d += std::abs(S(m, c) - old[comp::size * m + c]) /
                     (std::abs(S(m, c)) + 1.0);
              }
            }
            delta(b, 0, k, j, i) += d;
          }
        });
      });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::Apply
//! \brief Deposits into E_m (ccmat::total_material_energy) the change dE of
//! ccbulk::internal_energy made by the radiation since the last fill of the derived
//! fields, which left ccbulk::internal_energy = sum ccmat::internal_energy.  Each
//! material receives the energy of its local solve, s_m = rhobar_m [e_m(rho_m, T_m^rad) -
//! e_m(rho_m, T_m)] with T_m^rad its temperature there, and the
//! rest dE - sum s_m (the transport's part of the Jacobi feedback, the solve tolerance,
//! the intensity clip) by C_m = rhobar_m c_v,m.  If the s_m are not finite, all of dE is
//! split by C_m (or by mass).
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
          const Real dE = v(b, ccbulk::internal_energy(), k, j, i) - usum;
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
          std::array<Real, MAX_MATERIALS> s_s, c_s;
          Real ssum = 0.0, csum = 0.0;
          bool ok = true;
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
            ok = ok && Kokkos::isfinite(s_s[s]);
            ssum += s_s[s];
            csum += c_s[s];
          }
          if (!ok) {
            ssum = 0.0;
            for (int s = 0; s < n; s++) {
              s_s[s] = 0.0;
            }
          }

          // The rest by C_m, or by mass if those fail
          if (!(csum > 0.0) || !Kokkos::isfinite(csum)) {
            csum = 0.0;
            for (int s = 0; s < n; s++) {
              c_s[s] = v(b, ccmat::rho(slice[s]), k, j, i);
              csum += c_s[s];
            }
          }
          const Real rest = dE - ssum;
          for (int s = 0; s < n; s++) {
            S(slice[s]) += s_s[s] + rest * c_s[s] / csum;
          }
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
//! \fn  TaskStatus Closure::AddMaterialSources
//! \brief Adds the TN burn energy sources of a package's dudt to E_m (doc eq. tn-src),
//! after UpdateToNextStage has added beta dt Gamma_m to rhobar_m.  Material m gains the
//! energy u^2/2 Gamma_m - Gamma^-_m + w_m sum_n Gamma^+_n, times beta dt.  The burn puts
//! -Gamma^-_m, the energy of the reactants of material m, in its dudt
//! ccmat::total_material_energy, and the cell total S_E = sum (Gamma^+ - Gamma^-) +
//! u^2/2 sum Gamma in ccbulk::total_material_energy, so sum Gamma^+ = S_E - u^2/2 sum
//! Gamma + sum Gamma^-. The products deposit their energy in the electrons, which the
//! materials share: w_m = C_m / sum C, with C_m = rhobar_m c_v,m from the updated
//! rhobar_m and c_v,m at the start of the stage, so that every material temperature rises
//! by the same amount to first order; by mass when sum C is not positive and finite.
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
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          // rhobar_m is the updated one, with the mass source (UpdateToNextStage)
          auto rhobar = [&](const int m) { return v(b, ccmat::rho(m), k, j, i); };
          auto c = [&](const int m) {
            return rhobar(m) * v(b, cm::specific_heat(m), k, j, i);
          };
          auto react = [&](const int m) {
            return vs(b, ccmat::total_material_energy(m), k, j, i);
          };
          const Real ke = 0.5 * (SQR(v(b, ccbulk::velocity(0), k, j, i)) +
                                 SQR(v(b, ccbulk::velocity(1), k, j, i)) +
                                 SQR(v(b, ccbulk::velocity(2), k, j, i)));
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
              vs(b, ccbulk::total_material_energy(), k, j, i) - ke * gsum - rsum;
          const bool use_c = (csum > 0.0) && Kokkos::isfinite(csum);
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
//! \brief Adds beta dt times a package's dudt ccmat::total_material_energy to E_m, after
//! UpdateToNextStage.  The package (gravity, strength) fills it with the energy source
//! of each material; its bulk energy source is not used, since the bulk total energy is
//! the sum of E_m in relaxation mode.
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
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          for (int m = 0; m < nmat; m++) {
            v(b, ccmat::total_material_energy(m), k, j, i) +=
                beta_dt * vs(b, ccmat::total_material_energy(m), k, j, i);
          }
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Closure::AddMagneticWork
//! \brief With MHD, the work of the Lorentz force, shared by mass, after
//! UpdateToNextStage and the constrained-transport update.  E_m excludes the magnetic
//! energy, and UpdateMaterialState has shared out the whole bulk energy flux, Poynting
//! flux included, so sum E_m + B^2/2 exceeds the bulk total energy by the change of the
//! magnetic energy over the stage.  Each material gives back its mass share of that
//! excess, so sum E_m = E - B^2/2 at the new field.
TaskStatus AddMagneticWork(MeshData<Real> *umd) {
  Hydro::FaceToCellB(umd, IndexDomain::interior);
  auto v = riot::MakePack<ccmat::rho, ccmat::total_material_energy,
                          ccbulk::total_material_energy, ccbulk::bfield>(umd);
  const int nblocks = v.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, nblocks, umd,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const auto [k, j, i] = idx_range.GetKJI(kji);
          Real excess = -v(b, ccbulk::total_material_energy(), k, j, i) +
                        0.5 * (SQR(v(b, ccbulk::bfield(0), k, j, i)) +
                               SQR(v(b, ccbulk::bfield(1), k, j, i)) +
                               SQR(v(b, ccbulk::bfield(2), k, j, i)));
          Real msum = 0.0;
          for (int m = 0; m < nmat; m++) {
            excess += v(b, ccmat::total_material_energy(m), k, j, i);
            msum += std::max(v(b, ccmat::rho(m), k, j, i), 0.0);
          }
          for (int m = 0; m < nmat; m++) {
            const Real y = (msum > 0.0)
                               ? std::max(v(b, ccmat::rho(m), k, j, i), 0.0) / msum
                               : 1.0 / nmat;
            v(b, ccmat::total_material_energy(m), k, j, i) -= y * excess;
          }
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::SeedState
//! \brief Seeds E_m (ccmat::total_material_energy) of a block over the interior, at the
//! end of problem generation, from the material fields of the problem generator, after
//! the PTE closure and the derived fields of pte mode (the pure-cell energies, the
//! threshold masking).
//! With <regions>/apply_closure = false there is no closure, and E_m is the one the
//! regions set (the region initialization is the only one that sets the material
//! energies); a material removed by riot::ClipMaterials takes its energy with it.  The
//! regions also set the material momenta, when the velocity is not in equilibrium; those
//! of masked materials are removed here.  On restart the state is read from the restart
//! file.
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

  auto v =
      riot::MakePack<ccmat::total_material_energy, ccmat::rho, cm::sie, ccbulk::velocity>(
          md);
  auto vm = riot::MakePack<ccmat::momentum>(md);
  const bool has_material_momenta = MaterialVelocities(pin);
  const int nblocks = v.GetNBlocks();
  if (nblocks > 0) {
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
              const Real ke = 0.5 * (SQR(pv(ccbulk::velocity(0), kji)) +
                                     SQR(pv(ccbulk::velocity(1), kji)) +
                                     SQR(pv(ccbulk::velocity(2), kji)));
              const Real rhobar = pv_m(ccmat::rho(), kji);
              if (apply_closure) {
                pv_m(ccmat::total_material_energy(), kji) =
                    rhobar * (pv_m(cm::sie(), kji) + ke);
              } else if (rhobar == 0.0) {
                pv_m(ccmat::total_material_energy(), kji) = 0.0;
              }
              if (has_material_momenta && rhobar == 0.0) {
                const auto [k, j, i] = idx_range.GetKJI(kji);
                for (int d = 0; d < 3; d++) {
                  vm(b, ccmat::momentum(3 * m + d), k, j, i) = 0.0;
                }
              }
            });
          }
        });
  }
}

// Return the kinetic energy per unit material mass after applying the cell mask.
template <typename Range, typename Pack, typename Index>
KOKKOS_INLINE_FUNCTION static Real
MaskMaterialMomentumAndFillVelocity(const Range &range, const Pack &vm, int b, int m,
                                    Index kji, Real mask, Real rhobar) {
  const auto [k, j, i] = range.GetKJI(kji);
  Real ke = 0.0;
  for (int d = 0; d < 3; ++d) {
    Real &momentum = vm(b, ccmat::momentum(3 * m + d), k, j, i);
    momentum *= mask;
    const Real velocity = mask > 0.0 ? momentum / rhobar : 0.0;
    vm(b, cm::velocity(3 * m + d), k, j, i) = velocity;
    ke += 0.5 * velocity * velocity;
  }
  return ke;
}

template <typename Range, typename Pack, typename BulkView, typename Index>
KOKKOS_INLINE_FUNCTION static void SumMaterialMomenta(const Range &range, const Pack &vm,
                                                      const BulkView &pv, int b, int nmat,
                                                      Index kji) {
  const auto [k, j, i] = range.GetKJI(kji);
  const Real irho = 1.0 / (pv(ccbulk::rho(), kji) + 1.e-100);
  for (int d = 0; d < 3; ++d) {
    Real sum = 0.0;
    for (int m = 0; m < nmat; ++m)
      sum += vm(b, ccmat::momentum(3 * m + d), k, j, i);
    pv(ccbulk::momentum(d), kji) = sum;
    pv(ccbulk::velocity(d), kji) = sum * irho;
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void Closure::PostCommsFillDerivedMaterial
//! \brief All derived fields over the entire domain from the material state and the
//! bulk velocity: renormalize alpha (which repairs prolongated ghosts), threshold masking
//! as in PostCommsFillDerivedBulk (the shared Multiphysics::derived helpers), the
//! material primitives from the EOS at (rho_m, e_m), and the bulk sums.  With
//! ionization, E_m holds the ions and the electron share s_m of u_e
//! (relaxation_impl::ElectronShares): the ion primitives are those of the ion EOS at
//! e_m - s_m / rhobar_m, cm::temperature and cm::specific_heat are the ion ones, and
//! cm::pressure, cm::bulk_modulus and the internal energies are the totals.  The bulk
//! temperature is the heat-capacity weighted mean.  When the velocity is not in
//! equilibrium, e_m is that of v_m, and the bulk momentum is sum_m rhobar_m v_m.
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
      ccbulk::electron_bulk_modulus, ccbulk::electron_gruneisen_parameter>(md);
  if (v.GetNBlocks() == 0) return;
  auto vm = riot::MakePack<ccmat::momentum, cm::velocity>(md);
  // With MHD the bulk total energy also holds the magnetic energy, which E_m does not
  const bool do_mhd = pm->packages.Get("hydro")->Param<bool>("do_mhd");
  if (do_mhd) Hydro::FaceToCellB(md, IndexDomain::entire);
  auto vb = riot::MakePack<ccbulk::bfield>(md);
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
            pv_n(cm::rho(), kji) = rhobar / (alpha + 1.e-16);
            Real ke;
            if (has_material_momenta) {
              ke = MaskMaterialMomentumAndFillVelocity(idx_range, vm, b, n, kji, mask,
                                                       rhobar);
            } else {
              ke = 0.5 * (SQR(pv(ccbulk::velocity(0), kji)) +
                          SQR(pv(ccbulk::velocity(1), kji)) +
                          SQR(pv(ccbulk::velocity(2), kji)));
            }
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
            std::array<Real, MAX_MATERIALS> rhobar_s, alpha_s, s_s;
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
            T_e = relaxation_impl::ElectronShares(
                ns, eos_e, lambda, rhobar_s.data(), alpha_s.data(),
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
          });
          idx_range.TeamBarrier();
        }
        RiotLoop::inner(idx_range, [&](const auto kji) {
          pv(ccbulk::temperature(), kji) /= heat_sum(kji);
          if (do_mhd) {
            const auto [k, j, i] = idx_range.GetKJI(kji);
            pv(ccbulk::total_material_energy(), kji) +=
                0.5 * (SQR(vb(b, ccbulk::bfield(0), k, j, i)) +
                       SQR(vb(b, ccbulk::bfield(1), k, j, i)) +
                       SQR(vb(b, ccbulk::bfield(2), k, j, i)));
          }
          if (has_material_momenta) {
            SumMaterialMomenta(idx_range, vm, pv, b, nmat, kji);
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
