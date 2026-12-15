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
//
// Electron heat conduction of the generalized Ohm's law: the backward Euler step for T_e,
//   E_e(T_e) - E_e(T_e^n) + div q(T_e) = 0,  q = -dt kappa(T_e) grad T_e,
// solved by iterating the linearized solve (rho c_ve + div q') delta = residual with
// kappa and c_ve at the latest iterate, T_e -= delta. The first iteration is the
// linearized step. The energies are then updated by the divergence of the heat flux of
// the final iterate, so the step conserves energy whatever the tolerances.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>
#include <solvers/bicgstab_solver.hpp>
#include <utils/reductions.hpp>

#include "electron_conduction_equation.hpp"
#include "generalized_ohm.hpp"
#include "ionization/ionization.hpp"
#include "ionization/ionization_base.hpp"
#include "microphysics/eos_riot.hpp"
#include "riot_limits.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace GeneralizedOhm {
namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace ccmat = cell_variables::cell_averaged::mat;
namespace cm = cell_variables::material_averaged;
namespace cv = ConductionVars;
using RiotLimits::MAX_MATERIALS;

namespace {
const std::string base_container = "gol_conduction_base";
const std::string u_container = "gol_conduction_u";
const std::string rhs_container = "gol_conduction_rhs";

using reduce_t = parthenon::AllReduce<std::vector<Real>>;
using solver_t = parthenon::solvers::BiCGSTABSolver<ConductionEquation>;
using newton_solver_t = parthenon::solvers::BiCGSTABSolver<NewtonConductionEquation>;

//! The electron conductivity: a constant kappa_0, the power law kappa_0 (T_e / T_0)^n, or
//! kappa_0 times the Spitzer-Harm conductivity, averaged over the materials by volume
enum class Conductivity { Constant, PowerLaw, Spitzer };

Conductivity ConductivityFromString(const std::string &model) {
  if (model == "constant") return Conductivity::Constant;
  if (model == "power_law") return Conductivity::PowerLaw;
  return Conductivity::Spitzer;
}

//----------------------------------------------------------------------------------------
//! \brief Dcell = dt kappa in the cells of md, the entire domain
template <Conductivity model>
void CellConduction(MeshData<Real> *md, const Real dt) {
  using TE = parthenon::TopologicalElement;
  auto pm = md->GetParentPointer();
  auto &pkg = pm->packages.Get("generalized_ohm");
  const Real kappa0 = pkg->Param<Real>("electron_conductivity");
  if constexpr (model == Conductivity::Spitzer) {
    auto &ion_pkg = pm->packages.Get("ionization");
    const auto log_kind = Ionization::ParseCoulombLogarithmKind(
        ion_pkg->Param<std::string>("coulomb_logarithm"));
    const Real zbar_floor = ion_pkg->Param<Real>("zbar_floor");
    const Real ni_floor = ion_pkg->Param<Real>("ion_number_density_floor");
    auto &materials = pm->packages.Get("materials");
    const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
    const auto &eos_from_matid =
        materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
    const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

    auto v = riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho,
                            ccbulk::electron_temperature, ccbulk::temperature,
                            cm::ionization_zbar, ccmat::volume_fraction, cv::Dcell>(md);
    using lt = RiotUtils::LoopType<>;
    auto idx_space =
        lt::GetIndexSpace(IndexDomain::entire, 0, v.GetNBlocks(), md, TE::CC);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const int nmat = v.GetSize(b, ccmat::rho());
          std::array<int, MAX_MATERIALS> eos_map;
          RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
          auto d_cell = RiotLoop::make_var_view(idx_range, v, cv::Dcell());
          auto tele =
              RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
          auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
          for (int m = 0; m < nmat; ++m) {
            auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
            auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
            auto zbarm = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
            const Real mi = Ionization::CouplingModelConstants::amu *
                            ion_eos(eos_map[m]).MeanAtomicMass();
            RiotLoop::inner(idx_range, [&](const auto kji) {
              const Real ni = rhom(kji) / mi;
              const Real kappa = Ionization::SpitzerHarmConductivity(
                  tele(kji), tion(kji), zbarm(kji) * ni, ni, mi, zbarm(kji), log_kind,
                  zbar_floor, ni_floor);
              const Real d = dt * kappa0 * fvm(kji) * kappa;
              d_cell(kji) = (m == 0) ? d : d_cell(kji) + d;
            });
            idx_range.TeamBarrier();
          }
        });
  } else {
    const Real inv_t0 = 1.0 / pkg->Param<Real>("electron_conductivity_temperature");
    const Real n = pkg->Param<Real>("electron_conductivity_exponent");
    auto v = riot::MakePack<ccbulk::electron_temperature, cv::Dcell>(md);
    RiotFlatLoop::four_d(
        "GeneralizedOhm::CellConduction",
        RiotFlatLoop::GetIndexSpace(IndexDomain::entire, v.GetNBlocks(), md),
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          Real kappa = kappa0;
          if constexpr (model == Conductivity::PowerLaw) {
            kappa *= std::pow(v(b, ccbulk::electron_temperature(), k, j, i) * inv_t0, n);
          }
          v(b, cv::Dcell(), k, j, i) = dt * kappa;
        });
  }
}

//----------------------------------------------------------------------------------------
//! \brief Average Dcell of md to the faces of md_out, D = (D_L + D_R) / 2. With limited,
//!        D is divided by 1 + |q| / (f q_fs), with |q| = D |T_R - T_L| / (dt dx) the
//!        face-normal heat flux, q_fs = n_e k_B T_e sqrt(k_B T_e / m_e) the
//!        free-streaming flux averaged over the two cells and f the
//!        electron_flux_limiter, which bounds |q| by f q_fs
template <bool limited>
void DiffusionToFaces(MeshData<Real> *md, MeshData<Real> *md_out, const Real dt,
                      const Real flux_limiter) {
  using TE = parthenon::TopologicalElement;
  using Ionization::CouplingModelConstants::kberg;
  using Ionization::CouplingModelConstants::me;
  auto v = riot::MakePack<cv::Dcell, ccbulk::electron_temperature,
                          ccbulk::electron_number_density>(md);
  auto v_out = riot::MakePack<cv::D>(md_out);
  const int ndim = md->GetParentPointer()->ndim;
  const Real inv_f_dt = limited ? 1.0 / (flux_limiter * dt) : 0.0;
  // Without electrons (q_fs = 0) the limited flux vanishes
  constexpr Real tiny = std::numeric_limits<Real>::min();
  // The stencil reaches the low-side neighbor, so this loop uses (k, j, i)
  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    const int ioff = dim == 0;
    const int joff = dim == 1;
    const int koff = dim == 2;
    using lt = RiotUtils::LoopType<>;
    auto idx_space_face =
        lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, te);
    RiotLoop::outer(
        idx_space_face, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = v.GetCoordinates(b);
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            const Real d_face = 0.5 * (v(b, cv::Dcell(), k, j, i) +
                                       v(b, cv::Dcell(), k - koff, j - joff, i - ioff));
            if constexpr (limited) {
              const Real tr = v(b, ccbulk::electron_temperature(), k, j, i);
              const Real tl =
                  v(b, ccbulk::electron_temperature(), k - koff, j - joff, i - ioff);
              const Real nr = v(b, ccbulk::electron_number_density(), k, j, i);
              const Real nl =
                  v(b, ccbulk::electron_number_density(), k - koff, j - joff, i - ioff);
              const Real q_fs = 0.5 * (nr * (kberg * tr) * std::sqrt(kberg * tr / me) +
                                       nl * (kberg * tl) * std::sqrt(kberg * tl / me));
              const Real q = d_face * std::abs(tr - tl) / coords.Dxc(dim + 1, k, j, i);
              v_out(b, te, cv::D(), k, j, i) =
                  d_face / (1.0 + q * inv_f_dt / std::max(q_fs, tiny));
            } else {
              v_out(b, te, cv::D(), k, j, i) = d_face;
            }
          });
        });
  }
}

template <Conductivity model>
void Conduction(MeshData<Real> *md, MeshData<Real> *md_out, const Real dt,
                const Real flux_limiter) {
  CellConduction<model>(md, dt);
  if (flux_limiter > 0.0) {
    DiffusionToFaces<true>(md, md_out, dt, flux_limiter);
  } else {
    DiffusionToFaces<false>(md, md_out, dt, flux_limiter);
  }
}

//----------------------------------------------------------------------------------------
//! \brief The diffusion coefficients at the current T_e: Dcell = dt kappa in the cells
//!        of md and the face D, with the flux limiter, in md_out
TaskStatus CalculateConduction(MeshData<Real> *md, MeshData<Real> *md_out,
                               const Real dt) {
  auto &pkg = md->GetParentPointer()->packages.Get("generalized_ohm");
  const Real flux_limiter = pkg->Param<Real>("electron_flux_limiter");
  switch (pkg->Param<Conductivity>("electron_conductivity_model")) {
  case Conductivity::Constant:
    Conduction<Conductivity::Constant>(md, md_out, dt, flux_limiter);
    break;
  case Conductivity::PowerLaw:
    Conduction<Conductivity::PowerLaw>(md, md_out, dt, flux_limiter);
    break;
  case Conductivity::Spitzer:
    Conduction<Conductivity::Spitzer>(md, md_out, dt, flux_limiter);
    break;
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief dDcell_dT = s Dcell / T_e, the derivative of the cell diffusion coefficient
//!        with s the exponent of the conductivity model in T_e, for the Newton Jacobian
TaskStatus SetNewtonCoefficient(MeshData<Real> *md) {
  const Real slope = md->GetMeshPointer()
                         ->packages.Get("generalized_ohm")
                         ->Param<Real>("electron_conductivity_slope");
  auto v = riot::MakePack<ccbulk::electron_temperature, cv::Dcell, cv::dDcell_dT>(md);
  RiotFlatLoop::four_d(
      "GeneralizedOhm::SetNewtonCoefficient",
      RiotFlatLoop::GetIndexSpace(IndexDomain::entire, v.GetNBlocks(), md),
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        v(b, cv::dDcell_dT(), k, j, i) = slope * v(b, cv::Dcell(), k, j, i) /
                                         v(b, ccbulk::electron_temperature(), k, j, i);
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief Store T_e^n in temperature_old, the start of the step
TaskStatus StoreTemperature(MeshData<Real> *md) {
  auto v = riot::MakePack<ccbulk::electron_temperature, cv::temperature_old>(md);
  RiotFlatLoop::four_d(
      "GeneralizedOhm::StoreTemperature",
      RiotFlatLoop::GetIndexSpace(IndexDomain::entire, v.GetNBlocks(), md),
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        v(b, cv::temperature_old(), k, j, i) =
            v(b, ccbulk::electron_temperature(), k, j, i);
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief The heat capacity sum_m f_m rho_m c_ve,m at the iterate T_e in diag_loc of
//!        md_out, and the local part of the residual, sum_m f_m rho_m (e_m(T_e) -
//!        e_m(T_e^n)), in delta of md_rhs, with T_e^n from temperature_old
TaskStatus SetLocal(MeshData<Real> *md, MeshData<Real> *md_out, MeshData<Real> *md_rhs) {
  auto pm = md->GetParentPointer();
  auto &materials = pm->packages.Get("materials");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v = riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho,
                          ccbulk::electron_temperature, cm::ionization_zbar,
                          ccmat::volume_fraction, cv::temperature_old>(md);
  auto v_out = riot::MakePack<cv::diag_loc>(md_out);
  auto v_rhs = riot::MakePack<cv::delta>(md_rhs);

  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, v.GetNBlocks(), md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real tele = v(b, ccbulk::electron_temperature(), k, j, i);
          const Real tele_old = v(b, cv::temperature_old(), k, j, i);
          Real rhocve_sum = 0.0;
          Real de_sum = 0.0;
          RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
          for (int m = 0; m < nmat; ++m) {
            auto &eose = electron_eos(eos_map[m]);
            const Real rhom = v(b, cm::rho(m), k, j, i);
            const Real fvm = v(b, ccmat::volume_fraction(m), k, j, i);
            rhocve_sum += rhom * fvm *
                          eose.SpecificHeatFromDensityTemperature(rhom, tele, lambda[m]);
            de_sum +=
                rhom * fvm *
                (eose.InternalEnergyFromDensityTemperature(rhom, tele, lambda[m]) -
                 eose.InternalEnergyFromDensityTemperature(rhom, tele_old, lambda[m]));
          }
          v_out(b, cv::diag_loc(), k, j, i) = rhocve_sum;
          v_rhs(b, cv::delta(), k, j, i) = de_sum;
        });
      });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief T_e -= delta, as T_e exp(-delta / T_e) where that would lower T_e by more than
//!        90%, which keeps it positive. Adds sum |delta| and sum T_e over the interior to
//!        l1, for the convergence test.
TaskStatus ApplyUpdate(MeshData<Real> *md_base, MeshData<Real> *md_u, reduce_t *l1) {
  auto v = riot::MakePack<cv::delta>(md_u);
  auto v_base = riot::MakePack<ccbulk::electron_temperature>(md_base);
  const int nblocks = v.GetNBlocks();

  using rt =
      RiotFlatReduce::ReductionType<RiotUtils::GlobalSum<Real, Kokkos::HostSpace, 2>>;
  const auto sums = rt::four_d(
      "GeneralizedOhm::ConductionChange",
      rt::GetIndexSpace(IndexDomain::interior, nblocks, md_u),
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                    RiotUtils::array_type<Real, 2> &lsum) {
        lsum.my_array[0] += std::abs(v(b, cv::delta(), k, j, i));
        lsum.my_array[1] += v_base(b, ccbulk::electron_temperature(), k, j, i);
      });
  RiotFlatLoop::four_d(
      "GeneralizedOhm::ApplyConductionUpdate",
      RiotFlatLoop::GetIndexSpace(IndexDomain::entire, nblocks, md_u),
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        Real &tele = v_base(b, ccbulk::electron_temperature(), k, j, i);
        const Real change = -v(b, cv::delta(), k, j, i);
        tele = change < -0.9 * tele ? tele * std::exp(change / tele) : tele + change;
      });
  Kokkos::fence();
  l1->val[0] += sums.my_array[0];
  l1->val[1] += sums.my_array[1];
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief Stop the iterations when sum |delta| / sum T_e is below the tolerance. After
//!        the maximum iterations the step continues from the last iterate, and the
//!        unconverged step is counted and reported.
TaskStatus Completion(std::shared_ptr<reduce_t> l1, std::shared_ptr<int> passes,
                      Mesh *pmesh, const int partition) {
  auto &pkg = pmesh->packages.Get("generalized_ohm");
  const int max_iterations = pkg->Param<int>("electron_conduction_iterations");
  const Real tolerance = pkg->Param<Real>("electron_conduction_tolerance");
  const Real change = l1->val[0] / std::max(l1->val[1], std::numeric_limits<Real>::min());
  const bool converged = change < tolerance;
  *passes += 1;
  if (partition == 0) {
    *pkg->MutableParam<int>("conduction_passes") = *passes;
    // A single iteration is the linearized step, which is not expected to converge
    if (!converged && *passes >= max_iterations && max_iterations > 1) {
      *pkg->MutableParam<int>("conduction_unconverged_steps") += 1;
      if (parthenon::Globals::my_rank == 0) {
        printf("WARNING: electron conduction did not converge in %i iterations "
               "(relative change %e, tolerance %e)\n",
               *passes, change, tolerance);
      }
    }
  }
  return converged ? TaskStatus::complete : TaskStatus::iterate;
}

//----------------------------------------------------------------------------------------
//! \brief Add -div q, held in delta of md_rhs, to the electron and total energies, and
//!        set the T_e change criterion of the timestep. T_e is the final iterate, the
//!        guess for the temperature of the new energy.
TaskStatus UpdateStateFromFluxes(MeshData<Real> *md_base, MeshData<Real> *md_rhs,
                                 const Real dt) {
  auto &pkg = md_base->GetParentPointer()->packages.Get("generalized_ohm");
  const Real T_scale_floor = pkg->Param<Real>("T_scale_floor");
  const Real fractional_change_scale = pkg->Param<Real>("fractional_change_scale");

  auto v = riot::MakePack<cv::delta>(md_rhs);
  auto v_base =
      riot::MakePack<ccbulk::electron_temperature, ccbulk::total_material_energy,
                     ccbulk::electron_internal_energy, cv::temperature_old,
                     cv::temp_tstep_criterion>(md_base);
  RiotFlatLoop::four_d(
      "GeneralizedOhm::UpdateStateFromConductionFluxes",
      RiotFlatLoop::GetIndexSpace(IndexDomain::interior, v.GetNBlocks(), md_rhs),
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const Real dE = -v(b, cv::delta(), k, j, i);
        v_base(b, ccbulk::electron_internal_energy(), k, j, i) += dE;
        v_base(b, ccbulk::total_material_energy(), k, j, i) += dE;
        // The ~logarithmic change of T_e, as in the ionization conduction
        const Real tele = v_base(b, ccbulk::electron_temperature(), k, j, i);
        const Real tele_old = v_base(b, cv::temperature_old(), k, j, i);
        const Real Tscale = std::max(tele, tele_old);
        const Real del = Tscale > T_scale_floor
                             ? std::abs(tele - tele_old) /
                                   ((Tscale + T_scale_floor) * fractional_change_scale)
                             : 0.0;
        v_base(b, cv::temp_tstep_criterion(), k, j, i) = std::min(del, 2.0) / dt;
      });
  return TaskStatus::complete;
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  bool GeneralizedOhm::InitializeElectronConduction
//! \brief Parameters and fields of the electron conduction; returns whether it is on
bool InitializeElectronConduction(StateDescriptor *pkg, ParameterInput *pin) {
  Params &params = pkg->AllParams();
  const bool electron_conduction =
      pin->GetOrAddBoolean("generalized_ohm", "electron_conduction", false,
                           "Nonlinear electron heat conduction step after the B solve");
  params.Add("electron_conduction", electron_conduction);
  if (!electron_conduction) return false;

  PARTHENON_REQUIRE_THROWS(pin->GetOrAddBoolean("physics", "ionization", false),
                           "generalized_ohm/electron_conduction needs physics/ionization "
                           "= true");
  PARTHENON_REQUIRE_THROWS(
      !pin->GetOrAddBoolean("ionization", "electron_thermal_conduction", false),
      "generalized_ohm/electron_conduction and ionization/electron_thermal_conduction "
      "are both electron conduction steps; enable only one");
  PARTHENON_REQUIRE_THROWS(pin->GetOrAddBoolean("parthenon/mesh", "multigrid", false),
                           "generalized_ohm/electron_conduction requires "
                           "parthenon/mesh/multigrid = true");

  const std::string model =
      pin->GetOrAddString("generalized_ohm", "electron_conductivity_model", "spitzer",
                          std::vector<std::string>{"constant", "power_law", "spitzer"},
                          "Electron conductivity: constant, the power law kappa_0 (T_e / "
                          "T_0)^n, or the Spitzer-Harm conductivity times kappa_0");
  params.Add("electron_conductivity_model", ConductivityFromString(model));
  params.Add("electron_conductivity",
             pin->GetOrAddReal("generalized_ohm", "electron_conductivity", 1.0,
                               "kappa_0 of the electron conductivity"));
  params.Add("electron_conductivity_temperature",
             pin->GetOrAddReal("generalized_ohm", "electron_conductivity_temperature",
                               1.0, "T_0 of the power_law electron conductivity"));
  const Real exponent =
      pin->GetOrAddReal("generalized_ohm", "electron_conductivity_exponent", 2.5,
                        "n of the power_law electron conductivity");
  params.Add("electron_conductivity_exponent", exponent);
  // The exponent s of the conductivity in T_e for the Newton Jacobian, d kappa / d T_e =
  // s kappa / T_e (5/2 for Spitzer, neglecting the Coulomb logarithm and the ionization)
  const Real slope = model == "constant" ? 0.0 : model == "power_law" ? exponent : 2.5;
  params.Add("electron_conductivity_slope", slope);

  const int iterations = pin->GetOrAddInteger(
      "generalized_ohm", "electron_conduction_iterations", 20,
      "Maximum nonlinear iterations of the electron conduction step (1 for the "
      "linearized step)");
  PARTHENON_REQUIRE_THROWS(iterations >= 1,
                           "generalized_ohm/electron_conduction_iterations must be >= 1");
  params.Add("electron_conduction_iterations", iterations);
  params.Add("electron_conduction_tolerance",
             pin->GetOrAddReal("generalized_ohm", "electron_conduction_tolerance", 1.0e-8,
                               "Relative L1 change of T_e at which the electron "
                               "conduction iterations stop"));
  const bool newton = pin->GetOrAddBoolean(
      "generalized_ohm", "electron_conduction_newton", false,
      "Newton (rather than lagged-coefficient) Jacobian of the electron conduction "
      "iterations");
  params.Add("electron_conduction_newton", newton);
  const Real flux_limiter =
      pin->GetOrAddReal("generalized_ohm", "electron_flux_limiter", 0.0,
                        "Electron heat flux limiter f, bounding the flux by f n_e k_B "
                        "T_e v_te; 0 for none");
  PARTHENON_REQUIRE_THROWS(flux_limiter >= 0.0,
                           "generalized_ohm/electron_flux_limiter must be non-negative");
  params.Add("electron_flux_limiter", flux_limiter);

  // The timestep limits the change of T_e in a step to about fractional_change_scale,
  // above T_scale_floor
  params.Add("fractional_change_scale",
             pin->GetOrAddReal("generalized_ohm", "fractional_change_scale", 0.1,
                               "Allowed fractional change of T_e in the electron "
                               "conduction step"));
  params.Add("T_scale_floor",
             pin->GetOrAddReal("generalized_ohm", "T_scale_floor", 1.0,
                               "Temperature below which the change of T_e does not "
                               "limit the timestep"));

  using namespace parthenon::refinement_ops;
  static const parthenon::MetadataFlag OperatorSplit =
      Metadata::GetOrAddFlag(riot::metadata::OperatorSplit);
  auto m_delta = Metadata({Metadata::Cell, Metadata::Derived, Metadata::FillGhost,
                           Metadata::WithFluxes, Metadata::GMGRestrict,
                           Metadata::GMGProlongate, OperatorSplit});
  m_delta.RegisterRefinementOps<ProlongatePiecewiseConstant, RestrictAverage>();
  pkg->AddField<cv::delta>(m_delta);
  auto m_Dcell =
      Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Cell, OperatorSplit});
  pkg->AddField<cv::Dcell>(m_Dcell);
  if (newton) pkg->AddField<cv::dDcell_dT>(m_Dcell);
  auto m_D = Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Face,
                       Metadata::GMGRestrict, Metadata::CellMemAligned, OperatorSplit});
  m_D.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
  pkg->AddField<cv::D>(m_D);
  auto m_c = Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Cell,
                       Metadata::GMGRestrict, OperatorSplit});
  m_c.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
  pkg->AddField<cv::diag_loc>(m_c);
  auto m = Metadata(
      {Metadata::Cell, Metadata::Intensive, Metadata::Derived, Metadata::OneCopy});
  pkg->AddField<cv::temperature_old>(m);
  pkg->AddField<cv::temp_tstep_criterion>(m);

  const std::string solver_params = "generalized_ohm/conduction_solver_params";
  if (newton) {
    params.Add("conduction_solver",
               std::make_shared<newton_solver_t>(base_container, u_container,
                                                 rhs_container, pin, solver_params));
  } else {
    params.Add("conduction_solver",
               std::make_shared<solver_t>(base_container, u_container, rhs_container, pin,
                                          solver_params));
  }
  // {sum |dT_e|, sum T_e} of an iteration. The reducer dups the communicator on
  // construction, so it is made once.
  params.Add("conduction_l1", std::make_shared<reduce_t>());
  // Iterations of the latest step (history output) and the steps that did not converge
  params.Add("conduction_passes", 0, Params::Mutability::Mutable);
  params.Add("conduction_unconverged_steps", 0, Params::Mutability::Mutable);
  // Added to the histories of the resistive solve, which are mutable
  parthenon::HstVar_list histories{};
  auto *hist = &histories;
  if (params.hasKey(parthenon::hist_param_key)) {
    hist = params.GetMutable<parthenon::HstVar_list>(parthenon::hist_param_key);
  }
  hist->emplace_back(parthenon::UserHistoryOperation::max, electron_conduction_iterations,
                     "electron_conduction_iterations");
  if (hist == &histories) pkg->AddParam<>(parthenon::hist_param_key, histories, true);
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  Real GeneralizedOhm::ElectronConductionTimestep
//! \brief The timestep at which the change of T_e of the latest step, about
//!        |T_e - T_e^n| / (T_e fractional_change_scale) per step, would be 1
Real ElectronConductionTimestep(MeshData<Real> *md) {
  auto v = riot::MakePack<cv::temp_tstep_criterion>(md);
  using rt = RiotUtils::ReductionType<Kokkos::Max<Real>>;
  auto idx_space = rt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
                                     parthenon::TopologicalElement::CC);
  const Real max_rate = RiotLoop::outer_reduce(
      idx_space, KOKKOS_LAMBDA(const rt::idx_range_t &idx_range, const int b) {
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        RiotLoop::inner_reduce(idx_range, [&](const auto idx, Real &lmax) {
          lmax = std::max(lmax, pv(cv::temp_tstep_criterion(), idx));
        });
      });
  // Before the first step the criterion is zero
  return max_rate > 0.0 ? 1.0 / max_rate : std::numeric_limits<Real>::max();
}

//----------------------------------------------------------------------------------------
//! \fn  Real GeneralizedOhm::electron_conduction_iterations
//! \brief Iterations of the latest electron conduction step (history output)
Real electron_conduction_iterations(MeshData<Real> *md) {
  return md->GetMeshPointer()
      ->packages.Get("generalized_ohm")
      ->Param<int>("conduction_passes");
}

//----------------------------------------------------------------------------------------
//! \fn  TaskCollection GeneralizedOhm::ElectronConductionStep
//! \brief Backward Euler step of the electron conduction (see the top of this file)
parthenon::TaskCollection ElectronConductionStep(Mesh *pmesh, parthenon::SimTime &tm,
                                                 const Real dt) {
  using parthenon::TaskID;
  using parthenon::TaskQualifier;
  parthenon::TaskCollection tc;
  TaskID none(0);

  auto &pkg = pmesh->packages.Get("generalized_ohm");
  const int iterations = pkg->Param<int>("electron_conduction_iterations");
  const bool newton = pkg->Param<bool>("electron_conduction_newton");
  auto l1 = pkg->Param<std::shared_ptr<reduce_t>>("conduction_l1");
  std::vector<std::string> solver_vars{ccbulk::electron_temperature::name(),
                                       cv::D::name(), cv::diag_loc::name(),
                                       cv::delta::name()};
  if (newton) {
    solver_vars.insert(solver_vars.end(), {cv::Dcell::name(), cv::dDcell_dT::name()});
  }

  const int num_partitions = pmesh->DefaultNumPartitions();
  parthenon::TaskRegion &tr = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &tl = tr[i];
    auto &md_base = pmesh->mesh_data.GetOrAdd("base", i);
    auto &md = pmesh->mesh_data.Add(base_container, md_base, solver_vars);
    auto &md_u = pmesh->mesh_data.Add(u_container, md, {cv::delta::name()});
    auto &md_rhs = pmesh->mesh_data.Add(rhs_container, md, {cv::delta::name()});
    // The solver base container on the multigrid levels, which setup fills with the
    // restricted coefficients
    RiotUtils::AddMultigridSolverContainers(pmesh, i, base_container, solver_vars);

    auto add_solve = [i, pmesh](parthenon::TaskList &tl, auto solver, const TaskID dep) {
      auto setup = solver->AddSetupTasks(tl, dep, i, pmesh);
      return solver->AddTasks(tl, setup, i, pmesh);
    };

    auto store = tl.AddTask(none, StoreTemperature, md_base.get());
    auto [itl, iterate] = tl.AddSublist(store, {1, iterations});
    {
      auto passes = std::make_shared<int>(0);
      auto reset = itl.AddTask(
          TaskQualifier::once_per_region | TaskQualifier::local_sync, none,
          [](reduce_t *l1) {
            l1->val.assign(2, 0.0);
            return TaskStatus::complete;
          },
          l1.get());
      auto coef = itl.AddTask(reset, CalculateConduction, md_base.get(), md.get(), dt);
      auto local = itl.AddTask(reset, SetLocal, md_base.get(), md.get(), md_rhs.get());
      auto flux = itl.AddTask(
          coef,
          Ionization::CalculateRHSFluxes<ccbulk::electron_temperature, cv::D, cv::delta>,
          md, md_rhs);
      auto rhs =
          Ionization::AddFluxContribution<cv::delta>(itl, flux | local, md, md_rhs);
      TaskID solve;
      if (newton) {
        auto slope = itl.AddTask(coef, SetNewtonCoefficient, md_base.get());
        solve = add_solve(
            itl, pkg->Param<std::shared_ptr<newton_solver_t>>("conduction_solver"),
            rhs | slope);
      } else {
        solve = add_solve(itl, pkg->Param<std::shared_ptr<solver_t>>("conduction_solver"),
                          rhs);
      }
      // delta in the ghosts, so the iterate is current there for the coefficients
      auto exchange = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
          solve, itl, md_u, pmesh->multilevel);
      // local_sync, so every partition has added its sums before the reduction starts
      auto update = itl.AddTask(TaskQualifier::local_sync, exchange, ApplyUpdate,
                                md_base.get(), md_u.get(), l1.get());
      auto start = itl.AddTask(TaskQualifier::once_per_region, update,
                               &reduce_t::StartReduce, l1.get(), MPI_SUM);
      auto reduce =
          itl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync, start,
                      &reduce_t::CheckReduce, l1.get());
      itl.AddTask(TaskQualifier::completion, reduce, Completion, l1, passes, pmesh, i);
    }
    // Update the energies by the divergence of the heat flux of the final iterate, with
    // the coefficients of the last iteration, so the step conserves energy whatever the
    // tolerances
    auto flux = tl.AddTask(
        iterate,
        Ionization::CalculateRHSFluxes<ccbulk::electron_temperature, cv::D, cv::delta>,
        md, md_rhs);
    auto zero = tl.AddTask(
        flux, parthenon::solvers::utils::SetToZero<parthenon::TypeList<cv::delta>>,
        md_rhs);
    auto div = Ionization::AddFluxContribution<cv::delta>(tl, zero, md, md_rhs);
    auto update = tl.AddTask(div, UpdateStateFromFluxes, md_base.get(), md_rhs.get(), dt);
    RiotUtils::AddOperatorSplitFinalizeTasks(tl, update, md_base);
  }
  return tc;
}

} // namespace GeneralizedOhm
