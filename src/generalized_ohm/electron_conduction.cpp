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
//   E_e(T_e) - E_e(T_e^*) + div q(T_e) = 0,  q = -dt kappa(T_e) grad T_e,
// solved by iterating the linearized solve (rho c_ve + div q') delta = residual with
// kappa and c_ve at the latest iterate, T_e -= delta. The first iteration is the
// linearized step. The energies are then updated by the divergence of the heat flux of
// the final iterate, so the step conserves energy whatever the tolerances. In a
// magnetized plasma (the braginskii model), kappa = kappa_perp I + (kappa_par -
// kappa_perp) bhat bhat, the isotropic kappa_perp part on the faces and the positive
// semi-definite correction from the cell gradient (SetAnisoCellFlux, AddAnisoFluxes).
// T_e^* is the temperature after the field step. The flux limiter divides kappa, and the
// thermoelectric coefficients of both steps, by a cell factor of T_e^n that is fixed for
// the step (StartElectronStep).

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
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
#include "transport_coefficients.hpp"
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
using parthenon::solvers::BiCGSTABSolver;

//! The electron conductivity: a constant kappa_0, the power law kappa_0 (T_e / T_0)^n,
//! kappa_0 times the Spitzer-Harm conductivity, averaged over the materials by volume, or
//! kappa_0 times the Braginskii conductivity tensor of a magnetized plasma, whose
//! parallel part is the Spitzer-Harm conductivity
enum class Conductivity { Constant, PowerLaw, Spitzer, Braginskii };

Conductivity ConductivityFromString(const std::string &model) {
  if (model == "constant") return Conductivity::Constant;
  if (model == "power_law") return Conductivity::PowerLaw;
  if (model == "braginskii") return Conductivity::Braginskii;
  return Conductivity::Spitzer;
}

//----------------------------------------------------------------------------------------
//! \brief The braginskii conductivity in the cells of md, the entire domain: Dcell = dt
//!        kappa_perp and Daniso = W = dt (kappa_par - kappa_perp) bhat bhat, the
//!        correction to the isotropic dt kappa_perp (not the full tensor) in Voigt order
//!        (xx, yy, zz, yz, zx, xy). kappa_par is the conductivity of the spitzer model
//!        and kappa_perp = kappa_par r, with r the ratio of
//!        BraginskiiElectronConductivity at the Hall parameter of each material, whose
//!        conductivities are summed with their volume fractions. bhat, the direction of
//!        the cell field, is zero at B = 0, where r = 1. With newton, dDcell_dT is the
//!        derivative of Dcell, d ln kappa_perp / d ln T_e = 5/2 + 3/2 d ln r / d ln x_e
//!        with x_e ~ T_e^3/2 (neglecting the Coulomb logarithm and the ionization). The
//!        derivatives of W are left out of the Jacobian. With wedge, also righi_leduc =
//!        dt kappa_wedge bhat, with kappa_wedge = kappa_par r_wedge and r_wedge the ratio
//!        of the cross-field to the parallel conductivity of
//!        BraginskiiElectronConductivity, for the Righi-Leduc heat flux. Every
//!        coefficient is divided by 1 + heat_flux_ratio (HeatFluxRatio).
template <bool newton, bool wedge>
void BraginskiiCellConduction(MeshData<Real> *md, const Real dt) {
  using TE = parthenon::TopologicalElement;
  auto pm = md->GetParentPointer();
  auto &pkg = pm->packages.Get("generalized_ohm");
  const Real kappa0 = pkg->Param<Real>("electron_conductivity");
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

  auto v = riot::MakePack<
      cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::electron_temperature,
      ccbulk::temperature, cm::ionization_zbar, ccmat::volume_fraction, ccbulk::bfield,
      cv::Dcell, cv::dDcell_dT, cv::Daniso, cv::righi_leduc, cv::heat_flux_ratio>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::entire, 0, v.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
        auto d_perp = RiotLoop::make_var_view(idx_range, v, cv::Dcell());
        // The sum of dt (kappa_par - kappa_perp) goes in the first component of Daniso
        auto d_aniso = RiotLoop::make_var_view(idx_range, v, cv::Daniso(0));
        // dDcell_dT is only registered, and so only viewed, with newton
        auto dd_dt = [&]() {
          if constexpr (newton) {
            return RiotLoop::make_var_view(idx_range, v, cv::dDcell_dT());
          } else {
            return d_perp;
          }
        }();
        // righi_leduc is only registered, and so only viewed, with wedge. The sum of dt
        // kappa_wedge goes in its first component.
        auto righi_leduc_view = [&](const int n) {
          if constexpr (wedge) {
            return RiotLoop::make_var_view(idx_range, v, cv::righi_leduc(n));
          } else {
            return d_perp;
          }
        };
        [[maybe_unused]] auto d_wedge = righi_leduc_view(0);
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        auto bx = RiotLoop::make_var_view(idx_range, v, ccbulk::bfield(0));
        auto by = RiotLoop::make_var_view(idx_range, v, ccbulk::bfield(1));
        auto bz = RiotLoop::make_var_view(idx_range, v, ccbulk::bfield(2));
        auto limit = RiotLoop::make_var_view(idx_range, v, cv::heat_flux_ratio());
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
            // The Hall parameter with the floors of SpitzerHarmConductivity
            const Real zbarf = std::max(zbarm(kji), zbar_floor);
            const Real nif = std::max(ni, ni_floor);
            const Real nef = std::max(zbarm(kji) * ni, zbar_floor * ni_floor);
            const Real clog = Ionization::EvaluateCoulombLogarithm(
                tele(kji), tion(kji), nef, nif, mi, zbarf, log_kind);
            const Real tau =
                Transport::ElectronCollisionTime(nef, tele(kji), zbarf, clog);
            const Real bmag = std::sqrt(SQR(bx(kji)) + SQR(by(kji)) + SQR(bz(kji)));
            const Real x = Transport::HallParameter(bmag, tau);
            const auto ratio = Transport::BraginskiiElectronConductivity(zbarf, x);
            const Real d_par = dt * kappa0 * fvm(kji) * kappa / (1.0 + limit(kji));
            const Real d = d_par * ratio.perp / ratio.par;
            d_perp(kji) = (m == 0) ? d : d_perp(kji) + d;
            d_aniso(kji) = (m == 0) ? d_par - d : d_aniso(kji) + d_par - d;
            if constexpr (wedge) {
              const Real dw = d_par * ratio.wedge / ratio.par;
              d_wedge(kji) = (m == 0) ? dw : d_wedge(kji) + dw;
            }
            if constexpr (newton) {
              const Real dd =
                  d *
                  (2.5 +
                   1.5 * Transport::BraginskiiPerpendicularConductivitySlope(zbarf, x)) /
                  tele(kji);
              dd_dt(kji) = (m == 0) ? dd : dd_dt(kji) + dd;
            }
          });
          idx_range.TeamBarrier();
        }
        auto w1 = RiotLoop::make_var_view(idx_range, v, cv::Daniso(1));
        auto w2 = RiotLoop::make_var_view(idx_range, v, cv::Daniso(2));
        auto w3 = RiotLoop::make_var_view(idx_range, v, cv::Daniso(3));
        auto w4 = RiotLoop::make_var_view(idx_range, v, cv::Daniso(4));
        auto w5 = RiotLoop::make_var_view(idx_range, v, cv::Daniso(5));
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Real bsq = SQR(bx(kji)) + SQR(by(kji)) + SQR(bz(kji));
          const Real scale = bsq > 0.0 ? std::max(d_aniso(kji), 0.0) / bsq : 0.0;
          const Real b[3] = {bx(kji), by(kji), bz(kji)};
          d_aniso(kji) = scale * b[0] * b[0];
          w1(kji) = scale * b[1] * b[1];
          w2(kji) = scale * b[2] * b[2];
          w3(kji) = scale * b[1] * b[2];
          w4(kji) = scale * b[2] * b[0];
          w5(kji) = scale * b[0] * b[1];
        });
        if constexpr (wedge) {
          auto wy = righi_leduc_view(1);
          auto wz = righi_leduc_view(2);
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real bmag = std::sqrt(SQR(bx(kji)) + SQR(by(kji)) + SQR(bz(kji)));
            const Real scale = bmag > 0.0 ? d_wedge(kji) / bmag : 0.0;
            d_wedge(kji) = scale * bx(kji);
            wy(kji) = scale * by(kji);
            wz(kji) = scale * bz(kji);
          });
        }
      });
}

//----------------------------------------------------------------------------------------
//! \brief Dcell = dt kappa / (1 + heat_flux_ratio) in the cells of md, the entire domain,
//!        with the flux limiter of HeatFluxRatio
template <Conductivity model>
void CellConduction(MeshData<Real> *md, const Real dt) {
  using TE = parthenon::TopologicalElement;
  auto pm = md->GetParentPointer();
  auto &pkg = pm->packages.Get("generalized_ohm");
  const Real kappa0 = pkg->Param<Real>("electron_conductivity");
  if constexpr (model == Conductivity::Braginskii) {
    if (pkg->Param<bool>("electron_conduction_newton")) {
      BraginskiiCellConduction<true, false>(md, dt);
    } else {
      BraginskiiCellConduction<false, false>(md, dt);
    }
  } else if constexpr (model == Conductivity::Spitzer) {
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
                            cm::ionization_zbar, ccmat::volume_fraction, cv::Dcell,
                            cv::heat_flux_ratio>(md);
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
          auto limit = RiotLoop::make_var_view(idx_range, v, cv::heat_flux_ratio());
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
              const Real d = dt * kappa0 * fvm(kji) * kappa / (1.0 + limit(kji));
              d_cell(kji) = (m == 0) ? d : d_cell(kji) + d;
            });
            idx_range.TeamBarrier();
          }
        });
  } else {
    const Real inv_t0 = 1.0 / pkg->Param<Real>("electron_conductivity_temperature");
    const Real n = pkg->Param<Real>("electron_conductivity_exponent");
    auto v =
        riot::MakePack<ccbulk::electron_temperature, cv::Dcell, cv::heat_flux_ratio>(md);
    RiotFlatLoop::four_d(
        "GeneralizedOhm::CellConduction",
        RiotFlatLoop::GetIndexSpace(IndexDomain::entire, v.GetNBlocks(), md),
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          Real kappa = kappa0;
          if constexpr (model == Conductivity::PowerLaw) {
            kappa *= std::pow(v(b, ccbulk::electron_temperature(), k, j, i) * inv_t0, n);
          }
          v(b, cv::Dcell(), k, j, i) =
              dt * kappa / (1.0 + v(b, cv::heat_flux_ratio(), k, j, i));
        });
  }
}

//----------------------------------------------------------------------------------------
//! \brief Call f with the conductivity model as a std::integral_constant
template <class F>
void DispatchConductivity(const Conductivity model, F &&f) {
  using C = Conductivity;
  switch (model) {
  case C::Constant:
    f(std::integral_constant<C, C::Constant>());
    break;
  case C::PowerLaw:
    f(std::integral_constant<C, C::PowerLaw>());
    break;
  case C::Spitzer:
    f(std::integral_constant<C, C::Spitzer>());
    break;
  case C::Braginskii:
    f(std::integral_constant<C, C::Braginskii>());
    break;
  }
}

//----------------------------------------------------------------------------------------
//! \brief Average Dcell of md to the faces of md_out, D = (D_L + D_R) / 2
void DiffusionToFaces(MeshData<Real> *md, MeshData<Real> *md_out) {
  using TE = parthenon::TopologicalElement;
  auto v = riot::MakePack<cv::Dcell>(md);
  auto v_out = riot::MakePack<cv::D>(md_out);
  const int ndim = md->GetParentPointer()->ndim;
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
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            v_out(b, te, cv::D(), k, j, i) =
                0.5 * (v(b, cv::Dcell(), k, j, i) +
                       v(b, cv::Dcell(), k - koff, j - joff, i - ioff));
          });
        });
  }
}

//----------------------------------------------------------------------------------------
//! \brief The diffusion coefficients at the current T_e: Dcell = dt kappa in the cells
//!        of md and the face D in md_out, both limited by the heat_flux_ratio of the
//!        start of the step. With the braginskii model, kappa is kappa_perp, and Daniso
//!        and the correction flux aniso_flux of T_e are set as well.
TaskStatus CalculateConduction(MeshData<Real> *md, MeshData<Real> *md_out,
                               const Real dt) {
  auto &pkg = md->GetParentPointer()->packages.Get("generalized_ohm");
  DispatchConductivity(pkg->Param<Conductivity>("electron_conductivity_model"),
                       [&](auto model_t) {
                         constexpr Conductivity model = decltype(model_t)::value;
                         CellConduction<model>(md, dt);
                         // The correction flux of T_e, for the residual
                         if constexpr (model == Conductivity::Braginskii) {
                           SetAnisoCellFlux<ccbulk::electron_temperature>(md, md_out);
                         }
                       });
  DiffusionToFaces(md, md_out);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief heat_flux_ratio = |q| / (f q_fs) in the interior cells of md, from the heat
//!        flux q of the unlimited conductivity of the current T_e, the free-streaming
//!        flux q_fs = n_e k_B T_e sqrt(k_B T_e / m_e) and the electron_flux_limiter f.
//!        Each face has the ratio of its face-normal flux, isotropic plus anisotropic
//!        correction (AnisoFaceFlux), to the mean q_fs of its two cells, and the
//!        component along each direction is the larger of the two faces of the cell, so
//!        a cold cell ahead of a front sees the flux into it, against the q_fs of the hot
//!        side. The conductivities of the step are divided by 1 + heat_flux_ratio, which
//!        bounds |q| by about f q_fs.
template <bool anisotropic>
void HeatFluxRatio(MeshData<Real> *md, const Real flux_limiter) {
  using TE = parthenon::TopologicalElement;
  using Ionization::CouplingModelConstants::kberg;
  using Ionization::CouplingModelConstants::me;
  using tele = ccbulk::electron_temperature;
  auto v = riot::MakePack<cv::Dcell, tele, ccbulk::electron_number_density,
                          cv::aniso_flux, cv::heat_flux_ratio>(md);
  const int ndim = md->GetParentPointer()->ndim;
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  // The stencil reaches both neighbors in each direction, so this loop uses (k, j, i)
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto &coords = v.GetCoordinates(b);
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          auto free_streaming = [&](const int kc, const int jc, const int ic) {
            const Real kt = kberg * v(b, tele(), kc, jc, ic);
            return v(b, ccbulk::electron_number_density(), kc, jc, ic) * kt *
                   std::sqrt(kt / me);
          };
          // The face-normal flux through the low face of cell (k, j, i) along dim over
          // the free-streaming flux of the face, the mean of its two cells, which the
          // hot cell sets at a front
          auto face_ratio = [&](const int dim, const int kf, const int jf,
                                const int if_) {
            const int io = dim == 0;
            const int jo = dim == 1;
            const int ko = dim == 2;
            Real q =
                0.5 *
                (v(b, cv::Dcell(), kf, jf, if_) +
                 v(b, cv::Dcell(), kf - ko, jf - jo, if_ - io)) *
                (v(b, tele(), kf, jf, if_) - v(b, tele(), kf - ko, jf - jo, if_ - io)) /
                coords.Dxc(dim + 1, kf, jf, if_);
            if constexpr (anisotropic) {
              q += AnisoFaceFlux(coords, v, b, dim, kf, jf, if_, ko, jo, io);
            }
            return parthenon::robust::ratio(
                std::abs(q), 0.5 * flux_limiter *
                                 (free_streaming(kf, jf, if_) +
                                  free_streaming(kf - ko, jf - jo, if_ - io)));
          };
          Real g2 = 0.0;
          for (int dim = 0; dim < ndim; ++dim) {
            const Real g =
                std::max(face_ratio(dim, k, j, i),
                         face_ratio(dim, k + (dim == 2), j + (dim == 1), i + (dim == 0)));
            g2 += g * g;
          }
          // Bounded, so that it can be prolongated
          v(b, cv::heat_flux_ratio(), k, j, i) =
              std::min(std::sqrt(g2), parthenon::robust::LARGE<Real>());
        });
      });
}

//----------------------------------------------------------------------------------------
//! \brief At the start of the step of the generalized Ohm's law, store T_e^n in
//!        temp_tstep_criterion, for the T_e change criterion of the timestep at the end
//!        of the electron step, and with the flux limiter set heat_flux_ratio from the
//!        unlimited conductivity of T_e^n (HeatFluxRatio). It is fixed for the step, and
//!        limits kappa and the thermoelectric coefficients of both the field and
//!        electron steps alike. The ghosts of heat_flux_ratio are left to an exchange.
TaskStatus StartElectronStep(MeshData<Real> *md) {
  auto &pkg = md->GetParentPointer()->packages.Get("generalized_ohm");
  const Real flux_limiter = pkg->Param<Real>("electron_flux_limiter");
  auto v = riot::MakePack<ccbulk::electron_temperature, cv::temp_tstep_criterion,
                          cv::heat_flux_ratio>(md);
  RiotFlatLoop::four_d(
      "GeneralizedOhm::StartElectronStep",
      RiotFlatLoop::GetIndexSpace(IndexDomain::entire, v.GetNBlocks(), md),
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        v(b, cv::temp_tstep_criterion(), k, j, i) =
            v(b, ccbulk::electron_temperature(), k, j, i);
        // The unlimited conductivity
        v(b, cv::heat_flux_ratio(), k, j, i) = 0.0;
      });
  if (flux_limiter > 0.0) {
    DispatchConductivity(pkg->Param<Conductivity>("electron_conductivity_model"),
                         [&](auto model_t) {
                           constexpr Conductivity model = decltype(model_t)::value;
                           constexpr bool anisotropic = model == Conductivity::Braginskii;
                           CellConduction<model>(md, 1.0);
                           if constexpr (anisotropic) {
                             SetAnisoCellFlux<ccbulk::electron_temperature>(md, md);
                           }
                           HeatFluxRatio<anisotropic>(md, flux_limiter);
                         });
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
//! \brief Add the anisotropic correction of T_e to the fluxes of delta of md_rhs. With
//!        recompute, the correction flux is first set again from the T_e of md, since
//!        the operator of the solve overwrites it.
TaskStatus AddAnisoRHSFluxes(MeshData<Real> *md, MeshData<Real> *md_rhs,
                             const bool recompute) {
  if (recompute) SetAnisoCellFlux<ccbulk::electron_temperature>(md, md);
  AddAnisoFluxes<cv::delta>(md, md_rhs);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief Add the Peltier heat flux of the thermoelectric coupling, dt q with q = -T_e p
//!        and p = chi k_B beta . J (SetPeltierCellFlux, with the Ettingshausen part
//!        nu B x J if the package has it), to the fluxes of delta of
//!        md_rhs: -dt (V_L T_L p_L + V_R T_R p_R) / (2 A dx) on the face between cells L
//!        and R, as the anisotropic correction (AnisoFaceFlux), whose divergence is the
//!        adjoint of the cell gradient of the Seebeck EMF (SetSeebeckCellEMF). T_e is the
//!        iterate, and J that of B^{n+1}. The flux is not in the Jacobian.
TaskStatus AddPeltierFluxes(MeshData<Real> *md, MeshData<Real> *md_rhs, const Real dt) {
  using TE = parthenon::TopologicalElement;
  using parthenon::PDOpt;
  using tele = ccbulk::electron_temperature;
  const int ndim = md->GetMeshPointer()->ndim;
  auto v = riot::MakePack<tele, cv::peltier>(md);
  auto v_rhs = riot::MakePack<cv::delta>(md_rhs, std::vector<int>{},
                                         std::set<PDOpt>{PDOpt::WithFluxes});
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  for (int dim = 0; dim < ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    const int io = dim == 0;
    const int jo = dim == 1;
    const int ko = dim == 2;
    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    auto idx_space =
        lt::GetIndexSpace(IndexDomain::interior, 0, v_rhs.GetNBlocks(), md_rhs, te);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          const auto &coords = v.GetCoordinates(b);
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            const Real area = coords.FaceArea(dim + 1, k, j, i);
            const Real sum = coords.CellVolume(k, j, i) * v(b, tele(), k, j, i) *
                                 v(b, cv::peltier(dim), k, j, i) +
                             coords.CellVolume(k - ko, j - jo, i - io) *
                                 v(b, tele(), k - ko, j - jo, i - io) *
                                 v(b, cv::peltier(dim), k - ko, j - jo, i - io);
            if (area > 0.0) {
              v_rhs.flux(b, dim + 1, cv::delta(), k, j, i) -=
                  dt * 0.5 * sum / (area * coords.Dxc(dim + 1, k, j, i));
            }
          });
        });
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief Store T_e at the start of the electron step, T_e^* after the field step, in
//!        temperature_old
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
//!        md_out and, with residual, the local part of the residual, sum_m f_m rho_m
//!        (e_m(T_e) - e_m(T_e^*)), in delta of md_rhs, with T_e^* from temperature_old
template <bool residual>
void LocalTerms(MeshData<Real> *md, MeshData<Real> *md_out, MeshData<Real> *md_rhs) {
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
            if constexpr (residual) {
              de_sum +=
                  rhom * fvm *
                  (eose.InternalEnergyFromDensityTemperature(rhom, tele, lambda[m]) -
                   eose.InternalEnergyFromDensityTemperature(rhom, tele_old, lambda[m]));
            }
          }
          v_out(b, cv::diag_loc(), k, j, i) = rhocve_sum;
          if constexpr (residual) v_rhs(b, cv::delta(), k, j, i) = de_sum;
        });
      });
}

TaskStatus SetLocal(MeshData<Real> *md, MeshData<Real> *md_out, MeshData<Real> *md_rhs) {
  LocalTerms<true>(md, md_out, md_rhs);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \brief righi_leduc = dt kappa_wedge bhat of the current state in the cells of md, the
//!        entire domain, and on the edges (SetRighiLeducEdges), for the Righi-Leduc heat
//!        flux (AddRighiLeducFluxes)
TaskStatus SetRighiLeducCoefficient(MeshData<Real> *md, const Real dt) {
  BraginskiiCellConduction<false, true>(md, dt);
  return SetRighiLeducEdges(md);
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
    // The most linear iterations of an iteration of the step
    const int linear =
        pkg->Param<std::shared_ptr<parthenon::solvers::SolverBase>>("conduction_solver")
            ->GetFinalIterations();
    int *max_linear = pkg->MutableParam<int>("conduction_solver_iterations");
    *max_linear = (*passes == 1) ? linear : std::max(*max_linear, linear);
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
//!        set the T_e change criterion of the timestep from the change of T_e across the
//!        step of the generalized Ohm's law, field step included, with T_e^n held in
//!        temp_tstep_criterion (StartElectronStep). T_e is the final iterate, the guess
//!        for the temperature of the new energy.
TaskStatus UpdateStateFromFluxes(MeshData<Real> *md_base, MeshData<Real> *md_rhs,
                                 const Real dt) {
  auto &pkg = md_base->GetParentPointer()->packages.Get("generalized_ohm");
  const Real T_scale_floor = pkg->Param<Real>("T_scale_floor");
  const Real fractional_change_scale = pkg->Param<Real>("fractional_change_scale");

  auto v = riot::MakePack<cv::delta>(md_rhs);
  auto v_base =
      riot::MakePack<ccbulk::electron_temperature, ccbulk::total_material_energy,
                     ccbulk::electron_internal_energy, cv::temp_tstep_criterion>(md_base);
  RiotFlatLoop::four_d(
      "GeneralizedOhm::UpdateStateFromConductionFluxes",
      RiotFlatLoop::GetIndexSpace(IndexDomain::interior, v.GetNBlocks(), md_rhs),
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const Real dE = -v(b, cv::delta(), k, j, i);
        v_base(b, ccbulk::electron_internal_energy(), k, j, i) += dE;
        v_base(b, ccbulk::total_material_energy(), k, j, i) += dE;
        // The ~logarithmic change of T_e, as in the ionization conduction
        const Real tele = v_base(b, ccbulk::electron_temperature(), k, j, i);
        const Real tele_old = v_base(b, cv::temp_tstep_criterion(), k, j, i);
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
  // The Righi-Leduc heat flux -kappa_wedge bhat x grad T_e of the braginskii model,
  // upwinded and explicit
  const bool righi_leduc = pin->GetOrAddBoolean(
      "generalized_ohm", "righi_leduc", false,
      "Righi-Leduc effect of the braginskii conductivity: the cross-field heat flux");
  params.Add("righi_leduc", righi_leduc);
  if (!electron_conduction) {
    PARTHENON_REQUIRE_THROWS(!righi_leduc, "generalized_ohm/righi_leduc needs "
                                           "electron_conduction = true");
    return false;
  }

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

  const std::string model = pin->GetOrAddString(
      "generalized_ohm", "electron_conductivity_model", "spitzer",
      std::vector<std::string>{"constant", "power_law", "spitzer", "braginskii"},
      "Electron conductivity: constant, the power law kappa_0 (T_e / T_0)^n, the "
      "Spitzer-Harm conductivity times kappa_0, or the Braginskii conductivity "
      "tensor of a magnetized plasma times kappa_0");
  params.Add("electron_conductivity_model", ConductivityFromString(model));
  const bool anisotropic = model == "braginskii";
  PARTHENON_REQUIRE_THROWS(!anisotropic || pin->GetOrAddBoolean("physics", "mhd", false),
                           "The braginskii electron conductivity needs physics/mhd = "
                           "true");
  PARTHENON_REQUIRE_THROWS(!anisotropic || parthenon::Globals::nghost > 1,
                           "The braginskii electron conductivity needs nghost >= 2");
  PARTHENON_REQUIRE_THROWS(!righi_leduc || anisotropic,
                           "generalized_ohm/righi_leduc needs "
                           "electron_conductivity_model = braginskii");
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
  // s kappa / T_e (5/2 for Spitzer, neglecting the Coulomb logarithm and the ionization).
  // The braginskii model sets the derivative itself.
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
      "generalized_ohm", "electron_conduction_newton", true,
      "Newton (rather than lagged-coefficient, Picard) Jacobian of the electron "
      "conduction iterations");
  params.Add("electron_conduction_newton", newton);
  const Real flux_limiter =
      pin->GetOrAddReal("generalized_ohm", "electron_flux_limiter", 0.0,
                        "Electron heat flux limiter f, bounding the flux by about f "
                        "n_e k_B T_e v_te, of kappa and beta alike; 0 for none");
  PARTHENON_REQUIRE_THROWS(flux_limiter >= 0.0,
                           "generalized_ohm/electron_flux_limiter must be non-negative");
  params.Add("electron_flux_limiter", flux_limiter);

  // The timestep limits the change of T_e in a step to about fractional_change_scale,
  // above T_scale_floor
  params.Add("fractional_change_scale",
             pin->GetOrAddReal("generalized_ohm", "fractional_change_scale", 0.1,
                               "Allowed fractional change of T_e in the step of the "
                               "generalized Ohm's law"));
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
  if (anisotropic) {
    // The tensor W restricts by volume average to the multigrid levels, where it stays
    // positive semi-definite, and is exchanged there
    auto m_tensor = Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Cell,
                              Metadata::FillGhost, Metadata::GMGRestrict, OperatorSplit},
                             std::vector<int>{6});
    m_tensor.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage>();
    pkg->AddField<cv::Daniso>(m_tensor);
    auto m_aniso = Metadata({Metadata::Derived, Metadata::OneCopy, Metadata::Cell,
                             Metadata::Vector, OperatorSplit},
                            std::vector<int>{3});
    pkg->AddField<cv::aniso_flux>(m_aniso);
    if (righi_leduc) {
      pkg->AddField<cv::righi_leduc>(m_aniso);
      // The Righi-Leduc velocity, whose edge fluxes hold the edge w
      pkg->AddField<cv::righi_leduc_velocity>(
          Metadata({Metadata::Face, Metadata::Derived, Metadata::OneCopy,
                    Metadata::WithFluxes, OperatorSplit}));
    }
  }
  // The Peltier flux of the thermoelectric coupling (InitializeResistivity checks the
  // requirements)
  if (params.Get<bool>("thermoelectric")) {
    pkg->AddField<cv::peltier>(Metadata({Metadata::Derived, Metadata::OneCopy,
                                         Metadata::Cell, Metadata::Vector, OperatorSplit},
                                        std::vector<int>{3}));
  }

  const std::string solver_params = "generalized_ohm/conduction_solver_params";
  auto make_solver =
      [&](auto equation) -> std::shared_ptr<parthenon::solvers::SolverBase> {
    return std::make_shared<BiCGSTABSolver<decltype(equation)>>(
        base_container, u_container, rhs_container, pin, solver_params, equation);
  };
  std::shared_ptr<parthenon::solvers::SolverBase> solver;
  if (newton && anisotropic) {
    solver = make_solver(ConductionOperator<true, true>());
  } else if (newton) {
    solver = make_solver(ConductionOperator<true, false>());
  } else if (anisotropic) {
    solver = make_solver(ConductionOperator<false, true>());
  } else {
    solver = make_solver(ConductionEquation());
  }
  params.Add("conduction_solver", solver);
  // {sum |dT_e|, sum T_e} of an iteration. The reducer dups the communicator on
  // construction, so it is made once.
  params.Add("conduction_l1", std::make_shared<reduce_t>());
  // Iterations of the latest step (history output) and the steps that did not converge
  params.Add("conduction_passes", 0, Params::Mutability::Mutable);
  params.Add("conduction_unconverged_steps", 0, Params::Mutability::Mutable);
  params.Add("conduction_solver_iterations", 0, Params::Mutability::Mutable);
  // Added to the histories of the resistive solve, which are mutable
  parthenon::HstVar_list histories{};
  auto *hist = &histories;
  if (params.hasKey(parthenon::hist_param_key)) {
    hist = params.GetMutable<parthenon::HstVar_list>(parthenon::hist_param_key);
  }
  hist->emplace_back(parthenon::UserHistoryOperation::max, electron_conduction_iterations,
                     "electron_conduction_iterations");
  hist->emplace_back(parthenon::UserHistoryOperation::max,
                     electron_conduction_solver_iterations,
                     "electron_conduction_solver_iterations");
  if (hist == &histories) pkg->AddParam<>(parthenon::hist_param_key, histories, true);
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn  Real GeneralizedOhm::ElectronConductionTimestep
//! \brief The timestep at which the change of T_e of the latest step of the generalized
//!        Ohm's law, about |T_e - T_e^n| / (T_e fractional_change_scale) per step, would
//!        be 1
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
//! \fn  TaskID GeneralizedOhm::AddStartElectronStepTasks
//! \brief The first tasks of the step of the generalized Ohm's law, before the field step
//!        if there is one: T_e^n for the timestep and, with the flux limiter, the
//!        heat_flux_ratio of T_e^n with its ghosts (StartElectronStep)
parthenon::TaskID AddStartElectronStepTasks(parthenon::TaskList &tl,
                                            parthenon::TaskID dependency,
                                            std::shared_ptr<MeshData<Real>> &md_base) {
  auto pmesh = md_base->GetMeshPointer();
  auto start = tl.AddTask(dependency, StartElectronStep, md_base.get());
  if (!(pmesh->packages.Get("generalized_ohm")->Param<Real>("electron_flux_limiter") >
        0.0)) {
    return start;
  }
  auto &md_ratio =
      pmesh->mesh_data.Add("gol_heat_flux_ratio", md_base, {cv::heat_flux_ratio::name()});
  return parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
      start, tl, md_ratio, pmesh->multilevel);
}

//----------------------------------------------------------------------------------------
//! \fn  Real GeneralizedOhm::RighiLeducTimestep
//! \brief The time in which the Righi-Leduc flux of the current state carries the heat of
//!        a cell out of it (RighiLeducAdvectionTime), the limit of its explicit step
Real RighiLeducTimestep(MeshData<Real> *md) {
  // The edge w uncorrected at fine-coarse boundaries, enough for the estimate
  SetRighiLeducCoefficient(md, 1.0);
  SetRighiLeducVelocity(md);
  LocalTerms<false>(md, md, md);
  return RighiLeducAdvectionTime(md);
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
//! \fn  Real GeneralizedOhm::electron_conduction_solver_iterations
//! \brief The most linear solver iterations of an iteration of the latest electron
//!        conduction step (history output)
Real electron_conduction_solver_iterations(MeshData<Real> *md) {
  return md->GetMeshPointer()
      ->packages.Get("generalized_ohm")
      ->Param<int>("conduction_solver_iterations");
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
  const bool anisotropic =
      pkg->Param<Conductivity>("electron_conductivity_model") == Conductivity::Braginskii;
  const bool thermoelectric = pkg->Param<bool>("thermoelectric");
  const bool righi_leduc = pkg->Param<bool>("righi_leduc");
  const bool implicit = pkg->Param<bool>("implicit");
  auto l1 = pkg->Param<std::shared_ptr<reduce_t>>("conduction_l1");
  auto solver =
      pkg->Param<std::shared_ptr<parthenon::solvers::SolverBase>>("conduction_solver");
  std::vector<std::string> solver_vars{ccbulk::electron_temperature::name(),
                                       cv::D::name(), cv::diag_loc::name(),
                                       cv::delta::name()};
  if (newton || anisotropic) solver_vars.push_back(cv::Dcell::name());
  if (newton) solver_vars.push_back(cv::dDcell_dT::name());
  if (anisotropic) {
    solver_vars.insert(solver_vars.end(), {cv::Daniso::name(), cv::aniso_flux::name()});
  }
  if (thermoelectric) solver_vars.push_back(cv::peltier::name());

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

    // Without the field step the step of the generalized Ohm's law starts here
    auto start = implicit ? none : AddStartElectronStepTasks(tl, none, md_base);
    auto store = tl.AddTask(start, StoreTemperature, md_base.get());
    // The Peltier flux of the current of B^{n+1}, from the resistive step
    if (thermoelectric) store = tl.AddTask(store, SetPeltierCellFlux, md_base.get());
    // The Righi-Leduc velocity of T_e^*, of the edge w corrected at fine-coarse
    // boundaries so that it has no divergence on any level
    if (righi_leduc) {
      auto &md_rl = pmesh->mesh_data.AddShallow("righi_leduc", md_base,
                                                {cv::righi_leduc_velocity::name()});
      auto edges = tl.AddTask(store, SetRighiLeducCoefficient, md_base.get(), dt);
      auto start = tl.AddTask(store, parthenon::StartReceiveFluxCorrections, md_rl);
      auto send = tl.AddTask(edges, parthenon::LoadAndSendFluxCorrections, md_rl);
      auto recv = tl.AddTask(start, parthenon::ReceiveFluxCorrections, md_rl);
      auto set = tl.AddTask(send | recv, parthenon::SetFluxCorrections, md_rl);
      store = tl.AddTask(set, SetRighiLeducVelocity, md_base.get());
    }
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
      if (anisotropic) {
        flux = itl.AddTask(flux, AddAnisoRHSFluxes, md.get(), md_rhs.get(), false);
      }
      if (thermoelectric) {
        flux = itl.AddTask(flux, AddPeltierFluxes, md.get(), md_rhs.get(), dt);
      }
      if (righi_leduc) {
        flux = itl.AddTask(flux, AddRighiLeducFluxes, md_base.get(), md_rhs.get());
      }
      auto rhs =
          Ionization::AddFluxContribution<cv::delta>(itl, flux | local, md, md_rhs);
      // The braginskii model sets the derivative of Dcell with Dcell
      if (newton && !anisotropic) {
        rhs = rhs | itl.AddTask(coef, SetNewtonCoefficient, md_base.get());
      }
      auto setup = solver->AddSetupTasks(itl, rhs, i, pmesh);
      auto solve = solver->AddTasks(itl, setup, i, pmesh);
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
    if (anisotropic) {
      flux = tl.AddTask(flux, AddAnisoRHSFluxes, md.get(), md_rhs.get(), true);
    }
    if (thermoelectric) {
      flux = tl.AddTask(flux, AddPeltierFluxes, md.get(), md_rhs.get(), dt);
    }
    if (righi_leduc) {
      flux = tl.AddTask(flux, AddRighiLeducFluxes, md_base.get(), md_rhs.get());
    }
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
