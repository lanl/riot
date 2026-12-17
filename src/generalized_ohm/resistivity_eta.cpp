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
// eta is set in the cells from the state, then averaged to the edges with the
// control-volume-weighted harmonic mean of the cells sharing the edge. The current along
// an edge flows through these cells side by side, so their conductances 1 / eta add, and
// a resistive cell next to a conductor does not insulate the edge between them. The
// grad div term of the implicit step takes the mean of the two cells on each face.

#include <array>
#include <string>

#include <kokkos_abstraction.hpp>
#include <parthenon/package.hpp>

#include "generalized_ohm.hpp"
#include "ionization/ionization.hpp"
#include "microphysics/eos_riot.hpp"
#include "resistivity_model.hpp"
#include "riot_limits.hpp"
#include "riot_utils/discrete_operators.hpp"
#include "riot_utils/riot_loops.hpp"
#include "transport_coefficients.hpp"
#include "variables.hpp"

namespace GeneralizedOhm {

namespace {
namespace DiscreteOperators = RiotUtils::DiscreteOperators;
using DiscreteOperators::Dir;
using DiscreteOperators::EdgeTE;
using DiscreteOperators::FaceTE;
using DiscreteOperators::Index3;
using DiscreteOperators::KJI;
using DiscreteOperators::Measure;
using TE = parthenon::TopologicalElement;
namespace ccbulk = cell_variables::cell_averaged::bulk;
namespace eebulk = edge_variables::edge_averaged::bulk;
namespace ffbulk = face_variables::face_averaged::bulk;

//! Harmonic mean of the cell eta over the four cells sharing the E_n edge of cell c,
//! weighted by their volumes
template <int n, typename Pack_t>
void FillEdgeEtaDir(MeshData<Real> *md, const Pack_t &v) {
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, EdgeTE(n), TE::CC);
  const auto dp = idx_space.GetDelta(Dir((n + 1) % 3));
  const auto dq = idx_space.GetDelta(Dir((n + 2) % 3));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto &coords = v.GetCoordinates(b);
        auto eta = RiotLoop::make_var_view(idx_range, v, TE::CC, ccbulk::Deta());
        auto eta_e = RiotLoop::make_var_view(idx_range, v, EdgeTE(n), eebulk::Deta());
        RiotLoop::inner(idx_range, [&](const auto e) {
          const Index3 c(idx_range.GetKJI(e));
          const Index3 op = KJI(dp);
          const Index3 oq = KJI(dq);
          const Real v0 = Measure<TE::CC>(coords, c);
          const Real vp = Measure<TE::CC>(coords, c - op);
          const Real vq = Measure<TE::CC>(coords, c - oq);
          const Real vpq = Measure<TE::CC>(coords, c - op - oq);
          const Real eta0 = eta(e);
          const Real etap = eta(e - dp);
          const Real etaq = eta(e - dq);
          const Real etapq = eta(e - dp - dq);
          // Scaled by the largest eta so that v / eta cannot underflow at eta_max
          const Real eta_ref = std::max(std::max(eta0, etap), std::max(etaq, etapq));
          const Real resistance = v0 * (eta_ref / eta0) + vp * (eta_ref / etap) +
                                  vq * (eta_ref / etaq) + vpq * (eta_ref / etapq);
          eta_e(e) = eta_ref * (v0 + vp + vq + vpq) / resistance;
        });
      });
}

//! Mean of the cell eta on either side of the F_d faces
template <int d, typename Pack_t>
void FillFaceEtaDir(MeshData<Real> *md, const Pack_t &v) {
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, FaceTE(d), TE::CC);
  const auto dd = idx_space.GetDelta(Dir(d));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto eta = RiotLoop::make_var_view(idx_range, v, TE::CC, ccbulk::Deta());
        auto eta_f = RiotLoop::make_var_view(idx_range, v, FaceTE(d), ffbulk::Deta());
        RiotLoop::inner(idx_range,
                        [&](const auto f) { eta_f(f) = 0.5 * (eta(f) + eta(f - dd)); });
      });
}

//! \brief The Spitzer diffusivity, or with anisotropic the Braginskii tensor diffusivity,
//!        in the cells of domain. The volume fraction weighted inverse diffusivities of
//!        the materials are summed (in parallel, so a conducting material shorts out the
//!        cell), with the Coulomb logarithm and floors of the ionization package. With
//!        anisotropic, the parallel and perpendicular conductivities, 1 / (alpha_par D)
//!        and 1 / (alpha_perp D) with D = DiffusivityScale and alpha the Davies et al.
//!        fits at the Hall parameter of each material, are summed separately, since they
//!        share the axis bhat. Deta holds D_par, and Deta_aniso the positive
//!        semi-definite (D_perp - D_par) (I - bhat bhat), with D_perp >= D_par and bhat
//!        the direction of the cell field, taken as zero at B = 0, where the Hall
//!        parameter, and so D_perp - D_par, vanishes. The cross-field (wedge)
//!        resistivity is left out. Deta_aniso and the field are only viewed with
//!        anisotropic, since Deta_aniso is only registered then. With thermoelectric
//!        (which needs anisotropic), also the thermoelectric coefficient chi k_B beta,
//!        with beta the Braginskii fits averaged over the materials by volume, as
//!        thermoelectric_perp = chi k_B beta_perp and thermoelectric_aniso = s, s s^T =
//!        chi k_B (beta_par - beta_perp) bhat bhat. The cross-field part is left out.
//!        With nernst (which needs anisotropic), also nernst_coefficient, the sum over
//!        the materials of the volume fraction times (beta_wedge / x_e) k_B tau_e / m_e,
//!        for the Nernst and Ettingshausen effects. The thermoelectric and Nernst
//!        coefficients are divided by 1 + heat_flux_ratio, the flux limiter of the
//!        electron conduction, as kappa is.
template <bool anisotropic, bool thermoelectric, bool nernst>
void FillPlasmaResistivity(MeshData<Real> *md, const IndexDomain domain) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  using lt = RiotUtils::LoopType<>;
  using w = ccbulk::Deta_aniso;
  using te_perp = ccbulk::thermoelectric_perp;
  using te_aniso = ccbulk::thermoelectric_aniso;
  using nu_n = ccbulk::nernst_coefficient;
  using limit_t = ConductionVars::heat_flux_ratio;
  static_assert(anisotropic || !thermoelectric, "thermoelectric needs anisotropic");
  static_assert(anisotropic || !nernst, "nernst needs anisotropic");
  auto pm = md->GetMeshPointer();
  auto &pkg = pm->packages.Get("generalized_ohm");
  auto v =
      riot::MakePack<ccmat::rho, cm::rho, ccmat::volume_fraction, cm::ionization_zbar,
                     ccbulk::electron_temperature, ccbulk::temperature, ccbulk::Deta,
                     ccbulk::bfield, w, te_perp, te_aniso, nu_n, limit_t>(md);
  if (v.GetNBlocks() == 0) return;
  const auto model = pkg->Param<Spitzer>("spitzer");
  auto &ionization = pm->packages.Get("ionization");
  const auto log_kind = Ionization::ParseCoulombLogarithmKind(
      ionization->Param<std::string>("coulomb_logarithm"));
  const Real zbar_floor = ionization->Param<Real>("zbar_floor");
  const Real ni_floor = ionization->Param<Real>("ion_number_density_floor");
  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto idx_space = lt::GetIndexSpace(domain, 0, v.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, RiotLimits::MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
        auto inv_diff = RiotLoop::make_var_view(idx_range, v, ccbulk::Deta());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        auto tion = RiotLoop::make_var_view(idx_range, v, ccbulk::temperature());
        auto aniso_view = [&](const auto var) {
          if constexpr (anisotropic) {
            return RiotLoop::make_var_view(idx_range, v, var);
          } else {
            return inv_diff;
          }
        };
        // With anisotropic, the perpendicular sum goes in the xx component of Deta_aniso
        auto inv_diff_perp = aniso_view(w(0));
        auto bx = aniso_view(ccbulk::bfield(0));
        auto by = aniso_view(ccbulk::bfield(1));
        auto bz = aniso_view(ccbulk::bfield(2));
        // With thermoelectric, the sums of beta_perp and beta_par go in
        // thermoelectric_perp and the x component of thermoelectric_aniso
        auto thermo_view = [&](const auto var) {
          if constexpr (thermoelectric) {
            return RiotLoop::make_var_view(idx_range, v, var);
          } else {
            return inv_diff;
          }
        };
        auto beta_perp = thermo_view(te_perp());
        auto beta_par = thermo_view(te_aniso(0));
        auto nernst_view = [&]() {
          if constexpr (nernst) {
            return RiotLoop::make_var_view(idx_range, v, nu_n());
          } else {
            return inv_diff;
          }
        };
        auto nu = nernst_view();
        // heat_flux_ratio is only registered, and so only viewed, with thermoelectric or
        // nernst
        auto limit = [&]() {
          if constexpr (thermoelectric || nernst) {
            return RiotLoop::make_var_view(idx_range, v, limit_t());
          } else {
            return inv_diff;
          }
        }();
        for (int m = 0; m < nmat; ++m) {
          auto rhom = RiotLoop::make_var_view(idx_range, v, cm::rho(m));
          auto fvm = RiotLoop::make_var_view(idx_range, v, ccmat::volume_fraction(m));
          auto zbarm = RiotLoop::make_var_view(idx_range, v, cm::ionization_zbar(m));
          const Real mi = Ionization::CouplingModelConstants::amu *
                          ion_eos(eos_map[m]).MeanAtomicMass();
          RiotLoop::inner(idx_range, [&](const auto c) {
            const Real ni = std::max(rhom(c) / mi, ni_floor);
            const Real zbar = std::max(zbarm(c), zbar_floor);
            const Real clog = Ionization::EvaluateCoulombLogarithm(
                tele(c), tion(c), zbar * ni, ni, mi, zbar, log_kind);
            const Real inv_diff_m =
                fvm(c) * SpitzerInverseDiffusivity(tele(c), zbar, clog);
            if constexpr (anisotropic) {
              const Real bmag = std::sqrt(SQR(bx(c)) + SQR(by(c)) + SQR(bz(c)));
              const Real tau =
                  Transport::ElectronCollisionTime(zbar * ni, tele(c), zbar, clog);
              const Real x = Transport::HallParameter(bmag, tau);
              const auto alpha = Transport::DaviesResistivity(zbar, x);
              const Real par = inv_diff_m / alpha.par;
              const Real perp = inv_diff_m / alpha.perp;
              inv_diff(c) = (m == 0) ? par : inv_diff(c) + par;
              inv_diff_perp(c) = (m == 0) ? perp : inv_diff_perp(c) + perp;
              if constexpr (thermoelectric) {
                const auto beta = Transport::BraginskiiThermoelectric(zbar, x);
                const Real bpar = fvm(c) * beta.par;
                const Real bperp = fvm(c) * beta.perp;
                beta_par(c) = (m == 0) ? bpar : beta_par(c) + bpar;
                beta_perp(c) = (m == 0) ? bperp : beta_perp(c) + bperp;
              }
              if constexpr (nernst) {
                using Ionization::CouplingModelConstants::kberg;
                using Ionization::CouplingModelConstants::me;
                const Real num = fvm(c) *
                                 Transport::BraginskiiNernstCoefficient(zbar, x) * kberg *
                                 tau / me;
                nu(c) = (m == 0) ? num : nu(c) + num;
              }
            } else {
              inv_diff(c) = (m == 0) ? inv_diff_m : inv_diff(c) + inv_diff_m;
            }
          });
          idx_range.TeamBarrier();
        }
        if constexpr (anisotropic) {
          auto wyy = aniso_view(w(1));
          auto wzz = aniso_view(w(2));
          auto wyz = aniso_view(w(3));
          auto wzx = aniso_view(w(4));
          auto wxy = aniso_view(w(5));
          auto sy = thermo_view(te_aniso(1));
          auto sz = thermo_view(te_aniso(2));
          RiotLoop::inner(idx_range, [&](const auto c) {
            [[maybe_unused]] const Real phi = 1.0 / (1.0 + limit(c));
            const Real d_par = model(inv_diff(c));
            const Real d_aniso = model(inv_diff_perp(c)) - d_par;
            // bhat is bounded, so the round-off d_aniso at B = 0 cannot overflow
            const Real bmag = std::sqrt(SQR(bx(c)) + SQR(by(c)) + SQR(bz(c)));
            const Real inv_bmag = bmag > 0.0 ? 1.0 / bmag : 0.0;
            const Real bh[3] = {bx(c) * inv_bmag, by(c) * inv_bmag, bz(c) * inv_bmag};
            inv_diff(c) = d_par;
            inv_diff_perp(c) = d_aniso * (1.0 - bh[0] * bh[0]);
            wyy(c) = d_aniso * (1.0 - bh[1] * bh[1]);
            wzz(c) = d_aniso * (1.0 - bh[2] * bh[2]);
            wyz(c) = -d_aniso * bh[1] * bh[2];
            wzx(c) = -d_aniso * bh[2] * bh[0];
            wxy(c) = -d_aniso * bh[0] * bh[1];
            if constexpr (thermoelectric) {
              constexpr Real chi_kb =
                  Transport::chi * Ionization::CouplingModelConstants::kberg;
              // beta_perp <= beta_par in every material, so the sums keep the order
              const Real s =
                  std::sqrt(chi_kb * phi * std::max(beta_par(c) - beta_perp(c), 0.0));
              beta_perp(c) *= chi_kb * phi;
              beta_par(c) = s * bh[0];
              sy(c) = s * bh[1];
              sz(c) = s * bh[2];
            }
            if constexpr (nernst) nu(c) *= phi;
          });
        } else {
          RiotLoop::inner(idx_range,
                          [&](const auto c) { inv_diff(c) = model(inv_diff(c)); });
        }
      });
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  void GeneralizedOhm::FillCellResistivity
//! \brief Set eta in the cells of domain from the state
void FillCellResistivity(MeshData<Real> *md, const IndexDomain domain) {
  auto pm = md->GetMeshPointer();
  auto &pkg = pm->packages.Get("generalized_ohm");
  using lt = RiotUtils::LoopType<>;

  if (!pkg->Param<bool>("plasma")) {
    auto v = riot::MakePack<ccbulk::rho, ccbulk::Deta>(md);
    if (v.GetNBlocks() == 0) return;
    const auto model = pkg->Param<PowerLaw>("power_law");
    auto idx_space = lt::GetIndexSpace(domain, 0, v.GetNBlocks(), md, TE::CC);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto rho = RiotLoop::make_var_view(idx_range, v, ccbulk::rho());
          auto eta = RiotLoop::make_var_view(idx_range, v, ccbulk::Deta());
          RiotLoop::inner(idx_range, [&](const auto c) { eta(c) = model(rho(c)); });
        });
    return;
  }

  const bool thermoelectric = pkg->Param<bool>("thermoelectric");
  const bool nernst = pkg->Param<bool>("nernst") || pkg->Param<bool>("ettingshausen");
  if (thermoelectric && nernst) {
    FillPlasmaResistivity<true, true, true>(md, domain);
  } else if (thermoelectric) {
    FillPlasmaResistivity<true, true, false>(md, domain);
  } else if (nernst) {
    FillPlasmaResistivity<true, false, true>(md, domain);
  } else if (pkg->Param<bool>("anisotropic")) {
    FillPlasmaResistivity<true, false, false>(md, domain);
  } else {
    FillPlasmaResistivity<false, false, false>(md, domain);
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus GeneralizedOhm::FillResistivity
//! \brief Set eta in the cells from the state (ghosts included), then on the interior
//!        edges and faces
TaskStatus FillResistivity(MeshData<Real> *md) {
  auto v = riot::MakePack<ccbulk::Deta, eebulk::Deta, ffbulk::Deta>(md);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  FillCellResistivity(md, IndexDomain::entire);
  FillEdgeEtaDir<0>(md, v);
  FillEdgeEtaDir<1>(md, v);
  FillEdgeEtaDir<2>(md, v);
  FillFaceEtaDir<0>(md, v);
  FillFaceEtaDir<1>(md, v);
  FillFaceEtaDir<2>(md, v);
  return TaskStatus::complete;
}

} // namespace GeneralizedOhm
