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
#include <type_traits>

#include <kokkos_abstraction.hpp>
#include <parthenon/package.hpp>

#include "hydro/hydro.hpp"
#include "ionization/ionization.hpp"
#include "microphysics/eos_riot.hpp"
#include "resistivity.hpp"
#include "resistivity_model.hpp"
#include "riot_limits.hpp"
#include "riot_utils/discrete_operators.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

namespace Resistivity {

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
namespace ccmat = cell_variables::cell_averaged::mat;
namespace cm = cell_variables::material_averaged;

struct SpitzerConductivity {
  RiotEOS::EOS_Array_t eos;
  parthenon::ParArray1D<int> eos_from_matid;
  Ionization::CoulombLogarithmKind log_kind;
  Real zbar_floor, ni_floor;

  template <typename Field>
  KOKKOS_INLINE_FUNCTION Real IonMass(const Field &field) const {
    return Ionization::CouplingModelConstants::amu *
           eos(eos_from_matid(field.sparse_id) + field.v).MeanAtomicMass();
  }

  KOKKOS_INLINE_FUNCTION Real operator()(Real tele, Real tion, Real rho, Real zbar,
                                         Real ion_mass) const {
    const Real ni = std::max(rho / ion_mass, ni_floor);
    zbar = std::max(zbar, zbar_floor);
    const Real clog = Ionization::EvaluateCoulombLogarithm(tele, tion, zbar * ni, ni,
                                                           ion_mass, zbar, log_kind);
    return SpitzerInverseDiffusivity(tele, zbar, clog);
  }
};

SpitzerConductivity GetSpitzerConductivity(MeshData<Real> *md) {
  auto &packages = md->GetMeshPointer()->packages;
  auto &ionization = packages.Get("ionization");
  auto &materials = packages.Get("materials");
  return {materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS"),
          materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid"),
          Ionization::ParseCoulombLogarithmKind(
              ionization->Param<std::string>("coulomb_logarithm")),
          ionization->Param<Real>("zbar_floor"),
          ionization->Param<Real>("ion_number_density_floor")};
}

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
} // namespace

//----------------------------------------------------------------------------------------
//! \fn  void Resistivity::FillCellResistivity
//! \brief Set eta in the cells of domain from the state
void FillCellResistivity(MeshData<Real> *md, const IndexDomain domain) {
  auto pm = md->GetMeshPointer();
  auto &pkg = pm->packages.Get("resistivity");
  using lt = RiotUtils::LoopType<>;

  if (pkg->Param<std::string>("model") != "spitzer") {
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

  // Spitzer: sum the volume fraction weighted inverse diffusivities of the materials (in
  // parallel, so a conducting material shorts out the cell), with the Coulomb logarithm
  // and floors of the ionization package
  auto v =
      riot::MakePack<ccmat::rho, ccmat::volume_fraction, cm::temperature, cm::rho,
                     cm::ionization_zbar, ccbulk::electron_temperature, ccbulk::Deta>(md);
  if (v.GetNBlocks() == 0) return;
  const auto model = pkg->Param<Spitzer>("spitzer");
  const auto conductivity = GetSpitzerConductivity(md);

  auto idx_space = lt::GetIndexSpace(domain, 0, v.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::volume_fraction());
        auto inv_diff = RiotLoop::make_var_view(idx_range, v, ccbulk::Deta());
        auto tele = RiotLoop::make_var_view(idx_range, v, ccbulk::electron_temperature());
        for (int m = 0; m < nmat; ++m) {
          auto mat = RiotLoop::make_sparse_pack_view(idx_range, v, m);
          const Real mi = conductivity.IonMass(v(b, ccmat::rho(m)));
          RiotLoop::inner(idx_range, [&](const auto kji) {
            const Real inv_diff_m =
                mat(ccmat::volume_fraction(), kji) *
                conductivity(tele(kji), mat(cm::temperature(), kji), mat(cm::rho(), kji),
                             mat(cm::ionization_zbar(), kji), mi);
            inv_diff(kji) = (m == 0) ? inv_diff_m : inv_diff(kji) + inv_diff_m;
          });
          idx_range.TeamBarrier();
        }
        RiotLoop::inner(idx_range,
                        [&](const auto kji) { inv_diff(kji) = model(inv_diff(kji)); });
      });
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus Resistivity::FillResistivity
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

namespace {
// Cell mean of the squared resistive electric field component at its four edges.
template <int n, typename Coords, typename View>
KOKKOS_INLINE_FUNCTION Real MeanSquaredEMF(const Coords &coords, const View &pv, Index3 c,
                                           Index3 dp, Index3 dq) {
  auto squared = [&](Index3 e) {
    const Real emf =
        pv(EdgeTE(n), eebulk::Deta(), e) *
        DiscreteOperators::DualCurl<n, ffbulk::bfield>(coords, e, pv, e, dp, dq);
    return emf * emf;
  };
  if (RiotUtils::IsZeroOffset(dp)) {
    if (RiotUtils::IsZeroOffset(dq)) return 0.0;
    return 0.5 * (squared(c) + squared(c + dq));
  }
  if (RiotUtils::IsZeroOffset(dq)) return 0.5 * (squared(c) + squared(c + dp));
  return 0.25 * (squared(c) + squared(c + dp) + squared(c + dq) + squared(c + dp + dq));
}

struct UniformConductivity {};

template <bool implicit, typename Conductivity>
void ShareOhmicHeat(MeshData<Real> *md, Real dt, const Conductivity &conductivity) {
  auto v = riot::MakePack<ccmat::total_material_energy, ccmat::rho, cm::rho,
                          ccmat::volume_fraction, cm::temperature, cm::ionization_zbar,
                          ccbulk::electron_temperature, ccbulk::rho,
                          ccbulk::total_material_energy, ccbulk::bfield, ffbulk::bfield,
                          ccbulk::Deta, eebulk::Deta>(md);
  if (v.GetNBlocks() == 0) return;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const Index3 d1 = KJI(idx_space.GetDelta(X1DIR));
  const Index3 d2 = KJI(idx_space.GetDelta(X2DIR));
  const Index3 d3 = KJI(idx_space.GetDelta(X3DIR));
  constexpr bool spitzer = !std::is_same_v<Conductivity, UniformConductivity>;
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        if (!implicit && nmat == 1) return;
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto &coords = v.GetCoordinates(b);
        std::array<Real, RiotLimits::MAX_MATERIALS> mi;
        if constexpr (spitzer) {
          for (int m = 0; m < nmat; ++m)
            mi[m] = conductivity.IonMass(v(b, ccmat::rho(m)));
        }
        RiotLoop::inner(idx_range, [&](Index3 c) {
          const auto [k, j, i] = c;
          Real heat;
          if constexpr (implicit) {
            heat = pv(ccbulk::total_material_energy(), c);
            for (int d = 0; d < 3; ++d)
              heat -= 0.5 * SQR(pv(ccbulk::bfield(d), c));
            for (int m = 0; m < nmat; ++m)
              heat -= v(b, ccmat::total_material_energy(m), k, j, i);
          } else {
            const Real eta = pv(ccbulk::Deta(), c);
            if (eta == 0.0) return;
            heat = dt *
                   (MeanSquaredEMF<0>(coords, pv, c, d2, d3) +
                    MeanSquaredEMF<1>(coords, pv, c, d3, d1) +
                    MeanSquaredEMF<2>(coords, pv, c, d1, d2)) /
                   eta;
          }
          std::array<Real, RiotLimits::MAX_MATERIALS> weights;
          Real sum = 0.0;
          auto alpha = [&](int m) {
            if constexpr (implicit) return v(b, ccmat::volume_fraction(m), k, j, i);
            // The RK update has advanced alpha. Both densities still belong to the flux
            // stage.
            const Real rho = v(b, cm::rho(m), k, j, i);
            return rho > 0.0 ? v(b, ccmat::rho(m), k, j, i) / rho : 0.0;
          };
          for (int m = 0; m < nmat; ++m) {
            Real w = alpha(m);
            if constexpr (spitzer) {
              w *= conductivity(pv(ccbulk::electron_temperature(), c),
                                v(b, cm::temperature(m), k, j, i),
                                v(b, cm::rho(m), k, j, i),
                                v(b, cm::ionization_zbar(m), k, j, i), mi[m]);
            }
            weights[m] = w;
            sum += w;
          }
          for (int m = 0; m < nmat; ++m) {
            // A diffusivity capped in a cell with zero conductivity has only a bulk
            // coefficient.
            Real share = sum > 0.0 ? weights[m] / sum : alpha(m);
            if constexpr (!implicit) {
              // UpdateMaterialState already carried the resistive work at the mass
              // fraction.
              share -= v(b, ccmat::rho(m), k, j, i) / pv(ccbulk::rho(), c);
            }
            v(b, ccmat::total_material_energy(m), k, j, i) += share * heat;
          }
        });
      });
}

template <bool implicit>
TaskStatus AddMaterialHeating(MeshData<Real> *md, Real dt) {
  auto &pkg = md->GetMeshPointer()->packages.Get("resistivity");
  if (pkg->Param<std::string>("model") == "spitzer") {
    ShareOhmicHeat<implicit>(md, dt, GetSpitzerConductivity(md));
  } else {
    ShareOhmicHeat<implicit>(md, dt, UniformConductivity{});
  }
  return TaskStatus::complete;
}
} // namespace

TaskStatus AddImplicitMaterialHeating(MeshData<Real> *md) {
  Hydro::FaceToCellB(md, IndexDomain::interior);
  return AddMaterialHeating<true>(md, 0.0);
}

TaskStatus AddExplicitMaterialHeating(MeshData<Real> *md, Real beta_dt) {
  return AddMaterialHeating<false>(md, beta_dt);
}

} // namespace Resistivity
