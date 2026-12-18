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

#include <string>

#include <kokkos_abstraction.hpp>
#include <parthenon/package.hpp>

#include "hydro/hydro.hpp"
#include "ionization/ionization.hpp"
#include "microphysics/eos_riot.hpp"
#include "resistivity.hpp"
#include "resistivity_model.hpp"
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
template <int n, typename Coords, typename View>
KOKKOS_INLINE_FUNCTION Real MeanJouleHeating(const Coords &coords, const View &pv,
                                             Index3 c, Index3 dp, Index3 dq) {
  auto heating = [&](Index3 e) {
    const Real current =
        DiscreteOperators::DualCurl<n, ffbulk::bfield>(coords, e, pv, e, dp, dq);
    return pv(EdgeTE(n), eebulk::Deta(), e) * current * current;
  };
  if (RiotUtils::IsZeroOffset(dp)) {
    if (RiotUtils::IsZeroOffset(dq)) return 0.0;
    return 0.5 * (heating(c) + heating(c + dq));
  }
  if (RiotUtils::IsZeroOffset(dq)) return 0.5 * (heating(c) + heating(c + dp));
  return 0.25 * (heating(c) + heating(c + dp) + heating(c + dq) + heating(c + dp + dq));
}

TaskStatus ImplicitMaterialHeating(MeshData<Real> *md) {
  auto v = riot::MakePack<ccmat::total_material_energy, ccmat::volume_fraction,
                          ccbulk::total_energy, ccbulk::bfield, ccbulk::magnetic_energy,
                          ccbulk::electron_internal_energy>(md);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  const bool do_ionization =
      md->GetParentPointer()->packages.Get("riot")->Param<bool>("do_ionization");
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, int b) {
        const int nmat = v.GetSize(b, ccmat::volume_fraction());
        RiotLoop::inner(idx_range, [&](const auto kji) {
          const Index3 c(idx_range.GetKJI(kji));
          const Real magnetic = 0.5 * (SQR(v(b, ccbulk::bfield(0), c.k, c.j, c.i)) +
                                       SQR(v(b, ccbulk::bfield(1), c.k, c.j, c.i)) +
                                       SQR(v(b, ccbulk::bfield(2), c.k, c.j, c.i)));
          v(b, ccbulk::magnetic_energy(), c.k, c.j, c.i) = magnetic;
          Real heat = v(b, ccbulk::total_energy(), c.k, c.j, c.i) - magnetic;
          Real alpha = 0.0;
          for (int m = 0; m < nmat; ++m) {
            heat -= v(b, ccmat::total_material_energy(m), c.k, c.j, c.i);
            alpha += v(b, ccmat::volume_fraction(m), c.k, c.j, c.i);
          }
          if (do_ionization) {
            heat -= v(b, ccbulk::electron_internal_energy(), c.k, c.j, c.i);
            v(b, ccbulk::electron_internal_energy(), c.k, c.j, c.i) += heat;
            return;
          }
          for (int m = 0; m < nmat; ++m)
            v(b, ccmat::total_material_energy(m), c.k, c.j, c.i) +=
                v(b, ccmat::volume_fraction(m), c.k, c.j, c.i) / alpha * heat;
        });
      });
  return TaskStatus::complete;
}

// The explicit RK energy flux already includes the resistive Poynting flux, and the
// closure exchange source shares that work by mass. Adding the full Joule heat here would
// count it twice. Redistribute the edge-averaged Joule heat Q with the zero-sum
// correction (heat share - mass fraction) * Q. Any difference between Q and the
// conservative update's resistive heating keeps its mass weighting.
TaskStatus MaterialJouleHeating(MeshData<Real> *md, MeshData<Real> *src) {
  auto rate = riot::MakePack<ccmat::total_material_energy>(src);
  auto v = riot::MakePack<ccmat::volume_fraction, ccmat::rho, ccbulk::rho, ffbulk::bfield,
                          eebulk::Deta>(md);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const Index3 d1 = KJI(idx_space.GetDelta(X1DIR));
  const Index3 d2 = KJI(idx_space.GetDelta(X2DIR));
  const Index3 d3 = KJI(idx_space.GetDelta(X3DIR));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        if (nmat == 1) {
          auto only =
              RiotLoop::make_var_view(idx_range, rate, ccmat::total_material_energy(0));
          RiotLoop::inner(idx_range, [&](Index3 c) { only(c) = 0.0; });
          return;
        }
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto &coords = v.GetCoordinates(b);
        RiotLoop::inner(idx_range, [&](Index3 c) {
          const Real heat = MeanJouleHeating<0>(coords, pv, c, d2, d3) +
                            MeanJouleHeating<1>(coords, pv, c, d3, d1) +
                            MeanJouleHeating<2>(coords, pv, c, d1, d2);
          Real alpha = 0.0;
          for (int m = 0; m < nmat; ++m)
            alpha += v(b, ccmat::volume_fraction(m), c.k, c.j, c.i);
          for (int m = 0; m < nmat; ++m) {
            const Real share = v(b, ccmat::volume_fraction(m), c.k, c.j, c.i) / alpha;
            const Real mass_fraction =
                v(b, ccmat::rho(m), c.k, c.j, c.i) / pv(ccbulk::rho(), c);
            rate(b, ccmat::total_material_energy(m), c.k, c.j, c.i) =
                (share - mass_fraction) * heat;
          }
        });
      });
  return TaskStatus::complete;
}

// With ionization the electrons take the Joule heat, which the exchange source removes
// from the ion work
TaskStatus ElectronJouleHeating(MeshData<Real> *md, MeshData<Real> *src,
                                MeshData<Real> *ion_src) {
  auto rate = riot::MakePack<ccmat::total_material_energy>(src);
  auto erate =
      riot::MakePack<ccbulk::electron_internal_energy, ccbulk::electron_entropy>(ion_src);
  auto v =
      riot::MakePack<ffbulk::bfield, eebulk::Deta, ccbulk::rho, ccbulk::electron_pressure,
                     ccbulk::electron_bulk_modulus, ccbulk::electron_gruneisen_parameter>(
          md);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;
  const bool entropy = md->GetMeshPointer()
                           ->packages.Get("ionization")
                           ->Param<bool>("advect_electron_entropy");
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  const Index3 d1 = KJI(idx_space.GetDelta(X1DIR));
  const Index3 d2 = KJI(idx_space.GetDelta(X2DIR));
  const Index3 d3 = KJI(idx_space.GetDelta(X3DIR));
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, int b) {
        const int nmat = rate.GetSize(b, ccmat::total_material_energy());
        auto pv = RiotLoop::make_pack_view(idx_range, v);
        auto pe = RiotLoop::make_pack_view(idx_range, erate);
        auto &coords = v.GetCoordinates(b);
        RiotLoop::inner(idx_range, [&](Index3 c) {
          const Real heat = MeanJouleHeating<0>(coords, pv, c, d2, d3) +
                            MeanJouleHeating<1>(coords, pv, c, d3, d1) +
                            MeanJouleHeating<2>(coords, pv, c, d1, d2);
          for (int m = 0; m < nmat; ++m)
            rate(b, ccmat::total_material_energy(m), c.k, c.j, c.i) = 0.0;
          pe(ccbulk::electron_internal_energy(), c) += heat;
          if (entropy) {
            const Real gam = pv(ccbulk::electron_bulk_modulus(), c) /
                             (pv(ccbulk::electron_pressure(), c) + 1e-16);
            pe(ccbulk::electron_entropy(), c) +=
                heat * pv(ccbulk::electron_gruneisen_parameter(), c) *
                std::pow(pv(ccbulk::rho(), c), 1.0 - gam);
          }
        });
      });
  return TaskStatus::complete;
}
} // namespace

TaskStatus AddImplicitMaterialHeating(MeshData<Real> *md) {
  Hydro::FaceToCellB(md, IndexDomain::interior);
  return ImplicitMaterialHeating(md);
}

TaskStatus ExplicitCorrection(MeshData<Real> *md, MeshData<Real> *src,
                              MeshData<Real> *ion_src) {
  if (ion_src != nullptr) return ElectronJouleHeating(md, src, ion_src);
  return MaterialJouleHeating(md, src);
}

} // namespace Resistivity
