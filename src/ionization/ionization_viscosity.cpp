//========================================================================================
// (C) (or copyright) 2024-2026. Triad National Security, LLC. All rights reserved.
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
#include <sstream>

#include <ports-of-call/robust_utils.hpp>

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>
#include <solvers/bicgstab_solver.hpp>
#include <utils/error_checking.hpp>

#include <singularity-eos/eos/eos.hpp>

#include "hydro/hydro.hpp"
#include "ionization/conduction_solver.hpp"
#include "ionization.hpp"
#include "ionization_base.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "riot_driver.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "strength/strength.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace Ionization {

using RiotLimits::MAX_MATERIALS;

// Plasma viscosity calculation
// See Arnault (2013), High Energy Density Physics
// Volume 9, Issue 4, December 2013, Pages 711-721
// and
// E. L. Vold, R. M. Rauenzahn, C. H. Aldrich, K. Molvig, A. N. Simakov, and B.
// M. Haines. Plasma transport in an Eulerian AMR code. Physics of Plasmas,
// 24(4):042702, April 2017. ISSN 1070-664X. doi: 10.1063/1.4979171. URL
// https://doi.org/10.1063/1.4979171.
void CalculatePlasmaViscosity(MeshData<Real> *md) {
  using parthenon::ScratchPad1D;
  using namespace CouplingModelConstants;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();
  auto &options = pm->packages.Get("ionization");
  const Real ion_shear_viscosity = options->Param<Real>("ion_shear_viscosity");
  const Real ion_bulk_viscosity = options->Param<Real>("ion_bulk_viscosity");
  const std::string ion_viscosity_model =
      options->Param<std::string>("ion_viscosity_model");
  const PlasmaViscosityModel viscosity_model =
      PlasmaViscosityEnumFromString(ion_viscosity_model);
  const Real zbar_floor = options->Param<Real>("zbar_floor");
  const Real ion_number_density_floor = options->Param<Real>("ion_number_density_floor");

  auto v =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccbulk::rho,
                     ccbulk::electron_temperature, ccbulk::temperature,
                     cm::ionization_zbar, ccmat::volume_fraction,
                     ccbulk::electron_number_density, ccbulk::ion_shear_viscosity>(md);
  const int nblocks = v.GetNBlocks();

  auto &materials = pm->packages.Get("materials");
  const auto &ion_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const int max_array_size = materials->Param<int>("max_array_size");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  using lt = RiotUtils::LoopType<>;
  const int nhalo = 1;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, nhalo, nblocks, md,
                                     parthenon::TopologicalElement::CC);
  idx_space.template AddPerPointScratch<Real>(1);

  const Real alpha_ij = 1.0;  // viscosity transport coefficients
  const Real R_alpha = 0.965; // Arnault's relaxation correction factors

  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto nui = RiotLoop::GetPerPointScratch<Real>(idx_range);
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);

        // zero out eta
        RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
          v(b, ccbulk::ion_shear_viscosity(), k, j, i) = 0.0;
        });
        idx_range.TeamBarrier();

        if (viscosity_model == PlasmaViscosityModel::FokkerPlanckLandau) {
          for (int m1 = 0; m1 < nmat; ++m1) {
            // zero out nui
            RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
              nui(k, j, i) = 0.0;
            });
            idx_range.TeamBarrier();

            // species 1 mass
            const Real mu_m1 = ion_eos(eos_map[m1]).MeanAtomicMass();
            const Real mi1 = CouplingModelConstants::amu * mu_m1;

            // here we calculate nui = sum_j(alpha_ij^V * nu_ij)
            for (int m2 = 0; m2 < nmat; ++m2) {

              // species 2 mass
              const Real mu_m2 = ion_eos(eos_map[m2]).MeanAtomicMass();
              const Real mi2 = CouplingModelConstants::amu * mu_m2;

              RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
                // species 1
                const Real rhom1 = v(b, ccmat::rho(m1), k, j, i);
                const Real fvm1 = v(b, ccmat::volume_fraction(m1), k, j, i);
                const Real zbarm1 = v(b, cm::ionization_zbar(m1), k, j, i);

                // species 2
                const Real rhom2 = v(b, ccmat::rho(m2), k, j, i);
                const Real fvm2 = v(b, ccmat::volume_fraction(m2), k, j, i);
                const Real zbarm2 = v(b, cm::ionization_zbar(m2), k, j, i);

                // bulk
                const Real tele = v(b, ccbulk::electron_temperature(), k, j, i);
                const Real tion = v(b, ccbulk::temperature(), k, j, i);
                const Real ccbulk_ne = v(b, ccbulk::electron_number_density(), k, j, i);

                const Real ni1 = rhom1 / mi1;
                const Real ni2 = rhom2 / mi2;
                const Real nu12 = IonIonMomentumExchangeRate(
                    tele, tion, ccbulk_ne, ni1, ni2, mi1, mi2, zbarm1, zbarm2, zbar_floor,
                    ion_number_density_floor);
                nui(k, j, i) += nu12;
              }); // inner
              idx_range.TeamBarrier();
            } // nmat2

            RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
              const Real rhom1 = v(b, ccmat::rho(m1), k, j, i);
              const Real ni1 = rhom1 / mi1;
              const Real tion = v(b, ccbulk::temperature(), k, j, i);
              v(b, ccbulk::ion_shear_viscosity(), k, j, i) +=
                  alpha_ij * ni1 * kberg * tion / (nui(k, j, i) + 1e-100);
            }); // inner
          } // nmat1
        } else { // constant viscosity
          RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
            v(b, ccbulk::ion_shear_viscosity(), k, j, i) = ion_shear_viscosity;
          });
        } // viscosity model
      }); // outer
} // CalculatePlasmaViscosity


// Compute fluxes to momentum and energy from plasma viscosity
TaskStatus ComputePlasmaViscousFluxes(MeshData<Real> *md) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetParentPointer();

  auto &ionization_pkg = pm->packages.Get("ionization");
  auto &ionization_params = ionization_pkg->AllParams();

  const bool plasma_viscosity = ionization_params.Get<bool>("plasma_viscosity");
  if (!plasma_viscosity) return TaskStatus::complete;

  // Pack up fields
  std::set<parthenon::PDOpt> opts = {parthenon::PDOpt::WithFluxes};
  auto vb = riot::MakePack<ccbulk::momentum, ccbulk::total_material_energy,
                           ccbulk::face_velocity, ccbulk::strain_rate,
                           ccbulk::ion_shear_viscosity>(md, std::vector<int>{}, opts);

  // don't launch kernel if there are no blocks
  const int nblocks = vb.GetNBlocks();
  if (nblocks == 0) return TaskStatus::complete;

  const Real bulk_viscosity = ionization_params.Get<Real>("ion_bulk_viscosity");

  // Calculate the strain rate tensor.
  Hydro::CalculateStrainRate(md, vb);

  const int ndim = pm->ndim;

  using lt = RiotUtils::LoopType<>;
  const int nhalo = 1;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, nhalo, nblocks, md,
                                     parthenon::TopologicalElement::CC);

  // TODO(@SWJ): This currently only works for planar geometries
  // X1 fluxes
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto pvb = RiotLoop::make_pack_view(idx_range, vb);
        RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
          Real &eta = pvb(ccbulk::ion_shear_viscosity(), k, j, i);
          Real &etam = pvb(ccbulk::ion_shear_viscosity(), k, j, i - 1);

          Real &vxx = pvb(ccbulk::face_velocity(0), k, j, i);
          Real &vyx = pvb(ccbulk::face_velocity(1), k, j, i);
          Real &vzx = pvb(ccbulk::face_velocity(2), k, j, i);

          Real &exx = pvb(ccbulk::strain_rate(0), k, j, i);
          Real &exxm = pvb(ccbulk::strain_rate(0), k, j, i - 1);
          Real &exy = pvb(ccbulk::strain_rate(1), k, j, i);
          Real &exym = pvb(ccbulk::strain_rate(1), k, j, i - 1);
          Real &exz = pvb(ccbulk::strain_rate(2), k, j, i);
          Real &exzm = pvb(ccbulk::strain_rate(2), k, j, i - 1);
          Real &eyy = pvb(ccbulk::strain_rate(3), k, j, i);
          Real &eyym = pvb(ccbulk::strain_rate(3), k, j, i - 1);
          Real &eyz = pvb(ccbulk::strain_rate(4), k, j, i);
          Real &ezz = pvb(ccbulk::strain_rate(5), k, j, i);
          Real &ezzm = pvb(ccbulk::strain_rate(5), k, j, i - 1);

          // these should use Riot::MakeFluxPack objects
          Real &fmomxx = vb.flux(b, X1DIR, ccbulk::momentum(0), k, j, i);
          Real &fmomyx = vb.flux(b, X1DIR, ccbulk::momentum(1), k, j, i);
          Real &fmomzx = vb.flux(b, X1DIR, ccbulk::momentum(2), k, j, i);
          Real &fEx = vb.flux(b, X1DIR, ccbulk::total_material_energy(), k, j, i);

          // stress tensor components (assuming no bulk viscosity)
          const Real sxx = 2.0 * eta * exx;
          const Real sxxm = 2.0 * etam * exxm;
          const Real syx = 2.0 * eta * exy;
          const Real syxm = 2.0 * etam * exym;
          const Real szx = 2.0 * eta * exz;
          const Real szxm = 2.0 * etam * exzm;
          // add the viscous fluxes
          // momentum
          fmomxx -= 0.5 * (sxx + sxxm);
          fmomyx -= 0.5 * (syx + syxm);
          fmomzx -= 0.5 * (szx + szxm);
          // total energy
          fEx -= 0.5 * (sxx + sxxm) * vxx + 0.5 * (syx + syxm) * vyx +
                 0.5 * (szx + szxm) * vzx;
        }); // inner
      });   // outer X1 fluxes

  if (ndim > 1) {
    // X2 fluxes
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto pvb = RiotLoop::make_pack_view(idx_range, vb);
          RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
            Real &eta = pvb(ccbulk::ion_shear_viscosity(), k, j, i);
            Real &etam = pvb(ccbulk::ion_shear_viscosity(), k, j - 1, i);

            Real &vxy = pvb(ccbulk::face_velocity(3), k, j, i);
            Real &vyy = pvb(ccbulk::face_velocity(4), k, j, i);
            Real &vzy = pvb(ccbulk::face_velocity(5), k, j, i);

            Real &exx = pvb(ccbulk::strain_rate(0), k, j, i);
            Real &exxm = pvb(ccbulk::strain_rate(0), k, j - 1, i);
            Real &exy = pvb(ccbulk::strain_rate(1), k, j, i);
            Real &exym = pvb(ccbulk::strain_rate(1), k, j - 1, i);
            Real &exz = pvb(ccbulk::strain_rate(2), k, j, i);
            Real &exzm = pvb(ccbulk::strain_rate(2), k, j - 1, i);
            Real &eyy = pvb(ccbulk::strain_rate(3), k, j, i);
            Real &eyym = pvb(ccbulk::strain_rate(3), k, j - 1, i);
            Real &eyz = pvb(ccbulk::strain_rate(4), k, j, i);
            Real &eyzm = pvb(ccbulk::strain_rate(4), k, j - 1, i);
            Real &ezz = pvb(ccbulk::strain_rate(5), k, j, i);
            Real &ezzm = pvb(ccbulk::strain_rate(5), k, j - 1, i);

            // these should use Riot::MakeFluxPack objects
            Real &fmomxy = vb.flux(b, X2DIR, ccbulk::momentum(0), k, j, i);
            Real &fmomyy = vb.flux(b, X2DIR, ccbulk::momentum(1), k, j, i);
            Real &fmomzy = vb.flux(b, X2DIR, ccbulk::momentum(2), k, j, i);
            Real &fEy = vb.flux(b, X2DIR, ccbulk::total_material_energy(), k, j, i);

            // stress tensor components (assuming no bulk viscosity)
            const Real syy = 2.0 * eta * eyy;
            const Real syym = 2.0 * etam * eyym;
            const Real sxy = 2.0 * eta * exy;
            const Real sxym = 2.0 * etam * exym;
            const Real szy = 2.0 * eta * eyz;
            const Real szym = 2.0 * etam * eyzm;
            // add the viscous fluxes
            // momentum
            fmomxy -= 0.5 * (sxy + sxym);
            fmomyy -= 0.5 * (syy + syym);
            fmomzy -= 0.5 * (szy + szym);
            // total energy
            fEy -= 0.5 * (sxy + sxym) * vxy + 0.5 * (syy + syym) * vyy +
                   0.5 * (szy + szym) * vzy;
          }); // inner
        });   // Outer X2 fluxes
  } // if (ndim > 1)

  if (ndim > 2) {
    // X3 fluxes
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto pvb = RiotLoop::make_pack_view(idx_range, vb);
          RiotLoop::inner(idx_range, [&](const auto k, const auto j, const auto i) {
            Real &eta = pvb(ccbulk::ion_shear_viscosity(), k, j, i);
            Real &etam = pvb(ccbulk::ion_shear_viscosity(), k - 1, j, i);

            Real &vxz = pvb(ccbulk::face_velocity(6), k, j, i);
            Real &vyz = pvb(ccbulk::face_velocity(7), k, j, i);
            Real &vzz = pvb(ccbulk::face_velocity(8), k, j, i);

            Real &exx = pvb(ccbulk::strain_rate(0), k, j, i);
            Real &exxm = pvb(ccbulk::strain_rate(0), k - 1, j, i);
            Real &exy = pvb(ccbulk::strain_rate(1), k, j, i);
            Real &exym = pvb(ccbulk::strain_rate(1), k - 1, j, i);
            Real &exz = pvb(ccbulk::strain_rate(2), k, j, i);
            Real &exzm = pvb(ccbulk::strain_rate(2), k - 1, j, i);
            Real &eyy = pvb(ccbulk::strain_rate(3), k, j, i);
            Real &eyym = pvb(ccbulk::strain_rate(3), k - 1, j, i);
            Real &eyz = pvb(ccbulk::strain_rate(4), k, j, i);
            Real &eyzm = pvb(ccbulk::strain_rate(4), k - 1, j, i);
            Real &ezz = pvb(ccbulk::strain_rate(5), k, j, i);
            Real &ezzm = pvb(ccbulk::strain_rate(5), k - 1, j, i);

            // these should use Riot::MakeFluxPack objects
            Real &fmomxz = vb.flux(b, X3DIR, ccbulk::momentum(0), k, j, i);
            Real &fmomyz = vb.flux(b, X3DIR, ccbulk::momentum(1), k, j, i);
            Real &fmomzz = vb.flux(b, X3DIR, ccbulk::momentum(2), k, j, i);
            Real &fEz = vb.flux(b, X3DIR, ccbulk::total_material_energy(), k, j, i);

            // stress tensor components (assuming no bulk viscosity)
            const Real szz = 2.0 * eta * ezz;
            const Real szzm = 2.0 * etam * ezzm;
            const Real sxz = 2.0 * eta * exz;
            const Real sxzm = 2.0 * etam * exzm;
            const Real syz = 2.0 * eta * eyz;
            const Real syzm = 2.0 * etam * eyzm;
            // add the viscous fluxes
            // momentum
            fmomxz -= 0.5 * (sxz + sxzm);
            fmomyz -= 0.5 * (syz + syzm);
            fmomzz -= 0.5 * (szz + szzm);
            // total energy
            fEz -= 0.5 * (sxz + sxzm) * vxz + 0.5 * (syz + syzm) * vyz +
                   0.5 * (szz + szzm) * vzz;
          }); // inner
        });   // outer X3 fluxes
  } // if (ndim > 2)

  return TaskStatus::complete;
} // ComputeViscousFluxes


} // namespace Ionization
