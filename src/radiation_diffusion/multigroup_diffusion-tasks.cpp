//========================================================================================
// (C) (or copyright) 2023-2026. Triad National Security, LLC. All rights reserved.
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

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>

#include <parthenon/package.hpp>
#include <singularity-eos/eos/eos.hpp>
#include <utils/constants.hpp>

#include "diffusion_equation.hpp"
#include "material_helpers.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/opacity_models.hpp"
#include "microphysics/pte_closure.hpp"
#include "multigroup_diffusion.hpp"
#include "multiphysics/fill_shared_derived.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;

namespace RadiationDiffusion {

// The pass converged if the residual test, max(sum |dE| / sum E, sum |dT| / sum T) over
// the pass, or the dT test, the L2 norm of the scaled temperature change, is below
// nr_tolerance. If it has not converged after nriter passes, step_unconverged is set.
// passes counts the passes of this partition.
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::Completion(
    std::shared_ptr<AllReduce<Real>> step_norm,
    std::shared_ptr<AllReduce<std::vector<Real>>> step_l1,
    std::shared_ptr<bool> step_unconverged, std::shared_ptr<int> passes, Mesh *pmesh,
    int partition) {
  using namespace parthenon;
  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  auto solver = pkg->Param<std::shared_ptr<parthenon::solvers::SolverBase>>("solver");
  const Real nr_tol = pkg->Param<Real>("nr_tolerance");
  const bool print_per_nr_step = pkg->Param<bool>("print_per_nr_step");
  const bool residual_test = pkg->Param<bool>("nr_convergence_residual");

  const auto &l1 = step_l1->val;
  const Real tiny = std::numeric_limits<Real>::min();
  const Real l1_dE = l1[0] / std::max(l1[1], tiny);
  const Real l1_dT = l1[2] / std::max(l1[3], tiny);
  const Real l1_change = std::max(l1_dE, l1_dT);
  Real relative_delta = 0.0;
  if (!residual_test) {
    const std::size_t ncells = pmesh->GetNumberOfMeshBlockCells() * pmesh->nbtotal;
    relative_delta = std::sqrt(step_norm->val / ncells);
  }
  const bool converged = residual_test ? l1_change < nr_tol : relative_delta < nr_tol;

  if (print_per_nr_step && Globals::my_rank == 0 && partition == 0) {
    if (residual_test)
      printf("L1(dE)/L1(E) = %e L1(dT)/L1(T) = %e ", l1_dE, l1_dT);
    else
      printf("L2(dT / T) = %e ", relative_delta);
    printf("initial residual = %e solver convergence = %e iterations = %i\n",
           solver->GetInitialResidual(), solver->GetFinalResidual(),
           solver->GetFinalIterations());
  }
  *passes += 1;
  auto history = pkg->Param<std::shared_ptr<std::ofstream>>("history_stream");
  if (history && partition == 0) {
    const auto &tm = pkg->Param<SimTime>("sim_time");
    *history << tm.ncycle << std::scientific << std::setprecision(6) << " " << tm.time
             << " " << tm.dt << " " << *passes << " " << l1_dE << " " << l1_dT << " "
             << relative_delta << " " << pkg->Param<int>("step_solver_iterations") << " "
             << converged << std::endl;
  }
  // The sublist stops after nriter passes whatever the status
  const bool unconverged = !converged && *passes >= pkg->Param<int>("nriter");
  if (unconverged) *step_unconverged = true;
  if (partition == 0) {
    *pkg->MutableParam<int>("step_newt_iterations") += 1;
    if (unconverged) {
      *pkg->MutableParam<int>("unconverged_steps") += 1;
      if (Globals::my_rank == 0)
        printf("WARNING: radiation diffusion did not converge in %i non-linear passes "
               "(%s = %e, tolerance %e), the fixed flux update is skipped\n",
               *passes, residual_test ? "max L1 change" : "L2(dT / T)",
               residual_test ? l1_change : relative_delta, nr_tol);
    }
  }
  if (converged) return TaskStatus::complete;
  return TaskStatus::iterate;
}

template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::SaveStarState(
    std::shared_ptr<parthenon::MeshData<Real>> md,
    std::shared_ptr<parthenon::MeshData<Real>> md_star) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  using TE = parthenon::TopologicalElement;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  static const auto desc =
      parthenon::MakePackDescriptor<temperature, Egroup, Fgroup>(md.get());
  auto pack = desc.GetPack(md.get());
  static const auto desc_star =
      parthenon::MakePackDescriptor<temperature0, Egroup, Fgroup>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());

  auto pkg = md->GetMeshPointer()->packages.Get("multigroup_diffusion_package");
  const int ngroup = pkg->Param<int>("ngroup");

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, pack.GetNBlocks(), md.get(), TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          pack_star(b, temperature0(), k, j, i) = pack(b, temperature(), k, j, i);
          for (int g = 0; g < ngroup; ++g) {
            pack_star(b, Egroup(g), k, j, i) = pack(b, Egroup(g), k, j, i);
            pack_star(b, TE::F1, Fgroup(g), k, j, i) =
                pack(b, TE::F1, Fgroup(g), k, j, i);
            pack_star(b, TE::F2, Fgroup(g), k, j, i) =
                pack(b, TE::F2, Fgroup(g), k, j, i);
            pack_star(b, TE::F3, Fgroup(g), k, j, i) =
                pack(b, TE::F3, Fgroup(g), k, j, i);
          }
        });
      });
  return TaskStatus::complete;
}

// Add the linear solve update to E and the linearized change to T. If l1 is not null, the
// change is added to the L1 sums of the pass: l1 = {sum |dE|, sum E, sum |dT|, sum T},
// where the state sums are only added if add_state_sums.
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::ApplyUpdate(
    std::shared_ptr<parthenon::MeshData<Real>> md_star,
    std::shared_ptr<parthenon::MeshData<Real>> md_u,
    std::shared_ptr<parthenon::MeshData<Real>> md_base, AllReduce<std::vector<Real>> *l1,
    bool add_state_sums) {
  using namespace parthenon;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using namespace MultiGroupVars;

  static const auto desc_u = parthenon::MakePackDescriptor<Egroup>(md_u.get());
  auto pack_u = desc_u.GetPack(md_u.get());

  static const auto desc_base =
      parthenon::MakePackDescriptor<temperature, Egroup, dTc, sigma, dSdT,
                                    ccbulk::internal_energy>(md_base.get());
  auto pack_base = desc_base.GetPack(md_base.get());

  static const auto desc_star =
      parthenon::MakePackDescriptor<temperature0>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());

  auto pkg = md_u->GetMeshPointer()->packages.Get("multigroup_diffusion_package");
  const int ngroup = pkg->Param<int>("ngroup");
  const bool update_temperature = pkg->Param<bool>("update_temperature");

  using rt =
      RiotFlatReduce::ReductionType<RiotUtils::GlobalSum<Real, Kokkos::HostSpace, 4>>;
  auto rspace = rt::GetIndexSpace(IndexDomain::interior, pack_u.GetNBlocks(), md_u.get());
  const auto sums = rt::four_d(
      "MultiGroup::ApplyUpdate", rspace,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                    RiotUtils::array_type<Real, 4> &lsum) {
        for (int g = 0; g < ngroup; ++g) {
          const Real dE = pack_u(b, Egroup(g), k, j, i);
          pack_base(b, Egroup(g), k, j, i) += dE;
          lsum.my_array[0] += std::abs(dE);
          lsum.my_array[1] += pack_base(b, Egroup(g), k, j, i);
        }
        Real &T = pack_base(b, temperature(), k, j, i);
        const Real Told = T;
        if (update_temperature) {
          const Real T0 = pack_star(b, temperature0(), k, j, i);

          Real fac = pack_base(b, dTc(), k, j, i);
          for (int g = 0; g < ngroup; ++g) {
            fac += pack_u(b, Egroup(g), k, j, i) * pack_base(b, sigma(g), k, j, i);
          }

          // Treat this as a logarithmic temperature update if it would push the
          // temperature to be negative
          if (fac < -T * 0.9) {
            T *= exp(fac / T);
          } else {
            T += fac;
          }
          Real scale = std::max(std::abs(T - T0), 1.e-2 * T);
          scale = std::max(scale, 1.e2);
          pack_base(b, dTc(), k, j, i) = (T - Told) / scale;
        }
        lsum.my_array[2] += std::abs(T - Told);
        lsum.my_array[3] += T;
      });
  if (l1 != nullptr) {
    Kokkos::fence();
    for (int n = 0; n < 4; ++n)
      if (add_state_sums || n % 2 == 0) l1->val[n] += sums.my_array[n];
  }
  return TaskStatus::complete;
}

// Cell-local Newton iterations on the (E, T) equations of the step,
//   E - E^n - S(T, E) + div(dtcl F) = 0,  Egas(T) - Egas(T^n) + sum_g S_g(T, E) = 0,
// with dtcl F^{n+1} read from the (flux corrected) Egroup fluxes. With the Jacobi pivot
// the flux is from the E at entry, Ehat, and the neighbour E is held fixed, so the
// divergence moves with the cell's own E as div + Dg (E - Ehat). With the FixedFlux
// pivot the divergence is held fixed. If l1 is not null, the change over the iterations
// is added to the L1 sums of the pass (see ApplyUpdate).
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::LocalNewton(
    std::shared_ptr<parthenon::MeshData<Real>> md_star,
    std::shared_ptr<parthenon::MeshData<Real>> md_base,
    std::shared_ptr<parthenon::MeshData<Real>> md_scratch, Real dt, int niter,
    LocalPivot pivot, AllReduce<std::vector<Real>> *l1, bool add_state_sums) {

  using namespace parthenon;
  using namespace MultiGroupVars;

  using TE = parthenon::TopologicalElement;

  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  if (niter < 1) return TaskStatus::complete;

  auto pmesh = md_base->GetMeshPointer();
  const int ndim = pmesh->ndim;

  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  const Real c_light = pkg->Param<Real>("c_light");
  const int ngroup = pkg->Param<int>("ngroup");
  const bool update_temperature = pkg->Param<bool>("update_temperature");

  MaterialHelpers mat_helpers(pmesh, "multigroup_diffusion_package", temperature());
  SourceHelper source_helper(pmesh, dt);

  static const auto desc_base =
      parthenon::MakePackDescriptor<temperature, ccbulk::internal_energy, ccbulk::rho,
                                    ccmat::rho, cm::rho, ccmat::volume_fraction, Egroup,
                                    dTc, dSdT, diag_D, Egas0, face_area, volume,
                                    cm::ionization_zbar, cm::lr_cache, cm::lT_cache>(
          md_base.get(), {}, {PDOpt::WithFluxes});
  auto pack_base = desc_base.GetPack(md_base.get());

  static const auto desc_star =
      parthenon::MakePackDescriptor<temperature0, Egroup>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());

  // E and T at entry, Ehat in md_scratch and T in dTc
  static const auto desc_scr = parthenon::MakePackDescriptor<Egroup>(md_scratch.get());
  auto pack_scr = desc_scr.GetPack(md_scratch.get());

  const Real dtcl = dt * c_light;
  const bool jacobi = pivot == LocalPivot::Jacobi;

  using ltc = RiotUtils::LoopType<>;
  auto cell_space = ltc::GetIndexSpace(IndexDomain::interior, 0, pack_base.GetNBlocks(),
                                       md_base.get(), TE::CC);
  if (jacobi || l1 != nullptr) {
    RiotLoop::outer(
        cell_space, KOKKOS_LAMBDA(const ltc::idx_range_t &idx_range, const int b) {
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            for (int g = 0; g < ngroup; ++g)
              pack_scr(b, Egroup(g), k, j, i) = pack_base(b, Egroup(g), k, j, i);
            pack_base(b, dTc(), k, j, i) = pack_base(b, temperature(), k, j, i);
          });
        });
  }

  // Egroup, dSdT and the geometry are node mem aligned, the material fields are not
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack_base.GetNBlocks(),
                                     md_base.get(), TE::CC);
  idx_space.template AddPerPointScratch<Real, MAX_GROUPS>(4); // aa, daadT, S, dSdt
  idx_space.template AddPerPointScratch<Real>(2);             // denom, Egas
  for (int iter = 0; iter < niter; ++iter) {
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          auto aa = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          auto daadT = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          mat_helpers.CalculateMultiGroupOpacities<temperature>(
              idx_range, pack_base, pack_base, b, MaterialHelpers::AlphaAbsMGScratch(aa),
              MaterialHelpers::dAlphaAbsMGdTScratch(daadT));

          auto S = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          auto dSdt = RiotLoop::GetPerPointScratch<Real, MAX_GROUPS>(idx_range);
          source_helper.CalculateSource<temperature>(idx_range, pack_base, pack_base, aa,
                                                     daadT, b, S, dSdt);

          // denom is seeded with the total heat capacity (Cv).
          auto denom = RiotLoop::GetPerPointScratch<Real>(idx_range);
          auto Egas = RiotLoop::GetPerPointScratch<Real>(idx_range);
          mat_helpers.CalculateEos<temperature>(idx_range, pack_base, pack_base, b,
                                                MaterialHelpers::CvScratch(denom),
                                                MaterialHelpers::EgasScratch(Egas));

          idx_range.TeamBarrier();
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            const Real AreaX1p = pack_base(b, TE::F1, face_area(), k, j, i + 1);
            const Real AreaX1m = pack_base(b, TE::F1, face_area(), k, j, i);
            const Real AreaX2p = pack_base(b, TE::F2, face_area(), k, j + (ndim > 1), i);
            const Real AreaX2m = pack_base(b, TE::F2, face_area(), k, j, i);
            const Real AreaX3p = pack_base(b, TE::F3, face_area(), k + (ndim > 2), j, i);
            const Real AreaX3m = pack_base(b, TE::F3, face_area(), k, j, i);
            const Real iVol = pack_base(b, volume(), k, j, i);

            Real RT = Egas(k, j, i) - pack_base(b, Egas0(), k, j, i);
            for (int g = 0; g < ngroup; ++g) {
              Real &E = pack_base(b, Egroup(g), k, j, i);
              Real div = AreaX1p * pack_base.flux(b, X1DIR, Egroup(g), k, j, i + 1) -
                         AreaX1m * pack_base.flux(b, X1DIR, Egroup(g), k, j, i);
              if (ndim > 1)
                div += AreaX2p * pack_base.flux(b, X2DIR, Egroup(g), k, j + 1, i) -
                       AreaX2m * pack_base.flux(b, X2DIR, Egroup(g), k, j, i);
              if (ndim > 2)
                div += AreaX3p * pack_base.flux(b, X3DIR, Egroup(g), k + 1, j, i) -
                       AreaX3m * pack_base.flux(b, X3DIR, Egroup(g), k, j, i);
              Real REg =
                  E - pack_star(b, Egroup(g), k, j, i) - S(g, k, j, i) + div * iVol;

              const Real Dg = jacobi ? pack_base(b, diag_D(g), k, j, i) : 0.0;
              if (jacobi) REg += Dg * (E - pack_scr(b, Egroup(g), k, j, i));

              // Contribute to the temperature residual and denominator
              const Real tau = dtcl * aa(g, k, j, i);
              const Real ag = 1.0 + tau + Dg;
              RT += S(g, k, j, i) + tau / ag * REg;
              denom(k, j, i) += dSdt(g, k, j, i) * (1.0 + Dg) / ag;
              dSdt(g, k, j, i) /= ag;

              // Add the first correction to Egroup
              E -= REg / ag;
            }

            if (update_temperature) {
              const Real dT = -RT / denom(k, j, i);
              Real &T = pack_base(b, temperature(), k, j, i);
              if (dT < -T * 0.9) {
                T *= exp(dT / T);
              } else {
                T += dT;
              }

              for (int g = 0; g < ngroup; ++g) {
                pack_base(b, Egroup(g), k, j, i) += dSdt(g, k, j, i) * dT;
              }
            }
          });
        });
  }

  if (l1 != nullptr) {
    using rt =
        RiotFlatReduce::ReductionType<RiotUtils::GlobalSum<Real, Kokkos::HostSpace, 4>>;
    auto rspace =
        rt::GetIndexSpace(IndexDomain::interior, pack_base.GetNBlocks(), md_base.get());
    const auto sums = rt::four_d(
        "MultiGroup::LocalNewton", rspace,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                      RiotUtils::array_type<Real, 4> &lsum) {
          for (int g = 0; g < ngroup; ++g) {
            lsum.my_array[0] += std::abs(pack_base(b, Egroup(g), k, j, i) -
                                         pack_scr(b, Egroup(g), k, j, i));
            lsum.my_array[1] += pack_base(b, Egroup(g), k, j, i);
          }
          lsum.my_array[2] += std::abs(pack_base(b, temperature(), k, j, i) -
                                       pack_base(b, dTc(), k, j, i));
          lsum.my_array[3] += pack_base(b, temperature(), k, j, i);
        });
    Kokkos::fence();
    for (int n = 0; n < 4; ++n)
      if (add_state_sums || n % 2 == 0) l1->val[n] += sums.my_array[n];
  }
  return TaskStatus::complete;
}

template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::EnergyDiagnostic(
    std::shared_ptr<parthenon::MeshData<Real>> md_star,
    std::shared_ptr<parthenon::MeshData<Real>> md_base,
    AllReduce<std::vector<Real>> *sums) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pmesh = md_base->GetMeshPointer();
  const int ndim = pmesh->ndim;
  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  const int ngroup = pkg->Param<int>("ngroup");
  using internal_energy =
      std::conditional_t<std::is_same_v<temperature, ccbulk::temperature>,
                         ccbulk::internal_energy, ccbulk::electron_internal_energy>;

  static const auto desc_base =
      parthenon::MakePackDescriptor<temperature, internal_energy, ccbulk::rho, ccmat::rho,
                                    cm::rho, ccmat::volume_fraction, Egroup, Egas0, dTc,
                                    face_area, volume, cm::ionization_zbar, cm::lr_cache,
                                    cm::lT_cache>(md_base.get(), {}, {PDOpt::WithFluxes});
  auto pack_base = desc_base.GetPack(md_base.get());
  static const auto desc_star = parthenon::MakePackDescriptor<Egroup>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());

  MaterialHelpers mat_helpers(pmesh, "multigroup_diffusion_package", temperature());

  // Egas(T^{n+1}) into dTc
  using lt = RiotUtils::LoopType<LoopConstraint::DifferentMemSpaces>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack_base.GetNBlocks(),
                                     md_base.get(), TE::CC);
  idx_space.template AddPerPointScratch<Real>(1); // Egas
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto Egas = RiotLoop::GetPerPointScratch<Real>(idx_range);
        mat_helpers.CalculateEos<temperature>(idx_range, pack_base, pack_base, b,
                                              MaterialHelpers::EgasScratch(Egas));
        idx_range.TeamBarrier();
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          pack_base(b, dTc(), k, j, i) = Egas(k, j, i);
        });
      });

  // {sum vol (Egas - eint), sum vol (Egas - Egas0), sum vol dErad, net outflow
  // sum A dtcl F, sum vol |Egas - Egas0|, sum vol (Egas + Erad)}
  using rt =
      RiotFlatReduce::ReductionType<RiotUtils::GlobalSum<Real, Kokkos::HostSpace, 6>>;
  auto rspace =
      rt::GetIndexSpace(IndexDomain::interior, pack_base.GetNBlocks(), md_base.get());
  const auto s = rt::four_d(
      "MultiGroup::EnergyDiagnostic", rspace,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                    RiotUtils::array_type<Real, 6> &lsum) {
        const Real vol = 1.0 / pack_base(b, volume(), k, j, i);
        const Real Egas = pack_base(b, dTc(), k, j, i);
        const Real degas = Egas - pack_base(b, Egas0(), k, j, i);
        Real derad{0.0}, erad{0.0}, out{0.0};
        for (int g = 0; g < ngroup; ++g) {
          derad += pack_base(b, Egroup(g), k, j, i) - pack_star(b, Egroup(g), k, j, i);
          erad += pack_base(b, Egroup(g), k, j, i);
          out += pack_base(b, TE::F1, face_area(), k, j, i + 1) *
                     pack_base.flux(b, X1DIR, Egroup(g), k, j, i + 1) -
                 pack_base(b, TE::F1, face_area(), k, j, i) *
                     pack_base.flux(b, X1DIR, Egroup(g), k, j, i);
          if (ndim > 1)
            out += pack_base(b, TE::F2, face_area(), k, j + 1, i) *
                       pack_base.flux(b, X2DIR, Egroup(g), k, j + 1, i) -
                   pack_base(b, TE::F2, face_area(), k, j, i) *
                       pack_base.flux(b, X2DIR, Egroup(g), k, j, i);
          if (ndim > 2)
            out += pack_base(b, TE::F3, face_area(), k + 1, j, i) *
                       pack_base.flux(b, X3DIR, Egroup(g), k + 1, j, i) -
                   pack_base(b, TE::F3, face_area(), k, j, i) *
                       pack_base.flux(b, X3DIR, Egroup(g), k, j, i);
        }
        lsum.my_array[0] += vol * (Egas - pack_base(b, internal_energy(), k, j, i));
        lsum.my_array[1] += vol * degas;
        lsum.my_array[2] += vol * derad;
        lsum.my_array[3] += out;
        lsum.my_array[4] += vol * std::abs(degas);
        lsum.my_array[5] += vol * (Egas + erad);
      });
  Kokkos::fence();
  for (int n = 0; n < 6; ++n)
    sums->val[n] += s.my_array[n];
  return TaskStatus::complete;
}

template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::CorrectTotalEnergy(
    std::shared_ptr<parthenon::MeshData<Real>> md_base) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pmesh = md_base->GetMeshPointer();

  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  const int ngroup = pkg->Param<int>("ngroup");

  // Select which internal energy to update based on the type of the temperature, either
  // the electron internal energy or the ion internal energy
  using internal_energy =
      std::conditional_t<std::is_same_v<temperature, ccbulk::temperature>,
                         ccbulk::internal_energy, ccbulk::electron_internal_energy>;

  static const auto desc_base =
      parthenon::MakePackDescriptor<kappa_face, Fgroup, Egroup, temperature, ccbulk::rho,
                                    internal_energy, ccbulk::total_material_energy,
                                    ccmat::rho, cm::rho, cm::ionization_zbar,
                                    cm::lr_cache, cm::lT_cache>(md_base.get());
  auto pack_base = desc_base.GetPack(md_base.get());

  MaterialHelpers mat_helpers(md_base->GetMeshPointer(), "multigroup_diffusion_package",
                              temperature());

  // Interior plus one ghost layer, matching the old RawMemoryIndexer halo of 1.
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 1, pack_base.GetNBlocks(),
                                     md_base.get(), TE::CC);
  idx_space.template AddPerPointScratch<Real>(1); // eint_new
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto eint_new = RiotLoop::GetPerPointScratch<Real>(idx_range);
        mat_helpers.CalculateEos<temperature>(idx_range, pack_base, pack_base, b,
                                              MaterialHelpers::EgasScratch(eint_new));

        idx_range.TeamBarrier();
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          // Update the conserved energy density
          Real &eint = pack_base(b, internal_energy(), k, j, i);
          pack_base(b, ccbulk::total_material_energy(), k, j, i) +=
              eint_new(k, j, i) - eint;
          eint = eint_new(k, j, i);
        });
      });

  return TaskStatus::complete;
}

// Add the lagged part of the radiation momentum flux, dtcl F^n / (1 + dtcl kappa_face),
// to the diffusive flux of Egroup, which leaves dtcl F^{n+1} in the Egroup fluxes
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::AddLaggedRadiationMomentumFlux(
    std::shared_ptr<parthenon::MeshData<Real>> md_star,
    std::shared_ptr<parthenon::MeshData<Real>> md_base, Real dt) {
  using namespace parthenon;
  using namespace MultiGroupVars;

  auto pmesh = md_base->GetMeshPointer();

  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  const Real c_light = pkg->Param<Real>("c_light");
  const Real dtcl = c_light * dt;
  const int ngroup = pkg->Param<int>("ngroup");

  static const auto desc_base = parthenon::MakePackDescriptor<kappa_face, Egroup>(
      md_base.get(), {}, {PDOpt::WithFluxes});
  auto pack_base = desc_base.GetPack(md_base.get());
  static const auto desc_star = parthenon::MakePackDescriptor<Fgroup>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());

  for (int dim = 0; dim < pmesh->ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack_base.GetNBlocks(),
                                       md_base.get(), te);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            for (int g = 0; g < ngroup; ++g) {
              pack_base.flux(b, dim + 1, Egroup(g), k, j, i) +=
                  pack_star(b, te, Fgroup(g), k, j, i) * dtcl /
                  (1.0 + dtcl * pack_base(b, te, kappa_face(g), k, j, i));
            }
          });
        });
  }
  return TaskStatus::complete;
}

// Store F^{n+1} from the (flux corrected) Egroup fluxes, which hold dtcl F^{n+1}
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::UpdateRadiationMomentum(
    std::shared_ptr<parthenon::MeshData<Real>> md_base, Real dt) {
  using namespace parthenon;
  using namespace MultiGroupVars;

  auto pmesh = md_base->GetMeshPointer();

  auto pkg = pmesh->packages.Get("multigroup_diffusion_package");
  const Real c_light = pkg->Param<Real>("c_light");
  const Real dtcl = c_light * dt;
  const int ngroup = pkg->Param<int>("ngroup");

  static const auto desc_base = parthenon::MakePackDescriptor<Fgroup, Egroup>(
      md_base.get(), {}, {PDOpt::WithFluxes});
  auto pack_base = desc_base.GetPack(md_base.get());

  for (int dim = 0; dim < pmesh->ndim; ++dim) {
    const auto te = dim == 0 ? TE::F1 : (dim == 1 ? TE::F2 : TE::F3);
    using lt = RiotUtils::LoopType<LoopConstraint::NoGhost>;
    auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack_base.GetNBlocks(),
                                       md_base.get(), te);
    RiotLoop::outer(
        idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
          RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
            for (int g = 0; g < ngroup; ++g) {
              pack_base(b, te, Fgroup(g), k, j, i) =
                  pack_base.flux(b, dim + 1, Egroup(g), k, j, i) / dtcl;
            }
          });
        });
  }
  return TaskStatus::complete;
}

template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::InitializeGeometry(
    std::shared_ptr<parthenon::MeshData<Real>> &md_mat) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  const int ndim = md_mat->GetMeshPointer()->ndim;
  using TE = parthenon::TopologicalElement;
  using namespace RadiationDiffusion::MultiGroupVars;
  static auto desc =
      parthenon::MakePackDescriptor<face_area, DeltaX, volume>(md_mat.get());
  auto pack = desc.GetPack(md_mat.get());
  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::entire, 0, pack.GetNBlocks(), md_mat.get(), TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const auto &coords = pack.GetCoordinates(b);
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          pack(b, volume(), k, j, i) = 1.0 / coords.CellVolume(k, j, i);
          pack(b, TE::F1, face_area(), k, j, i) =
              coords.template FaceArea<X1DIR>(k, j, i);
          pack(b, TE::F2, face_area(), k, j, i) =
              coords.template FaceArea<X2DIR>(k, j, i);
          pack(b, TE::F3, face_area(), k, j, i) =
              coords.template FaceArea<X3DIR>(k, j, i);
          pack(b, TE::F1, DeltaX(), k, j, i) = 1.0 / coords.template Dxc<X1DIR>(k, j, i);
          pack(b, TE::F2, DeltaX(), k, j, i) = 1.0 / coords.template Dxc<X2DIR>(k, j, i);
          pack(b, TE::F3, DeltaX(), k, j, i) = 1.0 / coords.template Dxc<X3DIR>(k, j, i);
        });
      });
  return TaskStatus::complete;
}

// Store log(E / E^n) and log(T / T^n) of the step for the next step's initial guess
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::SaveStepChange(
    std::shared_ptr<parthenon::MeshData<Real>> md_star,
    std::shared_ptr<parthenon::MeshData<Real>> md_base) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  using TE = parthenon::TopologicalElement;
  static const auto desc =
      parthenon::MakePackDescriptor<temperature, Egroup, dlogE_prev, dlogT_prev>(
          md_base.get());
  auto pack = desc.GetPack(md_base.get());
  static const auto desc_star =
      parthenon::MakePackDescriptor<temperature0, Egroup>(md_star.get());
  auto pack_star = desc_star.GetPack(md_star.get());
  auto pkg = md_base->GetMeshPointer()->packages.Get("multigroup_diffusion_package");
  const int ngroup = pkg->Param<int>("ngroup");

  auto dlog = [](const Real a, const Real b) {
    return (a > 0.0 && b > 0.0) ? std::log(a / b) : 0.0;
  };
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(),
                                     md_base.get(), TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          pack(b, dlogT_prev(), k, j, i) = dlog(pack(b, temperature(), k, j, i),
                                                pack_star(b, temperature0(), k, j, i));
          for (int g = 0; g < ngroup; ++g)
            pack(b, dlogE_prev(g), k, j, i) =
                dlog(pack(b, Egroup(g), k, j, i), pack_star(b, Egroup(g), k, j, i));
        });
      });
  return TaskStatus::complete;
}

// Advance E and T by ratio times the last step's log change, by at most a factor of 2
template <class temperature>
parthenon::TaskStatus MultiGroupTasks<temperature>::ApplyInitialGuess(
    std::shared_ptr<parthenon::MeshData<Real>> md_base, Real ratio) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  using TE = parthenon::TopologicalElement;
  static const auto desc =
      parthenon::MakePackDescriptor<temperature, Egroup, dlogE_prev, dlogT_prev>(
          md_base.get());
  auto pack = desc.GetPack(md_base.get());
  auto pkg = md_base->GetMeshPointer()->packages.Get("multigroup_diffusion_package");
  const int ngroup = pkg->Param<int>("ngroup");
  const bool update_temperature = pkg->Param<bool>("update_temperature");

  const Real lmax = std::log(2.0);
  auto factor = [=](const Real dl) {
    return std::exp(std::min(std::max(ratio * dl, -lmax), lmax));
  };
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, pack.GetNBlocks(),
                                     md_base.get(), TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          if (update_temperature)
            pack(b, temperature(), k, j, i) *= factor(pack(b, dlogT_prev(), k, j, i));
          for (int g = 0; g < ngroup; ++g)
            pack(b, Egroup(g), k, j, i) *= factor(pack(b, dlogE_prev(g), k, j, i));
        });
      });
  return TaskStatus::complete;
}

template struct MultiGroupTasks<cell_variables::cell_averaged::bulk::temperature>;
template struct MultiGroupTasks<
    cell_variables::cell_averaged::bulk::electron_temperature>;

} // namespace RadiationDiffusion
