//========================================================================================
// (C) (or copyright) 2023. Triad National Security, LLC. All rights reserved.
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

// C++ includes
#include <cmath>
#include <limits>

// Parthenon includes
#include <bvals/boundary_conditions_generic.hpp>
#include <solvers/bicgstab_solver.hpp>
#include <solvers/cg_solver.hpp>
#include <solvers/mg_solver.hpp>
#include <solvers/solver_base.hpp>

// Riot includes
#include "hydro/hydro.hpp"
#include "microphysics/eos_riot.hpp"
#include "microphysics/opacity_models.hpp"
#include "radiation_diffusion/diffusion_equation.hpp"
#include "radiation_diffusion/multigroup_diffusion.hpp"
#include "riot_driver.hpp"
#include "riot_utils/riot_loops.hpp"
#include "riot_utils/riot_utils.hpp"

using namespace parthenon::driver::prelude;

namespace RadiationDiffusion {

// using solver_t = preconditioner_t;

namespace {
// Add sum_g (r_g / diag_loc_g)^2 over the interior cells of md_r to *sum. diag_loc is the
// local pivot of the linearized system, so r / diag_loc is the E error that a local
// update with the flux held fixed makes from the residual r.
parthenon::TaskStatus LocalErrorSum(std::shared_ptr<parthenon::MeshData<Real>> md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> md_r,
                                    parthenon::AllReduce<Real> *sum) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  static auto desc_r = parthenon::MakePackDescriptor<Egroup>(md_r.get());
  static auto desc_m = parthenon::MakePackDescriptor<diag_loc>(md_mat.get());
  auto pack_r = desc_r.GetPack(md_r.get());
  auto pack_m = desc_m.GetPack(md_mat.get());
  if (pack_r.GetNBlocks() == 0) return TaskStatus::complete;
  const int ngroup = pack_r.GetSizeHost(0, Egroup());

  using rt =
      RiotFlatReduce::ReductionType<RiotUtils::GlobalSum<Real, Kokkos::HostSpace, 1>>;
  auto rspace = rt::GetIndexSpace(IndexDomain::interior, pack_r.GetNBlocks(), md_r.get());
  const auto local = rt::four_d(
      "MultiGroup::LocalErrorSum", rspace,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                    RiotUtils::array_type<Real, 1> &lsum) {
        for (int g = 0; g < ngroup; ++g) {
          const Real e = pack_r(b, Egroup(g), k, j, i) / pack_m(b, diag_loc(g), k, j, i);
          lsum.my_array[0] += e * e;
        }
      });
  Kokkos::fence();
  sum->val += local.my_array[0];
  return TaskStatus::complete;
}
} // namespace

// linear_tolerance_mode=solver uses the tolerances of diffusion/linear_solver_params.
// linear_tolerance_mode=energy sets them each step (see Step): the absolute tolerance is
// linear_energy_tolerance * rms(E^n), there is no relative test, and BiCGStab stops on
// the local error norm, rms(r / diag_loc), instead of on the rms residual.
template <class temperature>
std::shared_ptr<parthenon::solvers::SolverBase> GetSolverSptr(ParameterInput *pin,
                                                              StateDescriptor *pkg) {
  using namespace MultiGroupVars;
  using equations_coupled_t =
      LinearizedRadiationDiffusionEquation<Egroup, diag_loc, D, D, true>;
  using equations_uncoupled_t =
      LinearizedRadiationDiffusionEquation<Egroup, diag_loc, D, D, false>;
  using prolongator_t = parthenon::solvers::ProlongationBlockInteriorZeroDirichlet;
  using restrictor_t = parthenon::solvers::RestrictionCombined;
  using preconditioner_t =
      parthenon::solvers::MGSolver<equations_uncoupled_t, prolongator_t, restrictor_t>;

  // using solver_t =
  //     parthenon::solvers::TridiagSolver<equations_t>;
  using solver_t =
      parthenon::solvers::BiCGSTABSolver<equations_uncoupled_t, preconditioner_t>;
  using MG = MultiGroup<temperature>;
  auto solver = std::make_shared<solver_t>(
      MG::multigroup_base_container, MG::multigroup_u_container,
      MG::multigroup_rhs_container, pin, "diffusion/linear_solver_params");

  const std::string mode = pin->GetOrAddString(
      "diffusion", "linear_tolerance_mode", "energy", {"energy", "solver"},
      "energy: absolute tolerance linear_energy_tolerance * rms(E^n) on rms(r / "
      "diag_loc) each step. solver: the tolerances of diffusion/linear_solver_params.");
  const bool energy_mode = mode == "energy";
  pkg->AddParam<>("linear_tolerance_energy", energy_mode);
  pkg->AddParam<>("linear_energy_tolerance",
                  pin->GetOrAddReal("diffusion", "linear_energy_tolerance", 1.e-5,
                                    "linear_tolerance_mode=energy: tolerance on "
                                    "rms(r / diag_loc) / rms(E^n)."));
  auto &params = solver->GetParams();
  pkg->AddParam<>("linear_abs_tol", params.absolute_residual_tolerance);
  pkg->AddParam<>("linear_rel_tol", params.relative_residual_tolerance);
  // Persistent, see step_change_norm
  pkg->AddParam<>("linear_tolerance_e2", std::make_shared<parthenon::AllReduce<Real>>());

  if (energy_mode) {
    const Real ngroup = pkg->Param<int>("ngroup");
    auto sum = std::make_shared<parthenon::AllReduce<Real>>();
    auto out = params.stop_norm;
    params.stop_norm_tasks = [sum, out,
                              ngroup](parthenon::TaskList &tl, parthenon::TaskID dep,
                                      std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                      std::shared_ptr<parthenon::MeshData<Real>> &md_r) {
      using parthenon::TaskQualifier;
      using parthenon::TaskStatus;
      auto zero = tl.AddTask(
          TaskQualifier::once_per_region | TaskQualifier::local_sync, dep,
          [](parthenon::AllReduce<Real> *s) {
            s->val = 0.0;
            return TaskStatus::complete;
          },
          sum.get());
      auto local = tl.AddTask(TaskQualifier::local_sync, zero, LocalErrorSum, md_mat,
                              md_r, sum.get());
      auto start =
          tl.AddTask(TaskQualifier::once_per_region, local,
                     &parthenon::AllReduce<Real>::StartReduce, sum.get(), MPI_SUM);
      auto finish =
          tl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync, start,
                     &parthenon::AllReduce<Real>::CheckReduce, sum.get());
      return tl.AddTask(
          TaskQualifier::once_per_region | TaskQualifier::local_sync, finish,
          [](parthenon::AllReduce<Real> *s, std::shared_ptr<Real> out, Real ngroup,
             parthenon::Mesh *pm) {
            *out = std::sqrt(s->val / (pm->GetTotalCells() * ngroup));
            return TaskStatus::complete;
          },
          sum.get(), out, ngroup, md_r->GetMeshPointer());
    };
  }
  return solver;
}

// With linear_tolerance_mode=energy, set the step's linear absolute tolerance to
// linear_energy_tolerance * rms(E^n) from the start of step E in md_star
parthenon::TaskID
AddLinearToleranceTasks(parthenon::TaskList &tl, parthenon::TaskID dep,
                        std::shared_ptr<parthenon::MeshData<Real>> &md_star,
                        StateDescriptor *pkg) {
  using namespace parthenon;
  using namespace MultiGroupVars;
  if (!pkg->Param<bool>("linear_tolerance_energy")) return dep;
  auto e2 = pkg->Param<std::shared_ptr<AllReduce<Real>>>("linear_tolerance_e2");
  auto dot =
      solvers::utils::DotProduct<TypeList<Egroup>>(dep, tl, e2.get(), md_star, md_star);
  auto pmesh = md_star->GetMeshPointer();
  return tl.AddTask(
      TaskQualifier::once_per_region | TaskQualifier::local_sync, dot,
      // e2 is held by value since the task list runs after Step returns
      [](std::shared_ptr<AllReduce<Real>> e2, std::shared_ptr<Real> abs_tol,
         std::shared_ptr<Real> rel_tol, Real eps, Real nelements) {
        *abs_tol = eps * std::sqrt(e2->val / nelements);
        *rel_tol = 0.0;
        return TaskStatus::complete;
      },
      e2, pkg->Param<std::shared_ptr<Real>>("linear_abs_tol"),
      pkg->Param<std::shared_ptr<Real>>("linear_rel_tol"),
      pkg->Param<Real>("linear_energy_tolerance"),
      static_cast<Real>(pmesh->GetTotalCells() * pkg->Param<int>("ngroup")));
}

template std::shared_ptr<parthenon::solvers::SolverBase>
GetSolverSptr<cell_variables::cell_averaged::bulk::temperature>(ParameterInput *,
                                                                StateDescriptor *);
template std::shared_ptr<parthenon::solvers::SolverBase>
GetSolverSptr<cell_variables::cell_averaged::bulk::electron_temperature>(
    ParameterInput *, StateDescriptor *);

} // namespace RadiationDiffusion
