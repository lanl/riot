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
#ifndef RESISTIVITY_RESISTIVITY_EQUATION_HPP_
#define RESISTIVITY_RESISTIVITY_EQUATION_HPP_
// This file was made in part with generative AI.
//
// Backward Euler step of Ohmic resistivity for the face field B,
//   A B = [1 + dt (curl eta curl - grad eta div)] B = B^n,
// where the grad-div term makes A elliptic (I - dt eta Laplacian for constant eta) and
// does not change the curl part. Since the discrete div curl vanishes, div(A B) =
// (1 - dt div eta grad) div B, so div B stays zero up to the solver tolerance. The
// resistive step then takes E = eta curl B on the edges and applies the usual CT update
// to B^n, which keeps div B at round-off.

#include <memory>

#include <parthenon/package.hpp>
#include <solvers/bicgstab_solver.hpp>
#include <solvers/internal_prolongation.hpp>
#include <solvers/mg_solver.hpp>

#include "variables.hpp"

namespace GeneralizedOhm {

class ResistiveEquation {
 public:
  using IndependentVars =
      parthenon::TypeList<face_variables::face_averaged::bulk::resistive_bfield>;

  // Add tasks to store A md_in in md_out. Ghost faces of md_in must be up to date.
  parthenon::TaskID Ax(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_out);

  // Store the diagonal of A in md_diag. Exact apart from flux corrections.
  parthenon::TaskStatus SetDiagonal(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> &md_diag);

  // Add tasks to the multigrid setup of the level of md, after its restriction
  parthenon::TaskID AddSetupTasks(parthenon::TaskList &tl, parthenon::TaskID dependence,
                                  std::shared_ptr<parthenon::MeshData<Real>> &md);
};

// Multigrid restriction is full weighting, since restricting face residuals by the face
// average (injection along the face normal) stalls the smoother
using ResistiveSolver = parthenon::solvers::BiCGSTABSolver<
    ResistiveEquation,
    parthenon::solvers::MGSolver<ResistiveEquation,
                                 parthenon::solvers::ProlongationBlockInteriorDefault,
                                 parthenon::solvers::RestrictionFullWeighting>>;

} // namespace GeneralizedOhm

#endif // RESISTIVITY_RESISTIVITY_EQUATION_HPP_
