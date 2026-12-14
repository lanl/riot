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
#ifndef RADIATION_TRANSPORT_ALGORITHMS_JACOBI_HPP_
#define RADIATION_TRANSPORT_ALGORITHMS_JACOBI_HPP_
// This file was made in part with generative AI.

// Parthenon headers
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

// Riot headers
#include "radiation_transport/transport_utils/transport_utils.hpp"
#include "variables.hpp"

using namespace parthenon;
using namespace parthenon::package::prelude;

namespace Jacobi {

//----------------------------------------------------------------------------------------
// Templated on the temperature the radiation couples to (see CoupledFields)
template <class temperature>
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin,
                                            StateDescriptor *materials);
Real EstimateTimestepMesh(MeshData<Real> *md);

//----------------------------------------------------------------------------------------
// Wrapper Jacobi TaskCollection
template <class temperature>
TaskCollection JacobiTasks(Mesh *pm, parthenon::SimTime &tm, const Real dt);

//----------------------------------------------------------------------------------------
// Jacobi Transport (host-driven, subcycle-capable): solve and commit phases
template <class temperature>
TaskCollection JacobiSolve(Mesh *pmesh, const Real time, const Real dt);
template <class temperature>
TaskCollection JacobiCommit(Mesh *pmesh, const Real dt);
template <class temperature>
TaskID CreateJacobiTaskList(const TaskID &begin, const int i, Mesh *pmesh,
                            TaskList &solver, TaskID solver_id,
                            parthenon::AllReduce<HostArray1D<Real>> *presidual,
                            std::shared_ptr<MeshData<Real>> rbase,
                            std::shared_ptr<MeshData<Real>> riter,
                            std::shared_ptr<MeshData<Real>> rout,
                            std::shared_ptr<MeshData<Real>> ubase, const Real dt);
TaskStatus CheckConvergence(HostArray1D<Real> *residual, MeshData<Real> *rbase,
                            MeshData<Real> *riter, MeshData<Real> *rout);
TaskStatus IncrementCounterAndSetResidual(HostArray1D<Real> *vresidual, Mesh *pmesh);
TaskStatus CompletionFunction(int i, HostArray1D<Real> *presidual, MeshData<Real> *riter,
                              MeshData<Real> *rout);
template <class temperature>
TaskStatus SetOpacities(MeshData<Real> *rbase, MeshData<Real> *ubase);
TaskStatus ResetIterator(MeshData<Real> *rbase, const Real time, const Real dt);
TaskStatus JacobiUpdate(MeshData<Real> *rbase, MeshData<Real> *riter,
                        MeshData<Real> *rout, const Real dt);

//----------------------------------------------------------------------------------------
// Coupling
TaskStatus UpdateOpacities(MeshData<Real> *rbase, MeshData<Real> *ubase);
template <class temperature>
TaskStatus ApplyRHS(MeshData<Real> *rbase, MeshData<Real> *rout, MeshData<Real> *ubase,
                    const Real dt);
template <class temperature>
TaskStatus JacobiFeedback(MeshData<Real> *rbase, MeshData<Real> *riter,
                          MeshData<Real> *rout, MeshData<Real> *ubase, const Real dt);

//----------------------------------------------------------------------------------------
//! \fn  void GCoef
//! \brief Computes matrix coefficients for Jacobi
template <int SDIR>
KOKKOS_FORCEINLINE_FUNCTION static void
GCoef(const parthenon::Coordinates_t &coords, const ParArrayND<Real> &cp,
      const std::array<int, 3> &NDIR, const Real &ivol, const bool &split_g1,
      const std::array<Real, 6> &tau, const int &aa, const int &k, const int &j,
      const int &i, Real &g1p, Real &g1pp, Real &glra, Real &glrb) {
  // Directions
  const Real &nn = cp(aa, NDIR[SDIR - 1]);
  const bool up = (nn >= 0.0);
  const bool down = (nn < 0.0);
  const int sgnn = up - down;
  constexpr bool x1d = (SDIR == X1DIR);
  constexpr bool x2d = (SDIR == X2DIR);
  constexpr bool x3d = (SDIR == X3DIR);

  // Compute L and R wave speeds at i face
  Real fb = FaceWeights(nn, tau[2 * (SDIR - 1)])[0];
  Real ww = ivol * nn * coords.FaceArea<SDIR>(k, j, i);
  Real ss = sgnn * fb;
  g1p += ww * (ss - fb * (!split_g1 || down));
  g1pp += -split_g1 * up * ww * fb;
  glra = -ww * (fb + ss);

  // Compute L and R wave speeds at i+1 face
  fb = FaceWeights(nn, tau[2 * (SDIR - 1) + 1])[0];
  ww = ivol * nn * coords.FaceArea<SDIR>(k + x3d, j + x2d, i + x1d);
  ss = sgnn * fb;
  g1p += ww * (ss + fb * (!split_g1 || up));
  g1pp += split_g1 * down * ww * fb;
  glrb = ww * (fb - ss);

  return;
}

//----------------------------------------------------------------------------------------
//! \fn  Real SourceFlux
//! \brief Flux divergence of the source function part of the face flux,
//! (1 - b) n (S_L + S_R) / 2, at the i and i+1 faces: returns the (lagged) neighbor part
//! and accumulates the coefficient gs of the cell's own S (implicit in ApplyRHS)
template <int SDIR, typename V1>
KOKKOS_FORCEINLINE_FUNCTION static Real
SourceFlux(V1 &pack, const parthenon::Coordinates_t &coords, const ParArrayND<Real> &cp,
           const std::array<int, 3> &NDIR, const Real &ivol,
           const std::array<Real, 6> &tau, const int &aa, const int &b, const int &gg,
           const int &k, const int &j, const int &i, Real &gs) {
  namespace ccr = cell_variables::cell_averaged::rad;
  constexpr int x1d = (SDIR == X1DIR);
  constexpr int x2d = (SDIR == X2DIR);
  constexpr int x3d = (SDIR == X3DIR);

  // Face weights (ww * (1 - b)) at i and i+1 faces
  const Real &nn = cp(aa, NDIR[SDIR - 1]);
  const Real fl = FaceWeights(nn, tau[2 * (SDIR - 1)])[1];
  const Real fr = FaceWeights(nn, tau[2 * (SDIR - 1) + 1])[1];
  const Real wl = ivol * nn * coords.FaceArea<SDIR>(k, j, i) * fl;
  const Real wr = ivol * nn * coords.FaceArea<SDIR>(k + x3d, j + x2d, i + x1d) * fr;
  gs += wr - wl;

  return wr * pack(b, ccr::source(gg), k + x3d, j + x2d, i + x1d) -
         wl * pack(b, ccr::source(gg), k - x3d, j - x2d, i - x1d);
}

//----------------------------------------------------------------------------------------
//! \fn  Real G1Coef
//! \brief Computes the Jacobi coefficient g1 and accumulates the coefficient gs of the
//! cell's own source function in the face fluxes (see SourceFlux) and angular edges (see
//! AngularWeight)
KOKKOS_FORCEINLINE_FUNCTION static Real
G1Coef(const parthenon::Coordinates_t &coords, const ParArrayND<Real> &cp,
       const std::array<int, 3> &NDIR, const int ndim, const ParArrayND<Real> &wght,
       const ParArrayND<Real> &gflx, const ParArrayND<Real> &arcw,
       const ParArrayND<int> &numn, const ParArrayND<int> &indn, const Real &ivol,
       const Real &mcw, const bool &split_g1, const int &nchain,
       const std::array<Real, 6> &tau, const int &aa, const int &k, const int &j,
       const int &i, Real &gs) {
  // Contributions from each spatial flux direction
  Real g1p = 1.0;
  for (int dir = X1DIR; dir <= ndim; ++dir) {
    // Directions
    const Real &nn = cp(aa, NDIR[dir - 1]);
    const bool up = (nn >= 0.0);
    const bool down = (nn < 0.0);
    const int sgnn = up - down;
    const bool x1d = (dir == X1DIR);
    const bool x2d = (dir == X2DIR);
    const bool x3d = (dir == X3DIR);

    // Compute L and R wave speeds at i face
    const auto [fbl, fcl] = FaceWeights(nn, tau[2 * (dir - 1)]);
    Real ww = ivol * nn * coords.FaceArea(dir, k, j, i);
    Real ss = sgnn * fbl;
    g1p += ww * (ss - fbl * (!split_g1 || down));
    gs -= ww * fcl;

    // Compute L and R wave speeds at i+1 face
    const auto [fbr, fcr] = FaceWeights(nn, tau[2 * (dir - 1) + 1]);
    ww = ivol * nn * coords.FaceArea(dir, k + x3d, j + x2d, i + x1d);
    ss = sgnn * fbr;
    g1p += ww * (ss + fbr * (!split_g1 || up));
    gs += ww * fcr;
  }

  // Contributions from each angular flux direction
  [[maybe_unused]] auto &wght_ = wght;
  [[maybe_unused]] auto &numn_ = numn;
  [[maybe_unused]] auto &gflx_ = gflx;
  [[maybe_unused]] auto &arcw_ = arcw;
  [[maybe_unused]] auto &indn_ = indn;
  if constexpr (do_angular_fluxes) {
    const Real mcw_over_ww = mcw / wght_(aa);
    const auto [blo, bhi] = ChainWeights(cp, NDIR, wght_, nchain, tau, aa);
    for (int nb = 0; nb < numn_(aa); ++nb) {
      const Real na = mcw_over_ww * gflx_(aa, nb) * arcw_(aa, nb);
      const Real ab = AngularWeight(indn_, aa, nb, blo, bhi);
      g1p += (na > 0) * ab * na;
      gs += (1.0 - ab) * na;
    }
  }

  return g1p;
}

} // namespace Jacobi

#endif // RADIATION_TRANSPORT_ALGORITHMS_JACOBI_HPP_
