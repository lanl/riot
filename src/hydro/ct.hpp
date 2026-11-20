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
// Geometry helpers for the constrained-transport kernels (ct.cpp) and resistivity
// (resistivity.cpp). Directions d, n, p, q are 0-based; for an edge or face along n,
// p = (n+1)%3 and q = (n+2)%3 are the transverse directions.
//
// The discrete curl C of UpdateFaceField maps edge EMFs to faces by Stokes. Its
// adjoint, the edge current J = V_e^-1 C^T V_f B, is the circulation of B around the
// dual loop of an edge (through the centers of the cells sharing it) divided by the dual
// area, with V_f and V_e the dual volumes of faces and edges (the share of the adjacent
// cell volumes). Then curl(eta curl) = C eta J is symmetric in the V_f-weighted inner
// product on faces, in any orthogonal geometry.

#ifndef HYDRO_CT_HPP_
#define HYDRO_CT_HPP_

#include <coordinates/coordinates.hpp>
#include <kokkos_abstraction.hpp>
#include <mesh/domain.hpp>

namespace Hydro {
namespace CT {
using parthenon::Real;
using TE = parthenon::TopologicalElement;

KOKKOS_INLINE_FUNCTION constexpr TE FaceTE(const int d) {
  return (d == 0) ? TE::F1 : (d == 1 ? TE::F2 : TE::F3);
}
KOKKOS_INLINE_FUNCTION constexpr TE EdgeTE(const int d) {
  return (d == 0) ? TE::E1 : (d == 1 ? TE::E2 : TE::E3);
}
constexpr parthenon::CoordinateDirection Dir(const int d) {
  return static_cast<parthenon::CoordinateDirection>(d + 1);
}

//! Edge length, face area or cell volume of element el at cell (k, j, i), shifted by o
//! cells along direction s (no shift for s < 0)
template <TE el, int s = -1, int o = 1, typename Coords_t>
KOKKOS_FORCEINLINE_FUNCTION Real Measure(const Coords_t &coords, const int k, const int j,
                                         const int i) {
  return coords.template Volume<el>(k + o * (s == 2), j + o * (s == 1), i + o * (s == 0));
}

//! Physical volume of cell (k, j, i). Ghost cells across the cylindrical axis (r < 0)
//! are not part of the domain and get zero.
template <typename Coords_t>
KOKKOS_FORCEINLINE_FUNCTION Real CellMeasure(const Coords_t &coords, const int k,
                                             const int j, const int i) {
  const Real vol = Measure<TE::CC>(coords, k, j, i);
  if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
    return (coords.template Xf<parthenon::X1DIR>(i + 1) > 0.0) ? vol : 0.0;
  } else {
    return vol;
  }
}

//! Dual length of the F_d face of cell (k, j, i): the face's dual volume (half of each
//! adjacent cell, or the whole cell if d is collapsed) over its area. Zero on faces of
//! zero area (the cylindrical axis), whose field is never used.
template <int d, int NDIM, typename Coords_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceDualLength(const Coords_t &coords, const int k,
                                                const int j, const int i) {
  const Real area = Measure<FaceTE(d)>(coords, k, j, i);
  if (area <= 0.0) return 0.0;
  Real vol = CellMeasure(coords, k, j, i);
  if constexpr (d < NDIM) {
    vol = 0.5 * (vol + CellMeasure(coords, k - (d == 2), j - (d == 1), i - (d == 0)));
  }
  return vol / area;
}

//! Dual volume of the E_n edge of cell (k, j, i): the mean volume of the cells sharing
//! the edge (one, two or four, depending on how many transverse directions are active)
template <int n, int NDIM, typename Coords_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeDualVolume(const Coords_t &coords, const int k,
                                                const int j, const int i) {
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;
  constexpr bool p_active = (p < NDIM);
  constexpr bool q_active = (q < NDIM);
  // Cell shifted down by a along p and b along q
  auto cell = [&](const int a, const int b) {
    return CellMeasure(coords, k - a * (p == 2) - b * (q == 2),
                       j - a * (p == 1) - b * (q == 1), i - a * (p == 0) - b * (q == 0));
  };
  Real vol = cell(0, 0);
  if constexpr (p_active) vol += cell(1, 0);
  if constexpr (q_active) vol += cell(0, 1);
  if constexpr (p_active && q_active) vol += cell(1, 1);
  return vol / ((1 + p_active) * (1 + q_active));
}

//----------------------------------------------------------------------------------------
//! \brief Current J_n = (curl B)_n on the E_n edge of cell (k, j, i), flat index e, from
//!        the face field var_t,
//!          J_n = L_n / V_e { [h_q B_q]_{e-dp}^{e} - [h_p B_p]_{e-dq}^{e} },
//!        with h the face dual lengths, L_n the edge length and dp, dq the unit offsets.
//!        Collapsed transverse directions contribute no derivative.
template <int n, int NDIM, typename var_t, typename Coords_t, typename View_t,
          typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeCurrent(const Coords_t &coords, const int k,
                                             const int j, const int i, const View_t &pv,
                                             const Idx_t e, const Off_t dp,
                                             const Off_t dq) {
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;
  Real circ = 0.0;
  if constexpr (p < NDIM) {
    circ += FaceDualLength<q, NDIM>(coords, k, j, i) * pv(FaceTE(q), var_t(), e) -
            FaceDualLength<q, NDIM>(coords, k - (p == 2), j - (p == 1), i - (p == 0)) *
                pv(FaceTE(q), var_t(), e - dp);
  }
  if constexpr (q < NDIM) {
    circ -= FaceDualLength<p, NDIM>(coords, k, j, i) * pv(FaceTE(p), var_t(), e) -
            FaceDualLength<p, NDIM>(coords, k - (q == 2), j - (q == 1), i - (q == 0)) *
                pv(FaceTE(p), var_t(), e - dq);
  }
  const Real vol = EdgeDualVolume<n, NDIM>(coords, k, j, i);
  return (vol > 0.0) ? circ * Measure<EdgeTE(n)>(coords, k, j, i) / vol : 0.0;
}

//----------------------------------------------------------------------------------------
//! \brief Circulation of the edge field E around the F_d face f of cell (k, j, i),
//!          [(L E_q)|_{+p} - (L E_q)|_{0} - (L E_p)|_{+q} + (L E_p)|_{0}],
//!        so that (curl E)_d is the circulation over the face area. fp and fq view the
//!        E_p and E_q edge fields, dp and dq are the unit offsets.
template <int d, int NDIM, typename var_t, typename Coords_t, typename View_t,
          typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceCirculation(const Coords_t &coords, const int k,
                                                 const int j, const int i,
                                                 const View_t &fp, const View_t &fq,
                                                 const Idx_t f, const Off_t dp,
                                                 const Off_t dq) {
  constexpr int p = (d + 1) % 3;
  constexpr int q = (d + 2) % 3;
  Real circ = 0.0;
  if constexpr (p < NDIM) {
    circ += Measure<EdgeTE(q), p>(coords, k, j, i) * fq(var_t(), f + dp) -
            Measure<EdgeTE(q)>(coords, k, j, i) * fq(var_t(), f);
  }
  if constexpr (q < NDIM) {
    circ -= Measure<EdgeTE(p), q>(coords, k, j, i) * fp(var_t(), f + dq) -
            Measure<EdgeTE(p)>(coords, k, j, i) * fp(var_t(), f);
  }
  return circ;
}

//----------------------------------------------------------------------------------------
//! \brief Net flux of the face field var_t out of cell c through its two F_d faces
template <int d, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real NetFlux(const Coords_t &coords, const int k, const int j,
                                         const int i, const View_t &pv, const Idx_t c,
                                         const Off_t dd) {
  constexpr TE te = FaceTE(d);
  return Measure<te, d>(coords, k, j, i) * pv(te, var_t(), c + dd) -
         Measure<te>(coords, k, j, i) * pv(te, var_t(), c);
}

//----------------------------------------------------------------------------------------
//! \brief Discrete divergence of the face field var_t in cell c, the net flux through
//!        the cell faces divided by the volume of cell c = (k, j, i); d1..d3 are the unit
//!        offsets.
template <int NDIM, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real Divergence(const Coords_t &coords, const int k,
                                            const int j, const int i, const View_t &pv,
                                            const Idx_t c, const Off_t d1, const Off_t d2,
                                            const Off_t d3) {
  Real flux = NetFlux<0, var_t>(coords, k, j, i, pv, c, d1);
  if constexpr (NDIM > 1) flux += NetFlux<1, var_t>(coords, k, j, i, pv, c, d2);
  if constexpr (NDIM > 2) flux += NetFlux<2, var_t>(coords, k, j, i, pv, c, d3);
  return flux / Measure<TE::CC>(coords, k, j, i);
}

} // namespace CT
} // namespace Hydro

#endif // HYDRO_CT_HPP_
