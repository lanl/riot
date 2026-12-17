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
// Discrete operators on the staggered mesh, used by the constrained-transport kernels
// (hydro/ct.cpp) and resistivity (generalized_ohm/). Directions d, n, p, q are 0-based;
// for an edge or face along n, p = (n+1)%3 and q = (n+2)%3 are the transverse directions.
// The unit offsets dp, dq, ... come from IndexSpace::GetDelta and are zero along
// collapsed directions, so differences along those directions vanish without any
// dimensionality branching. The same offsets shift the cell indices used for the
// geometry.
//
// Curl maps edge EMFs to faces by Stokes. Its adjoint, DualCurl, is
// J = V_e^-1 C^T V_f B, the circulation of B around the dual face of an edge (the loop
// through the centers of the cells sharing it) divided by the dual face area, where V_f
// and V_e are the control volumes of faces and edges (their share of the adjacent cell
// volumes). Then curl(eta curl) = C eta J is symmetric in the V_f-weighted inner
// product on faces, in any orthogonal geometry.

#ifndef RIOT_UTILS_DISCRETE_OPERATORS_HPP_
#define RIOT_UTILS_DISCRETE_OPERATORS_HPP_

#include <basic_types.hpp>
#include <coordinates/coordinates.hpp>
#include <kokkos_abstraction.hpp>
#include <loop_abstraction/types.hpp>
#include <mesh/domain.hpp>

namespace RiotUtils {
namespace DiscreteOperators {
using parthenon::Real;
using TE = parthenon::TopologicalElement;
using Index3 = parthenon::loop_abstraction::Index3;

KOKKOS_INLINE_FUNCTION constexpr TE FaceTE(const int d) {
  return parthenon::GetTopologicalElementInDir(parthenon::TopologicalType::Face, d);
}
KOKKOS_INLINE_FUNCTION constexpr TE EdgeTE(const int d) {
  return parthenon::GetTopologicalElementInDir(parthenon::TopologicalType::Edge, d);
}
constexpr parthenon::CoordinateDirection Dir(const int d) {
  return static_cast<parthenon::CoordinateDirection>(d + 1);
}

//! (k, j, i) components of a unit offset
KOKKOS_FORCEINLINE_FUNCTION Index3
KJI(const parthenon::loop_abstraction::MemoryOffset &o) {
  return {o.dk, o.dj, o.di};
}
KOKKOS_FORCEINLINE_FUNCTION Index3 KJI(const Index3 &o) { return o; }

//! Edge length, face area or cell volume of element el of cell c. The elements of ghost
//! cells across the cylindrical axis (r < 0) are not part of the domain and get zero.
template <TE el, typename Coords_t>
KOKKOS_FORCEINLINE_FUNCTION Real Measure(const Coords_t &coords, const Index3 &c) {
  const Real vol = coords.template Volume<el>(c.k, c.j, c.i);
  if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
    return (coords.template Xf<parthenon::X1DIR>(c.i + 1) > 0.0) ? vol : 0.0;
  } else {
    return vol;
  }
}

//! Dual length h_d = V_f / A_d of the F_d face of cell c, with V_f the face control
//! volume (half of each adjacent cell, or the whole cell if d is collapsed) and dd the
//! unit offset along d. This is the length that makes Curl and DualCurl adjoint. It is
//! not coords.Dxc, which is a coordinate difference (dphi along phi) and, along r, the
//! distance between the cell centroids rather than dr. Zero on faces of zero area (the
//! cylindrical axis), whose field is never used.
template <int d, typename Coords_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real FaceDualLength(const Coords_t &coords, const Index3 &c,
                                                const Off_t dd) {
  const Real area = Measure<FaceTE(d)>(coords, c);
  if (area <= 0.0) return 0.0;
  const Real vol =
      0.5 * (Measure<TE::CC>(coords, c) + Measure<TE::CC>(coords, c - KJI(dd)));
  return vol / area;
}

//! Control volume V_e of an edge of cell c, with transverse unit offsets dp and dq: the
//! mean volume of the four cells sharing it (fewer distinct ones along collapsed
//! directions)
template <typename Coords_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeControlVolume(const Coords_t &coords,
                                                   const Index3 &c, const Off_t dp,
                                                   const Off_t dq) {
  const Index3 op = KJI(dp);
  const Index3 oq = KJI(dq);
  return 0.25 * (Measure<TE::CC>(coords, c) + Measure<TE::CC>(coords, c - op) +
                 Measure<TE::CC>(coords, c - oq) + Measure<TE::CC>(coords, c - op - oq));
}

//----------------------------------------------------------------------------------------
//! \brief Cell-centred value of component d of the face field var_t in cell c, with ci
//!        its index into pv and dd the unit offset along d, interpolated linearly from
//!        the two F_d faces to the cell centroid (the midpoint except, e.g., for the
//!        radial direction of curvilinear coordinates). Components in collapsed
//!        directions are uniform across the cell and copied. This assumes an orthogonal
//!        grid, where the normal face field of direction d is the d component of B; a
//!        non-orthogonal (e.g. patched) mesh would need the face fluxes mapped through
//!        the metric. This is the cell field of the total energy (Hydro::FaceToCellB).
template <int d, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real CellFaceComponent(const Coords_t &coords,
                                                   const Index3 &c, const View_t &pv,
                                                   const Idx_t ci, const Off_t dd) {
  constexpr TE te = FaceTE(d);
  // dd is zero along collapsed directions, where both faces are the same and the
  // interpolation returns it exactly
  const Real blo = pv(te, var_t(), ci);
  const Real bhi = pv(te, var_t(), ci + dd);
  if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
    return 0.5 * (blo + bhi);
  } else {
    constexpr auto dir = Dir(d);
    const int n = (d == 0) ? c.i : ((d == 1) ? c.j : c.k);
    const Real xlo = coords.template Xf<dir>(n);
    const Real xhi = coords.template Xf<dir>(n + 1);
    const Real xc = coords.template Xc<dir>(n);
    return blo + (xc - xlo) / (xhi - xlo) * (bhi - blo);
  }
}

//----------------------------------------------------------------------------------------
//! \brief Dual curl (curl B)_n on the E_n edge e of cell c, from the face field var_t,
//!          L_n / V_e { [h_q B_q]_{e-dp}^{e} - [h_p B_p]_{e-dq}^{e} },
//!        with h the face dual lengths, L_n the edge length and dp, dq the unit offsets.
template <int n, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real DualCurl(const Coords_t &coords, const Index3 &c,
                                          const View_t &pv, const Idx_t e, const Off_t dp,
                                          const Off_t dq) {
  constexpr int p = (n + 1) % 3;
  constexpr int q = (n + 2) % 3;
  const Real circ_p =
      FaceDualLength<q>(coords, c, dq) * pv(FaceTE(q), var_t(), e) -
      FaceDualLength<q>(coords, c - KJI(dp), dq) * pv(FaceTE(q), var_t(), e - dp);
  const Real circ_q =
      FaceDualLength<p>(coords, c, dp) * pv(FaceTE(p), var_t(), e) -
      FaceDualLength<p>(coords, c - KJI(dq), dp) * pv(FaceTE(p), var_t(), e - dq);
  const Real vol = EdgeControlVolume(coords, c, dp, dq);
  return (vol > 0.0) ? (circ_p - circ_q) * Measure<EdgeTE(n)>(coords, c) / vol : 0.0;
}

//----------------------------------------------------------------------------------------
//! \brief Curl (curl E)_d on the F_d face f of cell c, the circulation of the edge field
//!        E around the face over its area,
//!          [(L E_q)|_{+p} - (L E_q)|_{0} - (L E_p)|_{+q} + (L E_p)|_{0}] / A_d.
//!        fv views the edge field (the all-direction edge fluxes of the face field
//!        var_t), and dp and dq are the unit offsets. Zero on faces of zero area (the
//!        cylindrical axis).
template <int d, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real Curl(const Coords_t &coords, const Index3 &c,
                                      const View_t &fv, const Idx_t f, const Off_t dp,
                                      const Off_t dq) {
  constexpr TE ep = EdgeTE((d + 1) % 3);
  constexpr TE eq = EdgeTE((d + 2) % 3);
  const Real area = Measure<FaceTE(d)>(coords, c);
  if (area <= 0.0) return 0.0;
  const Real circ_p = Measure<eq>(coords, c + KJI(dp)) * fv(eq, var_t(), f + dp) -
                      Measure<eq>(coords, c) * fv(eq, var_t(), f);
  const Real circ_q = Measure<ep>(coords, c + KJI(dq)) * fv(ep, var_t(), f + dq) -
                      Measure<ep>(coords, c) * fv(ep, var_t(), f);
  return (circ_p - circ_q) / area;
}

//----------------------------------------------------------------------------------------
//! \brief Net flux of var_t out of cell c through its two F_d faces, with ci the cell's
//!        index into pv. pv views either the face field var_t or, for a cell variable,
//!        its all-direction fluxes.
template <int d, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real NetFlux(const Coords_t &coords, const Index3 &c,
                                         const View_t &pv, const Idx_t ci,
                                         const Off_t dd) {
  constexpr TE te = FaceTE(d);
  return Measure<te>(coords, c + KJI(dd)) * pv(te, var_t(), ci + dd) -
         Measure<te>(coords, c) * pv(te, var_t(), ci);
}

//----------------------------------------------------------------------------------------
//! \brief Discrete divergence of var_t in cell c (see NetFlux), the net flux through the
//!        cell faces divided by the cell volume; d1..d3 are the unit offsets.
template <typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real Divergence(const Coords_t &coords, const Index3 &c,
                                            const View_t &pv, const Idx_t ci,
                                            const Off_t d1, const Off_t d2,
                                            const Off_t d3) {
  const Real flux = NetFlux<0, var_t>(coords, c, pv, ci, d1) +
                    NetFlux<1, var_t>(coords, c, pv, ci, d2) +
                    NetFlux<2, var_t>(coords, c, pv, ci, d3);
  return flux / Measure<TE::CC>(coords, c);
}

//----------------------------------------------------------------------------------------
//! \brief (grad div var_t)_d on the F_d face f of cell c, the difference of the
//!        divergences of the cells on either side over the dual length; dd is the unit
//!        offset along d. Zero on faces of zero area.
template <int d, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real GradDiv(const Coords_t &coords, const Index3 &c,
                                         const View_t &pv, const Idx_t f, const Off_t d1,
                                         const Off_t d2, const Off_t d3, const Off_t dd) {
  const Real h = FaceDualLength<d>(coords, c, dd);
  if (h <= 0.0) return 0.0;
  const Real div_hi = Divergence<var_t>(coords, c, pv, f, d1, d2, d3);
  const Real div_lo = Divergence<var_t>(coords, c - KJI(dd), pv, f - dd, d1, d2, d3);
  return (div_hi - div_lo) / h;
}

//----------------------------------------------------------------------------------------
// Cell-centred operators of the anisotropic transport of the generalized Ohm's law. G is
// the cell gradient of a cell field and P the cell current of a face field; their
// adjoints in the volume-weighted inner products, G^T to the faces and P^T to the edges,
// make the operators of a positive semi-definite cell tensor W, G^T W G and P^T W P,
// symmetric and positive semi-definite.

//! Index of the component (a, b) of a symmetric tensor stored as (xx, yy, zz, yz, zx, xy)
KOKKOS_FORCEINLINE_FUNCTION constexpr int Voigt(const int a, const int b) {
  return (a == b) ? a : 6 - a - b;
}

//! \brief (G v)_d, component d of the gradient of the cell field v (called as v(ci)) in
//!        cell c, the mean of the one-sided differences across its two F_d faces over
//!        the distances between the cell centers; dd is the unit offset along d, and the
//!        component vanishes along collapsed directions
template <int d, typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real CellGradient(const Coords_t &coords, const Index3 &c,
                                              const View_t &v, const Idx_t ci,
                                              const Off_t dd) {
  constexpr auto dir = Dir(d);
  const Index3 ch = c + KJI(dd);
  const Real vc = v(ci);
  return 0.5 * ((v(ci + dd) - vc) / coords.template Dxc<dir>(ch.k, ch.j, ch.i) +
                (vc - v(ci - dd)) / coords.template Dxc<dir>(c.k, c.j, c.i));
}

//! \brief G^T on the F_d face of cell c, the flux (V_L w_L + V_R w_R) / (2 A_d dx_d) of
//!        component d of a cell vector field, w_R in R = c and w_L in L, the cell at
//!        offset -dd, with dx_d the distance between their centers. Minus its divergence
//!        is the adjoint of CellGradient. Zero on faces of zero area.
template <int d, typename Coords_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real CellGradientAdjoint(const Coords_t &coords,
                                                     const Index3 &c, const Real w_r,
                                                     const Real w_l, const Off_t dd) {
  const Real area = Measure<FaceTE(d)>(coords, c);
  const Real sum =
      Measure<TE::CC>(coords, c) * w_r + Measure<TE::CC>(coords, c - KJI(dd)) * w_l;
  return (area > 0.0) ? 0.5 * sum / (area * coords.template Dxc<Dir(d)>(c.k, c.j, c.i))
                      : 0.0;
}

//! \brief (P B)_n, the cell current J_n of cell c, a quarter of the sum of the dual curl
//!        of the face field var_t over its four E_n edges at offsets 0, dp, dq and
//!        dp + dq (the same edge along collapsed directions)
template <int n, typename var_t, typename Coords_t, typename View_t, typename Idx_t,
          typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real CellCurrent(const Coords_t &coords, const Index3 &c,
                                             const View_t &pv, const Idx_t ci,
                                             const Off_t dp, const Off_t dq) {
  const Index3 op = KJI(dp);
  const Index3 oq = KJI(dq);
  return 0.25 * (DualCurl<n, var_t>(coords, c, pv, ci, dp, dq) +
                 DualCurl<n, var_t>(coords, c + op, pv, ci + dp, dp, dq) +
                 DualCurl<n, var_t>(coords, c + oq, pv, ci + dq, dp, dq) +
                 DualCurl<n, var_t>(coords, c + op + oq, pv, ci + dp + dq, dp, dq));
}

//! \brief P^T on the E_n edge e of cell c, the mean of the cell field u (called as u(ci))
//!        over the four cells sharing the edge, weighted by their volumes, sum_c V_c u_c
//!        / (4 V_e); dp and dq are the transverse unit offsets. Zero on edges of no
//!        control volume.
template <typename Coords_t, typename View_t, typename Idx_t, typename Off_t>
KOKKOS_FORCEINLINE_FUNCTION Real EdgeCellMean(const Coords_t &coords, const Index3 &c,
                                              const View_t &u, const Idx_t e,
                                              const Off_t dp, const Off_t dq) {
  const Index3 op = KJI(dp);
  const Index3 oq = KJI(dq);
  const Real vol = EdgeControlVolume(coords, c, dp, dq);
  const Real sum = Measure<TE::CC>(coords, c) * u(e) +
                   Measure<TE::CC>(coords, c - op) * u(e - dp) +
                   Measure<TE::CC>(coords, c - oq) * u(e - dq) +
                   Measure<TE::CC>(coords, c - op - oq) * u(e - dp - dq);
  return (vol > 0.0) ? 0.25 * sum / vol : 0.0;
}

} // namespace DiscreteOperators
} // namespace RiotUtils

#endif // RIOT_UTILS_DISCRETE_OPERATORS_HPP_
