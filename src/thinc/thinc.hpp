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
// THINC References:
//   Xiao et al. (2005), IJNMF, 48, 1023
//   Ii et al. (2012), JCP, 231, 2328
#ifndef THINC_THINC_HPP_
#define THINC_THINC_HPP_

#include "reconstruction/reconstruction.hpp"
#include "riot_limits.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <basic_types.hpp>
#include <cmath>
#include <coordinates/coordinates.hpp>
#include <memory>
#include <parthenon/package.hpp>

namespace THINC {
using parthenon::Real;

//----------------------------------------------------------------------------------------
//! \fn  std::shared_ptr<parthenon::StateDescriptor> THINC::Initialize
//! \brief
std::shared_ptr<parthenon::StateDescriptor> Initialize(parthenon::ParameterInput *pin);

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus THINC::CalculateStates
//! \brief Reconstruct the interface profile of every mixed cell once per stage.
TaskStatus CalculateStates(MeshData<Real> *md);

//----------------------------------------------------------------------------------------
//! \typedef  THINC::Point
//! \brief Components along the active coordinate directions; inactive ones stay zero.
using Point = std::array<Real, 3>;

//----------------------------------------------------------------------------------------
//! \fn  Real THINC::NeighborDelta
//! \brief A slope bound from the two directional neighbors, also respecting the
//!        material/complement enrichment bound. No new directional extrema are sharpened.
KOKKOS_INLINE_FUNCTION Real NeighborDelta(Real a, Real left, Real right, int side) {
  const Real dl = a - left, dr = right - a;
  if (dl * dr <= 0) return 0;
  const Real room = std::min(a, 1 - a);
  const Real jump = side < 0 ? dl : dr;
  return side * std::copysign(std::min(room, std::abs(jump)), dl);
}

//----------------------------------------------------------------------------------------
//! \fn  void THINC::ProjectStencilFace
//! \brief A multidimensional interface may turn inside a coordinate-direction stencil.
//!         Project its faces onto surrounding-cell bounds without assuming a 1D slope.
//!         A common multiplier keeps the face fractions summing to one, and absent
//!         materials stay absent.
//!         The face sum is piecewise linear and nonincreasing in the multiplier, with
//!         breakpoints where a material reaches a bound, so its zero is found exactly
//!         on the bracketing segment.
template <std::size_t N>
KOKKOS_INLINE_FUNCTION void
ProjectStencilFace(int count, const std::array<Real, N> &alpha,
                   const std::array<Real, N> &minimum, const std::array<Real, N> &maximum,
                   std::array<Real, N> &face) {
  Real lower[N], upper[N], knots[2 * N];
  int nknots = 0;
  auto Insert = [&](Real knot) { // insertion sort of the breakpoints
    int k = nknots++;
    for (; k > 0 && knots[k - 1] > knot; --k)
      knots[k] = knots[k - 1];
    knots[k] = knot;
  };
  for (int m = 0; m < count; ++m) {
    const Real room = std::min(alpha[m], 1 - alpha[m]);
    lower[m] = std::max(-room, minimum[m] - alpha[m]);
    upper[m] = std::min(room, maximum[m] - alpha[m]);
    Insert(face[m] - alpha[m] - upper[m]);
    Insert(face[m] - alpha[m] - lower[m]);
  }
  auto Shift = [&](int m, Real lambda) {
    return std::max(lower[m], std::min(upper[m], face[m] - alpha[m] - lambda));
  };
  auto Sum = [&](Real lambda) {
    Real sum = 0;
    for (int m = 0; m < count; ++m)
      sum += Shift(m, lambda);
    return sum;
  };
  // Sum(knots[0]) >= 0 >= Sum(knots[nknots - 1])
  Real lambda = knots[0], sum = Sum(lambda);
  for (int k = 1; k < nknots && sum > 0; ++k) {
    const Real next = Sum(knots[k]);
    lambda = next > 0 ? knots[k]
                      : knots[k - 1] + sum * (knots[k] - knots[k - 1]) / (sum - next);
    sum = next;
  }
  for (int m = 0; m < count; ++m)
    face[m] = alpha[m] + Shift(m, lambda);
}

//----------------------------------------------------------------------------------------
//! \fn  bool THINC::MixedCell
//! \brief More than one material (or phase) is present; pure cells keep ordinary hydro.
template <typename Pack, typename BaseRange, typename Index>
KOKKOS_INLINE_FUNCTION bool MixedCell(const Pack &v, const BaseRange &base, int count,
                                      Index idx) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  int active = 0;
  for (int m = 0; m < count; ++m) {
    auto pm = RiotLoop::make_sparse_pack_view(base, v, m);
    active += pm(ccmat::volume_fraction(), idx) > 0;
  }
  return active > 1;
}

//----------------------------------------------------------------------------------------
//! \struct  THINC::MaterialState
//! \brief
struct MaterialState {
  Real density, internal_energy, bulk_modulus, electron_internal_energy;
};

//----------------------------------------------------------------------------------------
//! \struct  THINC::MaterialFaces
//! \brief
struct MaterialFaces {
  MaterialState minus, plus;
};

//----------------------------------------------------------------------------------------
//! \fn  void THINC::ReconstructIntrinsic
//! \brief Limited linear face values of one intrinsic quantity, weighted by the face
//!        volume fractions.
KOKKOS_INLINE_FUNCTION void ReconstructIntrinsic(Real left, Real center, Real right,
                                                 Real alpha_minus, Real alpha_plus,
                                                 Real &minus, Real &plus) {
  const Real dq = RiotReconstruction::PiecewiseLinearSlope(
      left, center, right, RiotReconstruction::MATERIAL_SLOPE_LIMIT);
  minus = alpha_minus * (center - dq);
  plus = alpha_plus * (center + dq);
}

//----------------------------------------------------------------------------------------
//! \fn  MaterialFaces THINC::ReconstructMaterial
//! \brief Pass the center state as both neighbors on unsupported material stencils.
//!        Each intrinsic quantity is limited separately, and each face state is weighted
//!        by the face volume fraction.
KOKKOS_INLINE_FUNCTION MaterialFaces ReconstructMaterial(const MaterialState &left,
                                                         const MaterialState &center,
                                                         const MaterialState &right,
                                                         Real alpha_minus,
                                                         Real alpha_plus) {
  MaterialFaces f;
  ReconstructIntrinsic(left.density, center.density, right.density, alpha_minus,
                       alpha_plus, f.minus.density, f.plus.density);
  ReconstructIntrinsic(left.internal_energy, center.internal_energy,
                       right.internal_energy, alpha_minus, alpha_plus,
                       f.minus.internal_energy, f.plus.internal_energy);
  ReconstructIntrinsic(left.bulk_modulus, center.bulk_modulus, right.bulk_modulus,
                       alpha_minus, alpha_plus, f.minus.bulk_modulus,
                       f.plus.bulk_modulus);
  ReconstructIntrinsic(left.electron_internal_energy, center.electron_internal_energy,
                       right.electron_internal_energy, alpha_minus, alpha_plus,
                       f.minus.electron_internal_energy, f.plus.electron_internal_energy);
  return f;
}

// Four-point Gauss-Legendre rule on the unit cell [-1/2, 1/2].
constexpr int NGAUSS = 4;
KOKKOS_INLINE_FUNCTION constexpr Real GaussPoint(int q) {
  constexpr Real x[NGAUSS] = {-.4305681557970263, -.1699905217924281, .1699905217924281,
                              .4305681557970263};
  return x[q];
}
KOKKOS_INLINE_FUNCTION constexpr Real GaussWeight(int q) {
  constexpr Real w[NGAUSS] = {.1739274225687269, .3260725774312731, .3260725774312731,
                              .1739274225687269};
  return w[q];
}

//----------------------------------------------------------------------------------------
//! \fn  std::array<Real, NGAUSS> THINC::RadialWeights
//! \brief Volume weights at the x1 Gauss points of cell i, normalized to unit mean.
template <typename Coords>
KOKKOS_INLINE_FUNCTION std::array<Real, NGAUSS> RadialWeights(const Coords &coords,
                                                              int i) {
  std::array<Real, NGAUSS> radial;
  for (int q = 0; q < NGAUSS; ++q)
    radial[q] = 1;
  if constexpr (!parthenon::IsCoord<parthenon::UniformCartesian>()) {
    constexpr int power = parthenon::IsCoord<parthenon::UniformSpherical>() ? 2 : 1;
    const Real dr = coords.template Dxf<parthenon::X1DIR>(i);
    const Real r0 = coords.template Xf<parthenon::X1DIR>(i) + .5 * dr;
    Real mean = 0;
    for (int q = 0; q < NGAUSS; ++q) {
      const Real r = std::abs(r0 + GaussPoint(q) * dr);
      radial[q] = power == 2 ? r * r : r;
      mean += GaussWeight(q) * radial[q];
    }
    for (int q = 0; q < NGAUSS; ++q)
      radial[q] /= mean;
  }
  return radial;
}

//----------------------------------------------------------------------------------------
//! \fn  Point THINC::YoungsGradient
//! \brief Transversely averaged (Youngs) gradients damp cell-scale orientation noise
//!        without smoothing the transported material fractions.
template <typename Field, typename Delta>
KOKKOS_INLINE_FUNCTION Point YoungsGradient(const Field &A, int ndim, Delta dx, Delta dy,
                                            Delta dz) {
  Point gradient{};
  if (ndim == 1) {
    gradient[0] = 0.5 * (A(dx) - A(-dx));
  } else if (ndim == 2) {
    gradient[0] = 0.125 * (A(dx - dy) + 2 * A(dx) + A(dx + dy) - A(-dx - dy) -
                           2 * A(-dx) - A(-dx + dy));
    gradient[1] = 0.125 * (A(dy - dx) + 2 * A(dy) + A(dy + dx) - A(-dy - dx) -
                           2 * A(-dy) - A(-dy + dx));
  } else {
    const Delta axes[3] = {dx, dy, dz};
    for (int d = 0; d < 3; ++d) {
      const Delta a1 = axes[(d + 1) % 3], a2 = axes[(d + 2) % 3];
      Real sum = 0;
      for (int o2 = -1; o2 <= 1; ++o2)
        for (int o1 = -1; o1 <= 1; ++o1) {
          const auto t = o1 * a1 + o2 * a2;
          sum +=
              (2 - std::abs(o1)) * (2 - std::abs(o2)) * (A(axes[d] + t) - A(t - axes[d]));
        }
      gradient[d] = sum / 32;
    }
  }
  return gradient;
}

//----------------------------------------------------------------------------------------
//! \fn  Real THINC::ProfileFraction
//! \brief Continuous THINC-type partition. Each conditional material profile is a
//!        hyperbolic tangent with one offset fixed by its cell average. The residual
//!        belongs to the remaining materials pointwise, so the fractions sum to one.
KOKKOS_INLINE_FUNCTION Real ProfileFraction(Real z) {
  const Real e = std::exp(-2 * std::abs(z));
  return z >= 0 ? 1 / (1 + e) : e / (1 + e);
}

//----------------------------------------------------------------------------------------
//! \fn  void THINC::ReconstructProfile
//! \brief Face averages of the profile, faces[m][2 * axis + (0 minus, 1 plus)].
template <std::size_t N>
KOKKOS_INLINE_FUNCTION void
ReconstructProfile(int ndim, int count, const std::array<Real, N> &alpha,
                   const std::array<Point, N> &gradient, const std::array<int, N> &ids,
                   const std::array<Real, NGAUSS> &radial, Real beta,
                   std::array<std::array<Real, 6>, N> &faces) {
  // Tensor Gauss rules with NGAUSS^ndim cell points and NGAUSS^(ndim-1) face points.
  // Base-NGAUSS digit d of a cell point index selects its coordinate along direction d;
  // face points enumerate the transverse directions in increasing order.
  constexpr int kMaxFacePoints = NGAUSS * NGAUSS,
                kMaxCellPoints = NGAUSS * kMaxFacePoints;
  int face_points = 1;
  for (int d = 1; d < ndim; ++d)
    face_points *= NGAUSS;
  const int cell_points = NGAUSS * face_points;
  auto Dot = [&](const Point &a, const Point &b) {
    Real sum = 0;
    for (int d = 0; d < ndim; ++d)
      sum += a[d] * b[d];
    return sum;
  };
  auto CellPoint = [&](const Point &n, int q, Real &weight) {
    Real projection = 0;
    weight = GaussWeight(q % NGAUSS) * radial[q % NGAUSS];
    for (int d = 0; d < ndim; ++d, q /= NGAUSS) {
      projection += n[d] * GaussPoint(q % NGAUSS);
      if (d > 0) weight *= GaussWeight(q % NGAUSS);
    }
    return projection;
  };
  auto FaceProjection = [&](const Point &n, int axis, int f) {
    Real projection = 0;
    for (int d = 0; d < ndim; ++d) {
      if (d == axis) continue;
      projection += n[d] * GaussPoint(f % NGAUSS);
      f /= NGAUSS;
    }
    return projection;
  };
  // x1 faces lie at fixed radius; other faces are averaged across radius.
  Real face_weight[3][kMaxFacePoints];
  for (int axis = 0; axis < ndim; ++axis)
    for (int f = 0; f < face_points; ++f) {
      face_weight[axis][f] = 1;
      for (int d = 0, r = f; d < ndim; ++d) {
        if (d == axis) continue;
        face_weight[axis][f] *=
            GaussWeight(r % NGAUSS) * (d == 0 ? radial[r % NGAUSS] : 1);
        r /= NGAUSS;
      }
    }
  int order[N], active = 0;
  for (int m = 0; m < count; ++m) {
    for (int c = 0; c < 2 * ndim; ++c)
      faces[m][c] = 0;
    if (alpha[m] > 0) order[active++] = m;
  }
  // Deterministic material ordering and conditional normals for the nested profile.
  for (int i = 1; i < active; ++i) {
    const int m = order[i];
    const Real score = Dot(gradient[m], gradient[m]);
    int j = i;
    while (j > 0) {
      const int p = order[j - 1];
      const Real old = Dot(gradient[p], gradient[p]);
      if (old > score || (old == score && ids[p] < ids[m])) break;
      order[j] = p;
      --j;
    }
    order[j] = m;
  }
  Real remainder[kMaxCellPoints], face_minus[3][kMaxFacePoints],
      face_plus[3][kMaxFacePoints];
  for (int q = 0; q < cell_points; ++q)
    remainder[q] = 1;
  for (int axis = 0; axis < ndim; ++axis)
    for (int f = 0; f < face_points; ++f)
      face_minus[axis][f] = face_plus[axis][f] = 1;
  Real remaining = 0;
  Point remaining_gradient{};
  for (int m = 0; m < count; ++m) {
    remaining += alpha[m];
    for (int d = 0; d < ndim; ++d)
      remaining_gradient[d] += gradient[m][d];
  }
  for (int s = 0; s < active; ++s) {
    const int m = order[s];
    const bool last = s + 1 == active;
    Point n{};
    for (int d = 0; d < ndim; ++d)
      n[d] = remaining * gradient[m][d] - alpha[m] * remaining_gradient[d];
    const Real norm = std::sqrt(Dot(n, n));
    Real width = 0; // |n|_1, the cell width along n
    if (norm > 0) {
      for (int d = 0; d < ndim; ++d) {
        n[d] /= norm;
        width += std::abs(n[d]);
      }
    }
    // Bracket analytically: all quadrature values lie below/above the
    // requested conditional mean at these two offsets. No tuned root bracket.
    Real offset = 0;
    if (!last) {
      Real residual_mass = 0;
      for (int t = s + 1; t < active; ++t)
        residual_mass += alpha[order[t]];
      offset = .5 * (std::log(alpha[m]) - std::log(residual_mass));
      const Real radius = .5 * beta * width;
      Real lo = offset - radius, hi = offset + radius;
      // Solve on the side of the smaller mass. The complement profile H(-z) = 1 - H(z)
      // is evaluated directly, so neither mass is lost to cancellation.
      const bool complement = alpha[m] > residual_mass;
      const Real target = complement ? residual_mass : alpha[m];
      // Safeguarded Newton solves the same monotone volume constraint. The analytic
      // bracket remains authoritative if a Newton step leaves it. Refine to
      // floating-point resolution: stop once a step no longer moves the offset or no
      // value remains strictly inside the bracket, which shrinks every pass.
      bool refine = true;
      while (refine) {
        Real mass = 0, derivative = 0;
        for (int q = 0; q < cell_points; ++q) {
          Real weight;
          const Real z = beta * CellPoint(n, q, weight) + offset;
          const Real h = ProfileFraction(complement ? -z : z);
          weight *= remainder[q];
          mass += weight * h;
          derivative += 2 * weight * h * (1 - h); // magnitude of d(mass)/d(offset)
        }
        if ((mass < target) != complement)
          lo = offset;
        else
          hi = offset;
        Real next =
            derivative > 0
                ? offset + (complement ? mass - target : target - mass) / derivative
                : .5 * (lo + hi);
        if (next != offset && !(next > lo && next < hi)) next = .5 * (lo + hi);
        refine = mass != target && next != offset && next > lo && next < hi;
        if (refine) offset = next;
      }
    }
    for (int q = 0; q < cell_points; ++q) {
      Real weight;
      const Real z = beta * CellPoint(n, q, weight) + offset;
      remainder[q] *= last ? 0 : ProfileFraction(-z);
    }
    for (int axis = 0; axis < ndim; ++axis) {
      const auto &wf = face_weight[axis];
      auto &fm = face_minus[axis], &fp = face_plus[axis];
      for (int f = 0; f < face_points; ++f) {
        const Real normal = n[axis];
        const Real transverse = FaceProjection(n, axis, f);
        const Real zm = beta * (-.5 * normal + transverse) + offset;
        const Real zp = beta * (.5 * normal + transverse) + offset;
        faces[m][2 * axis] += wf[f] * fm[f] * (last ? 1 : ProfileFraction(zm));
        faces[m][2 * axis + 1] += wf[f] * fp[f] * (last ? 1 : ProfileFraction(zp));
        fm[f] *= last ? 0 : ProfileFraction(-zm);
        fp[f] *= last ? 0 : ProfileFraction(-zp);
      }
    }
    remaining -= alpha[m];
    for (int d = 0; d < ndim; ++d)
      remaining_gradient[d] -= gradient[m][d];
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void THINC::ReconstructFractions
//! \brief Replace mixed-cell face states BEFORE the bulk Riemann problem. Geometry and
//!        thermodynamics are deliberately inseparable here: changing alpha only in the
//!        material flux would make its sum inconsistent with momentum and energy fluxes.
//!        ndim is the mesh dimension; dy and dz are unused below it.
template <parthenon::CoordinateDirection DIR, typename Pack, typename StatePack,
          typename BaseRange, typename Range, typename Delta, typename MatScratch,
          typename Fallback>
KOKKOS_INLINE_FUNCTION void
ReconstructFractions(const Pack &v, const StatePack &vth, const BaseRange &base,
                     const Range &range, int b, int ndim, Delta dx, Delta dy, Delta dz,
                     MatScratch &mat_minus, MatScratch &mat_plus,
                     Fallback &fallback_minus, Fallback &fallback_plus) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  constexpr int N = RiotLimits::MAX_MATERIALS;
  constexpr int axis = DIR - 1;
  const int count = v.GetSize(b, ccmat::volume_fraction());
  const Delta axes[3] = {dx, dy, dz};
  // Transverse directions of this sweep (t2 only in 3D)
  const Delta dn = axes[axis], t1 = axes[(axis + 1) % ndim], t2 = axes[(axis + 2) % ndim];
  RiotLoop::inner(range, [&](auto idx) {
    std::array<Real, N> alpha, minus, plus, left, right, minimum, maximum;
    for (int m = 0; m < count; ++m) {
      fallback_minus(m, idx) = mat_minus(ccmat::volume_fraction(), m, idx);
      fallback_plus(m, idx) = mat_plus(ccmat::volume_fraction(), m, idx);
    }
    if (!MixedCell(v, base, count, idx)) return; // retain ordinary hydro in pure cells
    for (int m = 0; m < count; ++m) {
      auto pm = RiotLoop::make_sparse_pack_view(base, v, m);
      alpha[m] = pm(ccmat::volume_fraction(), idx);
      left[m] = pm(ccmat::volume_fraction(), idx - dn);
      right[m] = pm(ccmat::volume_fraction(), idx + dn);
      auto A = [&](auto offset) { return pm(ccmat::volume_fraction(), idx + offset); };
      minimum[m] = std::min(alpha[m], std::min(left[m], right[m]));
      maximum[m] = std::max(alpha[m], std::max(left[m], right[m]));
      if (ndim > 1) {
        for (int ok = -(ndim > 2); ok <= (ndim > 2); ++ok)
          for (int oj = -1; oj <= 1; ++oj)
            for (int oi = -1; oi <= 1; ++oi) {
              const Real value = A(oi * dx + oj * dy + ok * dz);
              minimum[m] = std::min(minimum[m], value);
              maximum[m] = std::max(maximum[m], value);
            }
        // Avoid sharpening a turning face-normal profile with a single plane.
        // Test the same transverse averages used by the Youngs normal, rather
        // than an individual row through a curved interface.
        auto Plane = [&](auto shift) {
          Real sum = 0;
          for (int o2 = -(ndim > 2); o2 <= (ndim > 2); ++o2)
            for (int o1 = -1; o1 <= 1; ++o1)
              sum += (2 - std::abs(o1)) * (ndim > 2 ? 2 - std::abs(o2) : 1) *
                     A(shift + o1 * t1 + o2 * t2);
          return sum / (ndim > 2 ? 16 : 4);
        };
        const Real center = Plane(0 * dn);
        const Real before = Plane(-dn);
        const Real after = Plane(dn);
        if ((center - before) * (after - center) <= 0) {
          minimum[m] = alpha[m];
          maximum[m] = alpha[m];
        }
      }
    }
    // Project once onto the per-material bounds, keeping the sum at one. Applying
    // the common-factor enrichment limiter first lets a trace material flatten
    // all the other materials, even when their geometric faces are admissible.
    for (int m = 0; m < count; ++m) {
      auto pm = RiotLoop::make_sparse_pack_view(base, vth, m);
      minus[m] = pm(ccmat::thinc_states(2 * axis), idx);
      plus[m] = pm(ccmat::thinc_states(2 * axis + 1), idx);
    }
    if (ndim > 1) {
      ProjectStencilFace(count, alpha, minimum, maximum, minus);
      ProjectStencilFace(count, alpha, minimum, maximum, plus);
    } else {
      for (int side = -1; side <= 1; side += 2) {
        for (int m = 0; m < count; ++m) {
          const Real bound = NeighborDelta(alpha[m], left[m], right[m], side);
          minimum[m] = alpha[m] + std::min(0.0, bound);
          maximum[m] = alpha[m] + std::max(0.0, bound);
        }
        ProjectStencilFace(count, alpha, minimum, maximum, side < 0 ? minus : plus);
      }
    }

    for (int m = 0; m < count; ++m) {
      mat_minus(ccmat::volume_fraction(), m, idx) = minus[m];
      mat_plus(ccmat::volume_fraction(), m, idx) = plus[m];
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn  void THINC::SelectFaceProfiles
//! \brief Face-local boundary variation selection. A single choice for the complete
//!        material vector keeps both face states summing to one. Each face owns exactly
//!        one minus and one plus scratch entry, so adjacent faces do not race on writes.
//!        This minimizes the compositional jump presented to the Riemann solver.
template <typename Range, typename Delta, typename Mat, typename Fallback>
KOKKOS_INLINE_FUNCTION void
SelectFaceProfiles(const Range &faces, Delta dn, int count, Mat &minus, Mat &plus,
                   const Fallback &fallback_minus, const Fallback &fallback_plus) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  RiotLoop::inner(faces, [&](auto idx) {
    Real ordinary_jump = 0, profile_jump = 0;
    for (int m = 0; m < count; ++m) {
      ordinary_jump += std::abs(fallback_plus(m, idx - dn) - fallback_minus(m, idx));
      profile_jump += std::abs(plus(ccmat::volume_fraction(), m, idx - dn) -
                               minus(ccmat::volume_fraction(), m, idx));
    }
    if (profile_jump < ordinary_jump) return;
    for (int m = 0; m < count; ++m) {
      plus(ccmat::volume_fraction(), m, idx - dn) = fallback_plus(m, idx - dn);
      minus(ccmat::volume_fraction(), m, idx) = fallback_minus(m, idx);
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn  void THINC::ReconstructMaterialStates
//! \brief
template <typename Pack, typename BaseRange, typename Range, typename Delta,
          typename MatScratch, typename SumScratch>
KOKKOS_INLINE_FUNCTION void
ReconstructMaterialStates(const Pack &v, const BaseRange &base, const Range &range, int b,
                          Delta dn, MatScratch &mat_minus, MatScratch &mat_plus,
                          SumScratch &sum_minus, SumScratch &sum_plus,
                          const bool electrons) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace cm = cell_variables::material_averaged;
  const int count = v.GetSize(b, ccmat::volume_fraction());
  RiotLoop::inner(range, [&](auto idx) {
    if (!MixedCell(v, base, count, idx)) return;
    MaterialState sum_m{0, 0, 0, 0}, sum_p{0, 0, 0, 0};
    auto accumulate = [](MaterialState &sum, const MaterialState &face) {
      sum.density += face.density;
      sum.internal_energy += face.internal_energy;
      sum.bulk_modulus += face.bulk_modulus;
      sum.electron_internal_energy += face.electron_internal_energy;
    };
    for (int m = 0; m < count; ++m) {
      auto pm = RiotLoop::make_sparse_pack_view(base, v, m);
      auto state = [&](auto i) -> MaterialState {
        return {pm(cm::rho(), i), pm(cm::internal_energy(), i), pm(cm::bulk_modulus(), i),
                electrons ? pm(cm::electron_internal_energy(), i) : 0.0};
      };
      const Real alpha = pm(ccmat::volume_fraction(), idx);
      const Real left = pm(ccmat::volume_fraction(), idx - dn);
      const Real right = pm(ccmat::volume_fraction(), idx + dn);
      const MaterialState center = state(idx);
      MaterialState state_left = center, state_right = center;
      if (alpha > 0 && left > 0 && right > 0 && center.density > 0 &&
          pm(ccmat::rho(), idx - dn) > 0 && pm(ccmat::rho(), idx + dn) > 0) {
        state_left = state(idx - dn);
        state_right = state(idx + dn);
      }
      const auto faces = ReconstructMaterial(state_left, center, state_right,
                                             mat_minus(ccmat::volume_fraction(), m, idx),
                                             mat_plus(ccmat::volume_fraction(), m, idx));
      mat_minus(cm::rho(), m, idx) = faces.minus.density;
      mat_plus(cm::rho(), m, idx) = faces.plus.density;
      mat_minus(cm::internal_energy(), m, idx) =
          faces.minus.internal_energy - faces.minus.electron_internal_energy;
      mat_plus(cm::internal_energy(), m, idx) =
          faces.plus.internal_energy - faces.plus.electron_internal_energy;
      accumulate(sum_m, faces.minus);
      accumulate(sum_p, faces.plus);
    }
    auto store = [&](SumScratch &sum, const MaterialState &face) {
      sum(ccbulk::rho(), idx) = face.density;
      sum(ccbulk::internal_energy(), idx) = face.internal_energy;
      sum(ccbulk::bulk_modulus(), idx) = face.bulk_modulus;
      if (electrons) {
        sum(ccbulk::electron_internal_energy(), idx) = face.electron_internal_energy;
      }
    };
    store(sum_minus, sum_m);
    store(sum_plus, sum_p);
  });
}

//----------------------------------------------------------------------------------------
//! \fn  void THINC::ReconstructAdvected
//! \brief Complete the face state of a material-tied advected quantity in mixed cells.
//!       Like specific energy and stress, q is intrinsic to material m and is carried by
//!       that material's THINC mass flux (summed over its phases), so it is never
//!       extrapolated through a cell where the material is absent.
template <typename Pack, typename BaseRange, typename Range, typename Delta, typename Var,
          typename Scratch>
KOKKOS_INLINE_FUNCTION void
ReconstructAdvected(const Pack &v, const BaseRange &base, const Range &range, int b,
                    Delta dn, int m, const Var &q, Scratch &minus, Scratch &plus) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  const int count = v.GetSize(b, ccmat::volume_fraction());
  const int id = v(b, ccmat::volume_fraction(m)).sparse_id;
  RiotLoop::inner(range, [&](auto idx) {
    if (!MixedCell(v, base, count, idx)) return; // preserve ordinary reconstruction
    Real alpha = 0, left = 0, right = 0;         // material fractions, summed over phases
    for (int n = 0; n < count; ++n) {
      if (v(b, ccmat::volume_fraction(n)).sparse_id != id) continue;
      auto other = RiotLoop::make_sparse_pack_view(base, v, n);
      alpha += other(ccmat::volume_fraction(), idx);
      left += other(ccmat::volume_fraction(), idx - dn);
      right += other(ccmat::volume_fraction(), idx + dn);
    }
    const bool supported = alpha > 0 && left > 0 && right > 0;
    const Real center = alpha > 0 ? q(idx) : 0;
    const Real dq = supported ? RiotReconstruction::PiecewiseLinearSlope(
                                    q(idx - dn), center, q(idx + dn),
                                    RiotReconstruction::MATERIAL_SLOPE_LIMIT)
                              : 0;
    minus(idx) = center - dq;
    plus(idx) = center + dq;
  });
}

//----------------------------------------------------------------------------------------
//! \fn  void THINC::ReconstructStrength
//! \brief
template <typename Pack, typename StrengthPack, typename BaseRange, typename Range,
          typename Delta, typename Stress>
KOKKOS_INLINE_FUNCTION void
ReconstructStrength(const Pack &v, const StrengthPack &vstr, const BaseRange &base,
                    const Range &range, int b, Delta dn, int m, int s,
                    Stress &stress_minus, Stress &stress_plus) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  const int count = v.GetSize(b, ccmat::volume_fraction());
  auto material = RiotLoop::make_sparse_pack_view(base, v, m);
  auto strong = RiotLoop::make_sparse_pack_view(base, vstr, s);
  RiotLoop::inner(range, [&](auto idx) {
    if (!MixedCell(v, base, count, idx)) return; // preserve ordinary reconstruction
    const Real alpha = material(ccmat::volume_fraction(), idx);
    const bool supported = alpha > 0 &&
                           material(ccmat::volume_fraction(), idx - dn) > 0 &&
                           material(ccmat::volume_fraction(), idx + dn) > 0;
    auto reconstruct = [&](const auto var) {
      const Real q = alpha > 0 ? strong(var, idx) : 0;
      const Real dq = supported ? RiotReconstruction::PiecewiseLinearSlope(
                                      strong(var, idx - dn), q, strong(var, idx + dn),
                                      RiotReconstruction::MATERIAL_SLOPE_LIMIT)
                                : 0;
      stress_minus(var, s, idx) = q - dq;
      stress_plus(var, s, idx) = q + dq;
    };
    for (int c = 0; c < 5; ++c) {
      reconstruct(cm::deviatoric_stress(c));
    }
    reconstruct(cm::shear_modulus());
  });
}
} // namespace THINC
#endif
