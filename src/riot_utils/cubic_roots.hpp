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
#ifndef RIOT_UTILS_CUBIC_ROOTS_HPP_
#define RIOT_UTILS_CUBIC_ROOTS_HPP_
// This file was made in part with generative AI.

// statshing this here in case I want to resurrect it

        //Real ax = (x - RayTrace::IntegratorBase<VarPack_t>::template xlo<X1DIR>()) / RayTrace::IntegratorBase<VarPack_t>::template dx<X1DIR>();
        //Real ay = (y - RayTrace::IntegratorBase<VarPack_t>::template xlo<X2DIR>()) / RayTrace::IntegratorBase<VarPack_t>::template dx<X2DIR>();
        //Real az = (z - RayTrace::IntegratorBase<VarPack_t>::template xlo<X3DIR>()) / RayTrace::IntegratorBase<VarPack_t>::template dx<X3DIR>();
        //Real bx = vx / RayTrace::IntegratorBase<VarPack_t>::template dx<X1DIR>();
        //Real by = vy / RayTrace::IntegratorBase<VarPack_t>::template dx<X2DIR>();
        //Real bz = vz / RayTrace::IntegratorBase<VarPack_t>::template dx<X3DIR>();
        //const auto &c = data[ilay].A;
        //// 0 A0, 1 Ax, 2 Ay, 3 Az, 4 Axy, 5 Axz, 6 Ayz, 7 Axyz
        //Real p3 = c[7] * bx * by * bz;
        //Real p2 = c[4] * bx * by + c[5] * bx * bz + c[6] * by * bz + c[7] * (ax * by * bz + bx * ay * bz + bx * by + az);
        //Real p1 = c[1] * bx + c[2] * by + c[3] * bz + c[4] * (ax * by + bx * ay) + c[5] * (ax * bz + bx * az) + c[6] * (ay * bz + by * az) + c[7] * (bx * ay * az + ax * by * az + ax * ay * bz);
        //Real p0_base = c[0] + c[1] * ax + c[2] * ay + c[3] * az + c[4] * ax * ay + c[5] * ax * az + c[6] * ay * az + c[7] * ax * ay * az;
        //for (int i = 0; i < rinfo(ilay).contours.GetSize(); i++) {
          //Real p0 = p0_base - rinfo(ilay).contours(i);
          //auto cbr = RiotUtils::CubicRootsInInterval(p3, p2, p1, p0, h);
          //for (int j = 0; j < cbr.count; j++) {
            //if (cbr.root[j] < h) {
              //h = cbr.root[j];
              //layer_id = ilay;
              //contour_id = i;
              //slice_id = -1;
            //}
          //}
        //}

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace RiotUtils {

template <typename T>
struct CubicRoots {
  std::array<T, 3> root{};
  int count = 0;

  // True only when every coefficient is exactly zero.
  bool identically_zero = false;
};

template <typename T>
CubicRoots<T> CubicRootsInInterval(
    T a, T b, T c, T d, T t_max) {
  CubicRoots<T> result;

  if (!(t_max >= T(0))) return result;

  // The interval [0,0] contains only t=0.
  if (t_max == T(0)) {
    if (d == T(0)) {
      result.root[0] = T(0);
      result.count = 1;
      result.identically_zero =
          a == T(0) && b == T(0) &&
          c == T(0) && d == T(0);
    }
    return result;
  }

  // Transform t = t_max*u so the requested interval is u in [0,1].
  const T t2 = t_max * t_max;
  const T A0 = d;
  const T A1 = c * t_max;
  const T A2 = b * t2;
  const T A3 = a * t2 * t_max;

  // Scale the polynomial to reduce overflow/underflow and improve the
  // degree and discriminant tests.
  const T scale = std::max(
      std::max(std::abs(A0), std::abs(A1)),
      std::max(std::abs(A2), std::abs(A3)));

  if (scale == T(0)) {
    result.identically_zero = true;
    return result;
  }

  const T D = A0 / scale;
  const T C = A1 / scale;
  const T B = A2 / scale;
  const T A = A3 / scale;

  constexpr int max_raw_roots = 3;
  std::array<T, max_raw_roots> raw{};
  int raw_count = 0;

  const T eps = std::numeric_limits<T>::epsilon();
  const T degree_tol = T(32) * eps;

  auto push_raw = [&](T u) {
    if (raw_count < max_raw_roots && std::isfinite(u))
      raw[raw_count++] = u;
  };

  // Solve the effective linear, quadratic, or cubic polynomial.
  if (std::abs(A) <= degree_tol) {
    if (std::abs(B) <= degree_tol) {
      if (std::abs(C) > degree_tol)
        push_raw(-D / C);
    } else {
      T disc = std::fma(-T(4) * B, D, C * C);
      const T disc_scale =
          std::abs(C * C) + std::abs(T(4) * B * D);
      const T disc_tol = T(64) * eps * disc_scale;

      if (disc >= -disc_tol) {
        disc = std::max(disc, T(0));
        const T s = std::sqrt(disc);

        if (s == T(0)) {
          push_raw(-C / (T(2) * B));
        } else {
          // Stable quadratic formula.
          const T q =
              -T(0.5) * (C + std::copysign(s, C));
          push_raw(q / B);
          push_raw(D / q);
        }
      }
    }
  } else {
    // Divide by A and depress the cubic:
    //
    // u^3 + aa*u^2 + bb*u + cc = 0
    // u = y - aa/3
    // y^3 + p*y + q = 0
    const T aa = B / A;
    const T bb = C / A;
    const T cc = D / A;

    const T aa_over_3 = aa / T(3);
    const T p = std::fma(-aa, aa_over_3, bb);
    const T q =
        std::fma(T(2) * aa_over_3 * aa_over_3, aa,
                 std::fma(-aa_over_3, bb, cc));

    const T half_q = q / T(2);
    const T third_p = p / T(3);
    const T third_p3 = third_p * third_p * third_p;
    const T discriminant =
        std::fma(half_q, half_q, third_p3);

    const T disc_scale =
        std::abs(half_q * half_q) + std::abs(third_p3);
    const T disc_tol = T(128) * eps * disc_scale;

    if (discriminant > disc_tol) {
      // One real root. Choose the cube-root argument with larger
      // magnitude, then recover the other term using uv = -p/3.
      const T s = std::sqrt(discriminant);
      const T z = -half_q;
      const T u = std::cbrt(z + std::copysign(s, z));
      const T v = (u != T(0)) ? -third_p / u : T(0);

      push_raw(u + v - aa_over_3);
    } else if (discriminant < -disc_tol) {
      // Three distinct real roots.
      constexpr T sqrt3 =
          T(1.73205080756887729352744634150587237);

      const T m = std::sqrt(std::max(-third_p, T(0)));
      T cos3phi = -half_q / (m * m * m);
      cos3phi = std::clamp(cos3phi, T(-1), T(1));

      const T phi = std::acos(cos3phi) / T(3);
      const T cp = std::cos(phi);
      const T sp = std::sin(phi);

      push_raw(T(2) * m * cp - aa_over_3);
      push_raw(-m * (cp + sqrt3 * sp) - aa_over_3);
      push_raw( m * (-cp + sqrt3 * sp) - aa_over_3);
    } else {
      // Repeated-root case.
      const T z = std::cbrt(-half_q);

      push_raw(T(2) * z - aa_over_3);
      push_raw(-z - aa_over_3);
    }
  }

  const T interval_tol = T(256) * eps;
  const T merge_tol = T(512) * eps;

  auto evaluate = [&](T u) {
    return std::fma(
        std::fma(std::fma(A, u, B), u, C), u, D);
  };

  auto derivative = [&](T u) {
    return std::fma(
        std::fma(T(3) * A, u, T(2) * B), u, C);
  };

  for (int n = 0; n < raw_count; ++n) {
    T u = raw[n];

    // Discard roots clearly outside the requested interval before
    // polishing, avoiding overflow for very distant roots.
    if (u < -interval_tol || u > T(1) + interval_tol)
      continue;

    // Two Newton steps substantially reduce errors introduced by the
    // analytic expressions. Skip the update near repeated roots.
    for (int iteration = 0; iteration < 2; ++iteration) {
      const T f = evaluate(u);
      const T df = derivative(u);

      const T df_scale =
          std::abs(T(3) * A * u * u) +
          std::abs(T(2) * B * u) +
          std::abs(C);

      if (std::abs(df) <= T(64) * eps * df_scale)
        break;

      const T candidate = u - f / df;
      if (!std::isfinite(candidate))
        break;

      u = candidate;
    }

    if (u < -interval_tol || u > T(1) + interval_tol)
      continue;

    // Snap roots numerically coincident with interval boundaries.
    if (u < T(0)) u = T(0);
    if (u > T(1)) u = T(1);

    bool duplicate = false;
    for (int i = 0; i < result.count; ++i) {
      const T existing_u = result.root[i] / t_max;
      const T separation_scale =
          std::max({T(1), std::abs(u), std::abs(existing_u)});

      if (std::abs(u - existing_u) <=
          merge_tol * separation_scale) {
        duplicate = true;
        break;
      }
    }

    if (!duplicate)
      result.root[result.count++] = u * t_max;
  }

  //std::sort(result.root.begin(),
  //          result.root.begin() + result.count);

  return result;
}

} // namespace RiotUtils

#endif // RIOT_UTILS_CUBIC_ROOTS_HPP_
