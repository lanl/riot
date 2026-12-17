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
//========================================================================================
// This file ports routines from the Expander/polylogarithm repository
// (https://github.com/Expander/polylogarithm).
//
// Polylogarithm is licenced under the MIT License. See licenses/mit_polylogarithm.txt
// file for details
//========================================================================================
#ifndef RADIATION_TRANSPORT_TRANSPORT_UTILS_TRANSPORT_UTILS_HPP_
#define RADIATION_TRANSPORT_TRANSPORT_UTILS_TRANSPORT_UTILS_HPP_
// This file was made in part with generative AI.

// C++ includes
#include <array>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

// C includes
#include <string.h>

// Parthenon includes
#include <pack/sparse_pack/make_pack_descriptor.hpp>
#include <pack/sparse_pack/sparse_pack.hpp>
#include <parthenon/package.hpp>
#include <utils/error_checking.hpp>

// Riot includes
#include "microphysics/eos_riot.hpp"
#include "microphysics/opacity_models.hpp"
#include "radiation_transport/angular_grids/angular_grid_utils.hpp"
#include "riot_limits.hpp"
#include "riot_utils/riot_loops.hpp"
#include "variables.hpp"

// Curvilinear geometry?
static constexpr bool do_angular_fluxes =
    parthenon::IsCoord<parthenon::UniformCylindrical>() ||
    parthenon::IsCoord<parthenon::UniformSpherical>();

// Initialization nulls
static const std::string snull = "UNINITIALIZED STRING";
template <typename T = Real>
KOKKOS_FORCEINLINE_FUNCTION constexpr auto Null() {
  return std::numeric_limits<T>::quiet_NaN();
}
template <>
KOKKOS_FORCEINLINE_FUNCTION constexpr auto Null<int>() {
  return std::numeric_limits<int>::max();
}

#define DNAME(name) static constexpr char name[] = #name
namespace container_names {
// Explcit MeshData Registers
DNAME(r0);
DNAME(r1);
DNAME(a0);
DNAME(ro);
// Jacobi MeshData Registers
DNAME(rbase);
DNAME(riter);
DNAME(rout);
DNAME(ubase);
} // namespace container_names
#undef DNAME

//----------------------------------------------------------------------------------------
//! \fn  int GI
//  \brief Returns group index given group-angle index n
KOKKOS_INLINE_FUNCTION
static int GI(const int nangles, const int n) { return n / nangles; }

//----------------------------------------------------------------------------------------
//! \fn  int AI
//  \brief Returns angle index given group-angle index n
KOKKOS_INLINE_FUNCTION
static int AI(const int nangles, const int n) { return n % nangles; }

//----------------------------------------------------------------------------------------
//! \fn int GAI
//! \brief Returns flattened index supplied a group and angle index
KOKKOS_INLINE_FUNCTION
static int GAI(const int nangles, const int gg, const int aa) {
  return gg * nangles + aa;
}

//----------------------------------------------------------------------------------------
//! \fn const std::shared_ptr<StateDescriptor> &GetRadPackage
//! \brief Return the active radiation transport package ("explicit" or "jacobi") from a
//! package collection, selecting based on the "riot" package's do_explicit flag.  Only
//! valid when radiation is enabled.
inline const std::shared_ptr<StateDescriptor> &
GetRadPackage(const parthenon::Packages_t &packages) {
  const bool do_explicit = packages.Get("riot")->Param<bool>("do_explicit");
  return packages.Get(do_explicit ? "explicit" : "jacobi");
}

//----------------------------------------------------------------------------------------
// Utility structs
struct RootUtils {
  Real tol = 0.0; // relative temperature tolerance for advanced temperature
  int titer = 0;  // max #iter for advanced temp root find
};

struct UnitUtils {
  Real c = 0.0;         // speed of light
  Real planck = 0.0;    // planck's constant
  Real boltzmann = 0.0; // boltzmann's constant
  Real arad = 0.0;      // radiation constant
};

//----------------------------------------------------------------------------------------
//! \struct CoupledFields
//! \brief Fluid fields the radiation exchanges energy with, selected by the temperature
//! type: the bulk temperature, internal energy and EOS without ionization, and the
//! electron temperature, electron internal energy and electron EOS with ionization (the
//! ions then only see the radiation through electron-ion coupling)
template <class temperature>
struct CoupledFields {
  using bulk_temperature = cell_variables::cell_averaged::bulk::temperature;
  using electron_temperature = cell_variables::cell_averaged::bulk::electron_temperature;
  static_assert(std::is_same_v<temperature, bulk_temperature> ||
                    std::is_same_v<temperature, electron_temperature>,
                "Radiation couples to the bulk or the electron temperature");
  static constexpr bool electrons = std::is_same_v<temperature, electron_temperature>;
  using internal_energy =
      std::conditional_t<electrons,
                         cell_variables::cell_averaged::bulk::electron_internal_energy,
                         cell_variables::cell_averaged::bulk::internal_energy>;
  static constexpr const char *eos_name = electrons ? "d.d.electron_EOS" : "d.d.EOS";
};

//----------------------------------------------------------------------------------------
//! \fn Real MMOpacity
//! \brief Evaluate one material's contribution to a mixed-cell opacity using the
//! Amagat/homogeneous interpolation.
template <typename Opacity>
KOKKOS_INLINE_FUNCTION static Real
MMOpacity(const Opacity &opac, const Real rm, const Real rbarm, const Real vfracm,
          const Real temp, const int gg, const Real mix_frac) {
  const Real wamg = (1.0 - mix_frac) * vfracm;
  const Real whom = mix_frac;

  Real opac_amg = 0.0;
  Real opac_hom = 0.0;
  if constexpr (std::is_same_v<Opacity, RiotOpacity::MeanOpacA>) {
    if (wamg > 0.0) opac_amg = opac.AbsorptionCoefficient(rm, temp, gg);
    if (whom > 0.0) opac_hom = opac.AbsorptionCoefficient(rbarm, temp, gg);
  } else {
    if (wamg > 0.0) opac_amg = opac.ScatteringCoefficient(rm, temp, gg);
    if (whom > 0.0) opac_hom = opac.ScatteringCoefficient(rbarm, temp, gg);
  }
  return wamg * opac_amg + whom * opac_hom;
}

//----------------------------------------------------------------------------------------
//! \fn  std::array<Real, 6> FaceTaus
//! \brief Optical depths (cell width times the smaller total opacity) on the lower and
//! upper faces of each active direction (zero without coupling, i.e., pure upwind)
template <typename V1>
KOKKOS_FORCEINLINE_FUNCTION static std::array<Real, 6>
FaceTaus(V1 &pack, const parthenon::Coordinates_t &coords, const int ndim,
         const bool &coupling, const int &gg, const int &b, const int &k, const int &j,
         const int &i) {
  namespace ccr = cell_variables::cell_averaged::rad;

  std::array<Real, 6> tau = {0.0};
  if (!(coupling)) return tau;
  const Real sc = pack(b, ccr::aa(gg), k, j, i) + pack(b, ccr::ss(gg), k, j, i);
  for (int dir = X1DIR; dir <= ndim; ++dir) {
    const bool x1d = (dir == X1DIR);
    const bool x2d = (dir == X2DIR);
    const bool x3d = (dir == X3DIR);

    // Total opacities
    const Real dx = coords.CellWidth(dir, k, j, i);
    const Real sl = pack(b, ccr::aa(gg), k - x3d, j - x2d, i - x1d) +
                    pack(b, ccr::ss(gg), k - x3d, j - x2d, i - x1d);
    const Real sr = pack(b, ccr::aa(gg), k + x3d, j + x2d, i + x1d) +
                    pack(b, ccr::ss(gg), k + x3d, j + x2d, i + x1d);

    tau[2 * (dir - 1)] = dx * std::min(sl, sc);
    tau[2 * (dir - 1) + 1] = dx * std::min(sr, sc);
  }

  return tau;
}

//----------------------------------------------------------------------------------------
//! \fn  std::array<Real, 2> FaceWeights
//! \brief Upwind weight b = 2|n| / (2|n| + tau) and its complement 1 - b of the source
//! flux, whose face intensity is the upwind intensity relaxed toward the source function
//! S = (sigma_a B + sigma_s J) / sigma_t over the half cell to the face,
//! I_face = b I_up + (1 - b) S, i.e., the face flux
//! F = b n (I_L + I_R) / 2 - b |n| (I_R - I_L) / 2 + (1 - b) n (S_L + S_R) / 2.
//! In the diffusion limit b (1 + tau / 2|n|) = 1 cancels the upwind bias exactly, so the
//! flux is asymptotic preserving, and it is pure upwind in optically thin faces.
KOKKOS_FORCEINLINE_FUNCTION static std::array<Real, 2> FaceWeights(const Real &nn,
                                                                   const Real &tau) {
  // (tau = 0 gives b = 1 for any n; n = 0 carries no flux, so b = 1 there is harmless)
  const Real an2 = 2.0 * std::abs(nn);
  const Real den = an2 + tau;
  if (den > 0.0) return {an2 / den, tau / den};
  return {1.0, 0.0};
}

//----------------------------------------------------------------------------------------
//! \fn  Real AngularWeight
//! \brief Upwind weight beta of the angular edge intensity beta I_up + (1 - beta) S on
//! edge nb of angle aa (cf. FaceWeights).  The lat-lon angular flux edges chain
//! consecutive angles (see LatLonGrid::chain_length), along which the edge coefficients
//! gflux * arc_weights are running sums of w <n_r>, i.e., the unique conservative
//! coefficients for which the angular flux divergence cancels the curvature term of the
//! r face fluxes for uniform intensities.  The source flux splits the r face flux into
//! b n I_up and (1 - b) n S parts, and the same construction for each part splits these
//! running sums into those of w <n_r> b and w <n_r> (1 - b), with b the mean upwind
//! weight of the two r faces, (b_l + b_r) / 2, i.e., beta is their ratio (blo and bhi on
//! the edges to the chain neighbors aa - 1 and aa + 1, see ChainWeights).  The other
//! edges (between chains or to aa itself) carry no angular flux (gflux = 0).
KOKKOS_FORCEINLINE_FUNCTION static Real AngularWeight(const ParArrayND<int> &indn,
                                                      const int &aa, const int &nb,
                                                      const Real &blo, const Real &bhi) {
  return (indn(aa, nb) < aa) ? blo : bhi;
}

//----------------------------------------------------------------------------------------
//! \fn  std::array<Real, 2> ChainTerm
//! \brief Terms {w <n_r>, w <n_r> b} of angle kk in the running sums along its chain
//! (see AngularWeight)
KOKKOS_FORCEINLINE_FUNCTION static std::array<Real, 2>
ChainTerm(const ParArrayND<Real> &cp, const std::array<int, 3> &NDIR,
          const ParArrayND<Real> &wght, const std::array<Real, 6> &tau, const int &kk) {
  const Real &nn = cp(kk, NDIR[X1DIR - 1]);
  const Real fl = FaceWeights(nn, tau[0])[0];
  const Real fr = FaceWeights(nn, tau[1])[0];
  const Real tw = wght(kk) * nn;
  return {tw, tw * 0.5 * (fl + fr)};
}

//----------------------------------------------------------------------------------------
//! \fn  std::array<Real, 2> ChainWeights
//! \brief Upwind weights {blo, bhi} (see AngularWeight) of angle aa from a single walk
//! over its chain from the nearer end (the chain sums vanish by symmetry), whose terms
//! share the sign of <n_r>, so that beta is a mean of the r face weights
KOKKOS_FORCEINLINE_FUNCTION static std::array<Real, 2>
ChainWeights(const ParArrayND<Real> &cp, const std::array<int, 3> &NDIR,
             const ParArrayND<Real> &wght, const int &nchain,
             const std::array<Real, 6> &tau, const int &aa) {
  // Running sums from the nearer chain end up to (excluding) aa
  const int a0 = (aa / nchain) * nchain;
  const int a1 = a0 + nchain - 1;
  const bool left = (aa - a0 <= a1 - aa);
  Real sw = 0.0, sb = 0.0;
  for (int kk = (left ? a0 : aa + 1); kk <= (left ? aa - 1 : a1); ++kk) {
    const auto [tw, tb] = ChainTerm(cp, NDIR, wght, tau, kk);
    sw += tw;
    sb += tb;
  }

  // Edges toward (bn) and away from (bf) the nearer chain end
  const auto [tw, tb] = ChainTerm(cp, NDIR, wght, tau, aa);
  const Real bn = (sw != 0.0) ? sb / sw : 1.0;
  const Real bf = (sw + tw != 0.0) ? (sb + tb) / (sw + tw) : 1.0;
  if (left) return {bn, bf};
  return {bf, bn};
}

//----------------------------------------------------------------------------------------
//! Polylog functions are taken Expander/polylogarithm (licensed under MIT license:
//! https://github.com/Expander/polylogarithm/blob/master/LICENSE) and converted to
//! KOKKOS_INLINE_FUNCTIONs by @pdmullen on 05/16/25...

//----------------------------------------------------------------------------------------
//! \fn  Real Li2
//! \brief
KOKKOS_FORCEINLINE_FUNCTION
static Real Li2(Real x) {
  const Real PI = 3.1415926535897932;
  const Real P[] = {0.9999999999999999502e+0, -2.6883926818565423430e+0,
                    2.6477222699473109692e+0, -1.1538559607887416355e+0,
                    2.0886077795020607837e-1, -1.0859777134152463084e-2};
  const Real Q[] = {1.0000000000000000000e+0, -2.9383926818565635485e+0,
                    3.2712093293018635389e+0, -1.7076702173954289421e+0,
                    4.1596017228400603836e-1, -3.9801343754084482956e-2,
                    8.2743668974466659035e-4};

  Real y = 0, r = 0, s = 1;

  // transform to [0, 1/2]
  if (x < -1) {
    const Real l = std::log(1 - x);
    y = 1 / (1 - x);
    r = -PI * PI / 6 + l * (0.5 * l - std::log(-x));
    s = 1;
  } else if (x == -1) {
    return -PI * PI / 12;
  } else if (x < 0) {
    const Real l = std::log1p(-x);
    y = x / (x - 1);
    r = -0.5 * l * l;
    s = -1;
  } else if (x == 0) {
    return x;
  } else if (x < 0.5) {
    y = x;
    r = 0;
    s = 1;
  } else if (x < 1) {
    y = 1 - x;
    r = PI * PI / 6 - std::log(x) * std::log1p(-x);
    s = -1;
  } else if (x == 1) {
    return PI * PI / 6;
  } else if (x < 2) {
    const Real l = std::log(x);
    y = 1 - 1 / x;
    r = PI * PI / 6 - l * (std::log(y) + 0.5 * l);
    s = 1;
  } else {
    const Real l = std::log(x);
    y = 1 / x;
    r = PI * PI / 3 - 0.5 * l * l;
    s = -1;
  }

  const Real y2 = y * y;
  const Real y4 = y2 * y2;
  const Real p = P[0] + y * P[1] + y2 * (P[2] + y * P[3]) + y4 * (P[4] + y * P[5]);
  const Real q =
      Q[0] + y * Q[1] + y2 * (Q[2] + y * Q[3]) + y4 * (Q[4] + y * Q[5] + y2 * Q[6]);

  return r + s * y * p / q;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li3Neg
//! \brief Li_3(x) for x in [-1,0]
KOKKOS_FORCEINLINE_FUNCTION
static Real Li3Neg(Real x) {
  const Real cp[] = {0.9999999999999999795e+0, -2.0281801754117129576e+0,
                     1.4364029887561718540e+0, -4.2240680435713030268e-1,
                     4.7296746450884096877e-2, -1.3453536579918419568e-3};
  const Real cq[] = {1.0000000000000000000e+0, -2.1531801754117049035e+0,
                     1.6685134736461140517e+0, -5.6684857464584544310e-1,
                     8.1999463370623961084e-2, -4.0756048502924149389e-3,
                     3.4316398489103212699e-5};

  const Real x2 = x * x;
  const Real x4 = x2 * x2;
  const Real p = cp[0] + x * cp[1] + x2 * (cp[2] + x * cp[3]) + x4 * (cp[4] + x * cp[5]);
  const Real q = cq[0] + x * cq[1] + x2 * (cq[2] + x * cq[3]) +
                 x4 * (cq[4] + x * cq[5] + x2 * cq[6]);

  return x * p / q;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li3Pos
//! \brief Li_3(x) for x in [0,1/2]
KOKKOS_FORCEINLINE_FUNCTION
static Real Li3Pos(Real x) {
  const Real cp[] = {0.9999999999999999893e+0, -2.5224717303769789628e+0,
                     2.3204919140887894133e+0, -9.3980973288965037869e-1,
                     1.5728950200990509052e-1, -7.5485193983677071129e-3};
  const Real cq[] = {1.0000000000000000000e+0, -2.6474717303769836244e+0,
                     2.6143888433492184741e+0, -1.1841788297857667038e+0,
                     2.4184938524793651120e-1, -1.8220900115898156346e-2,
                     2.4927971540017376759e-4};

  const Real x2 = x * x;
  const Real x4 = x2 * x2;
  const Real p = cp[0] + x * cp[1] + x2 * (cp[2] + x * cp[3]) + x4 * (cp[4] + x * cp[5]);
  const Real q = cq[0] + x * cq[1] + x2 * (cq[2] + x * cq[3]) +
                 x4 * (cq[4] + x * cq[5] + x2 * cq[6]);

  return x * p / q;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li3
//! \brief
KOKKOS_FORCEINLINE_FUNCTION
static Real Li3(Real x) {
  const Real zeta2 = 1.6449340668482264;
  const Real zeta3 = 1.2020569031595943;

  // transformation to [-1,0] and [0,1/2]
  if (x < -1) {
    const Real l = std::log(-x);
    return Li3Neg(1 / x) - l * (zeta2 + 1.0 / 6 * l * l);
  } else if (x == -1) {
    return -0.75 * zeta3;
  } else if (x < 0) {
    return Li3Neg(x);
  } else if (x == 0) {
    return x;
  } else if (x < 0.5) {
    return Li3Pos(x);
  } else if (x == 0.5) {
    return 0.53721319360804020;
  } else if (x < 1) {
    const Real l = std::log(x);
    return -Li3Neg(1 - 1 / x) - Li3Pos(1 - x) + zeta3 +
           l * (zeta2 + l * (-0.5 * std::log1p(-x) + 1.0 / 6 * l));
  } else if (x == 1) {
    return zeta3;
  } else if (x < 2) {
    const Real l = std::log(x);
    return -Li3Neg(1 - x) - Li3Pos(1 - 1 / x) + zeta3 +
           l * (zeta2 + l * (-0.5 * std::log(x - 1) + 1.0 / 6 * l));
  } else { // x >= 2.0
    const Real l = std::log(x);
    return Li3Pos(1 / x) + l * (2 * zeta2 - 1.0 / 6 * l * l);
  }
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li4Neg
//! \brief Li_4(x) for x in [-1,0]
KOKKOS_FORCEINLINE_FUNCTION
static Real Li4Neg(Real x) {
  const Real cp[] = {0.9999999999999999952e+0, -1.8532099956062184217e+0,
                     1.1937642574034898249e+0, -3.1817912243893560382e-1,
                     3.2268284189261624841e-2, -8.3773570305913850724e-4};
  const Real cq[] = {1.0000000000000000000e+0, -1.9157099956062165688e+0,
                     1.3011504531166486419e+0, -3.7975653506939627186e-1,
                     4.5822723996558783670e-2, -1.8023912938765272341e-3,
                     1.0199621542882314929e-5};

  const Real x2 = x * x;
  const Real x4 = x2 * x2;
  const Real p = cp[0] + x * cp[1] + x2 * (cp[2] + x * cp[3]) + x4 * (cp[4] + x * cp[5]);
  const Real q = cq[0] + x * cq[1] + x2 * (cq[2] + x * cq[3]) +
                 x4 * (cq[4] + x * cq[5] + x2 * cq[6]);

  return x * p / q;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li4Half
//! \brief Li_4(x) for x in [0,1/2]
KOKKOS_FORCEINLINE_FUNCTION
static Real Li4Half(Real x) {
  const Real cp[] = {1.0000000000000000414e+0, -2.0588072418045364525e+0,
                     1.4713328756794826579e+0, -4.2608608613069811474e-1,
                     4.2975084278851543150e-2, -6.8314031819918920802e-4};
  const Real cq[] = {1.0000000000000000000e+0, -2.1213072418045207223e+0,
                     1.5915688992789175941e+0, -5.0327641401677265813e-1,
                     6.1467217495127095177e-2, -1.9061294280193280330e-3};

  const Real x2 = x * x;
  const Real x4 = x2 * x2;
  const Real p = cp[0] + x * cp[1] + x2 * (cp[2] + x * cp[3]) + x4 * (cp[4] + x * cp[5]);
  const Real q = cq[0] + x * cq[1] + x2 * (cq[2] + x * cq[3]) + x4 * (cq[4] + x * cq[5]);

  return x * p / q;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li4Mid
//! \brief Li_4(x) for x in [1/2,8/10]
KOKKOS_FORCEINLINE_FUNCTION
static Real Li4Mid(Real x) {
  const Real cp[] = {3.2009826406098890447e-9,  9.9999994634837574160e-1,
                     -2.9144851228299341318e+0, 3.1891031447462342009e+0,
                     -1.6009125158511117090e+0, 3.5397747039432351193e-1,
                     -2.5230024124741454735e-2};
  const Real cq[] = {1.0000000000000000000e+0, -2.9769855248411488460e+0,
                     3.3628208295110572579e+0, -1.7782471949702788393e+0,
                     4.3364007973198649921e-1, -3.9535592340362510549e-2,
                     5.7373431535336755591e-4};

  const Real x2 = x * x;
  const Real x4 = x2 * x2;
  const Real p = cp[0] + x * cp[1] + x2 * (cp[2] + x * cp[3]) +
                 x4 * (cp[4] + x * cp[5] + x2 * cp[6]);
  const Real q = cq[0] + x * cq[1] + x2 * (cq[2] + x * cq[3]) +
                 x4 * (cq[4] + x * cq[5] + x2 * cq[6]);

  return p / q;
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li4One
//! \brief Li_4(x) for x in [8/10,1]
KOKKOS_FORCEINLINE_FUNCTION
static Real Li4One(Real x) {
  const Real zeta2 = 1.6449340668482264;
  const Real zeta3 = 1.2020569031595943;
  const Real zeta4 = 1.0823232337111382;
  const Real l = std::log(x);
  const Real l2 = l * l;

  return zeta4 +
         l * (zeta3 + l * (0.5 * zeta2 +
                           l * (11.0 / 36 - 1.0 / 6 * std::log(-l) +
                                l * (-1.0 / 48 +
                                     l * (-1.0 / 1440 +
                                          l2 * (1.0 / 604800 - 1.0 / 91445760 * l2))))));
}

//----------------------------------------------------------------------------------------
//! \fn  Real Li4
//! \brief
KOKKOS_FORCEINLINE_FUNCTION
static Real Li4(Real x) {
  const Real zeta2 = 1.6449340668482264;
  const Real zeta4 = 1.0823232337111382;

  Real app = 0, rest = 0, sgn = 1;

  // transform x to [-1,1]
  if (x < -1) {
    const Real l = std::log(-x);
    const Real l2 = l * l;
    x = 1 / x;
    rest = -7.0 / 4 * zeta4 + l2 * (-0.5 * zeta2 - 1.0 / 24 * l2);
    sgn = -1;
  } else if (x == -1) {
    return -7.0 / 8 * zeta4;
  } else if (x == 0) {
    return x;
  } else if (x < 1) {
    rest = 0;
    sgn = 1;
  } else if (x == 1) {
    return zeta4;
  } else { // x > 1
    const Real l = std::log(x);
    const Real l2 = l * l;
    x = 1 / x;
    rest = 2 * zeta4 + l2 * (zeta2 - 1.0 / 24 * l2);
    sgn = -1;
  }

  if (x < 0) {
    app = Li4Neg(x);
  } else if (x < 0.5) {
    app = Li4Half(x);
  } else if (x < 0.8) {
    app = Li4Mid(x);
  } else { // x <= 1
    app = Li4One(x);
  }

  return rest + sgn * app;
}

//----------------------------------------------------------------------------------------
//! \fn  Real PlanckEdge
//! \brief Band-edge term of the group-integrated Planck emissivity.  With x = h nu / kT,
//! F(x) = x^3 ln(1 - e^-x) - 3 x^2 Li2(e^-x) - 6 x Li3(e^-x) - 6 Li4(e^-x), so that
//! eps_g = a_r T^4 (15 / pi^4) [F(x_{g+1}) - F(x_g)], with F(0) = -pi^4 / 15 and
//! F(infty) = 0
KOKKOS_FORCEINLINE_FUNCTION static Real PlanckEdge(const Real hikt, const Real nu) {
  if (nu == 0.0) return -SQR(SQR(M_PI)) / 15.0;
  if (nu == std::numeric_limits<Real>::infinity()) return 0.0;
  const Real ln = hikt * nu;
  const Real lnsq = SQR(ln);
  const Real xx = std::exp(-ln);
  return lnsq * ln * std::log1p(-xx) - 3.0 * lnsq * Li2(xx) - 6.0 * ln * Li3(xx) -
         6.0 * Li4(xx);
}

//----------------------------------------------------------------------------------------
//! \fn  Real Emissivity
//! \brief Computes the group-integrated Planck emissivity (gray when ngroups == 1)
KOKKOS_FORCEINLINE_FUNCTION static Real Emissivity(const int gg, const Real temp,
                                                   const parthenon::ParArray1D<Real> fbnd,
                                                   const int ngroups,
                                                   const UnitUtils uu) {
  const Real gray = uu.arad * SQR(SQR(temp));
  if (ngroups == 1) return gray;

  // Perform integral over Planck function
  const Real hikt = uu.planck / (uu.boltzmann * temp);
  const Real fac = 15.0 / SQR(SQR(M_PI));
  const Real prefac = gray * fac;
  const Real ee = PlanckEdge(hikt, fbnd(gg + 1)) - PlanckEdge(hikt, fbnd(gg));
  return std::max(prefac * ee, 0.0);
}

//----------------------------------------------------------------------------------------
//! \struct EmissivitySweep
//! \brief Emissivity() of groups 0, 1, ..., ngroups - 1 in turn at a fixed temperature.
//! Adjacent groups share a band edge, so carrying the upper edge term forward evaluates
//! ngroups + 1 edges rather than 2 ngroups.  Next() must be called once per group, in
//! ascending group order.
struct EmissivitySweep {
  KOKKOS_FORCEINLINE_FUNCTION
  EmissivitySweep(const Real temp, const parthenon::ParArray1D<Real> fbnd_,
                  const int ngroups, const UnitUtils uu)
      : fbnd(fbnd_), gray(ngroups == 1) {
    prefac = uu.arad * SQR(SQR(temp));
    if (gray) return;
    hikt = uu.planck / (uu.boltzmann * temp);
    const Real fac = 15.0 / SQR(SQR(M_PI));
    prefac *= fac;
    flo = PlanckEdge(hikt, fbnd(0));
  }

  KOKKOS_FORCEINLINE_FUNCTION Real Next() {
    if (gray) return prefac;
    const Real fhi = PlanckEdge(hikt, fbnd(++gg));
    const Real ee = fhi - flo;
    flo = fhi;
    return std::max(prefac * ee, 0.0);
  }

  parthenon::ParArray1D<Real> fbnd;
  bool gray;
  int gg = 0;        // upper edge of the previous group
  Real prefac = 0.0; // a_r T^4 (15 / pi^4), or a_r T^4 when gray
  Real hikt = 0.0;   // h / kT
  Real flo = 0.0;    // F at the lower edge of the next group
};

//----------------------------------------------------------------------------------------
//! \fn  Real EmissivityDT
//! \brief Temperature derivative deps_g/dT of the group-INTEGRATED Planck emissivity
//! eps_g = Emissivity(gg, T) (NOT a monochromatic Planck function; sum_g eps_g = a_r T^4,
//! and the gray ngroups==1 result is 4 a_r T^3).  Writing eps_g = a_r T^4 * F_g with F_g
//! the normalized Planck fraction over the band (x = h nu / kT, dx/dT = -x/T), the
//! derivative of the band integral reduces to the integrand at the band edges -- no
//! polylogarithms.  The integral part reuses Emissivity(); boundary is:
//!   deps_dT = 4 eps_g / T - (a_r T^3)(15/pi^4)[ x_hi^4/(e^x_hi-1) - x_lo^4/(e^x_lo-1) ].
//! This form takes eps_g = Emissivity(gg, T) already evaluated.
KOKKOS_FORCEINLINE_FUNCTION static Real
EmissivityDT(const int gg, const Real temp, const Real emiss,
             const parthenon::ParArray1D<Real> fbnd, const int ngroups,
             const UnitUtils uu) {
  const Real arT3 = uu.arad * temp * temp * temp;
  if (ngroups == 1) return 4.0 * arT3; // gray: d(a_r T^4)/dT

  // Planck integrand x^4/(e^x - 1), guarded at the x -> 0 and x -> infinity band edges
  // (both vanish: ~x^3 as x -> 0, exponentially as x -> infinity).
  const Real fac = 15.0 / SQR(SQR(M_PI));
  const Real hikt = uu.planck / (uu.boltzmann * temp);
  auto edge = [](const Real x) -> Real {
    if (x <= 0.0) return 0.0;
    const Real ex = std::expm1(x); // e^x - 1
    return (ex > 0.0) ? SQR(SQR(x)) / ex : 0.0;
  };
  const Real xlo = (fbnd(gg) == 0.0) ? 0.0 : hikt * fbnd(gg);
  const Real xhi = (fbnd(gg + 1) == std::numeric_limits<Real>::infinity())
                       ? 0.0 // integrand already vanishes at the open upper edge
                       : hikt * fbnd(gg + 1);
  const Real bnd = fac * (edge(xhi) - edge(xlo));

  // deps_g/dT = 4 eps_g / T - a_r T^3 * bnd
  return 4.0 * emiss / temp - arT3 * bnd;
}

KOKKOS_FORCEINLINE_FUNCTION static Real
EmissivityDT(const int gg, const Real temp, const parthenon::ParArray1D<Real> fbnd,
             const int ngroups, const UnitUtils uu) {
  return EmissivityDT(gg, temp, Emissivity(gg, temp, fbnd, ngroups, uu), fbnd, ngroups,
                      uu);
}

//----------------------------------------------------------------------------------------
//! \fn  Real InternalEnergy
//! \brief Computes bulk material energy from material densities and material sies.  This
//! is the same sum the stored bulk (electron) energy is set from (and the electron
//! temperature is inverted from), so the lambda carries the material's ionization state
//! and masked materials are skipped.
template <typename EOS, typename EOSMAP, typename V1>
KOKKOS_FORCEINLINE_FUNCTION static Real
InternalEnergy(const Real temp, const int nm1, const EOS eos, const EOSMAP map,
               const V1 vu, const int b, const int k, const int j, const int i) {
  namespace cm = cell_variables::material_averaged;
  namespace ccmat = cell_variables::cell_averaged::mat;

  Real ubulk = 0.0;
  for (int m = 0; m <= nm1; ++m) {
    const Real &rhom = vu(b, cm::rho(m), k, j, i);
    const Real &rhob = vu(b, ccmat::rho(m), k, j, i);
    if (rhob > 0.0) {
      RiotEOS::LambdaIndexerSingleCoord lambda(vu, b, m, k, j, i);
      const int mat_id = vu(b, ccmat::rho(m)).sparse_id;
      const int phase_id = vu(b, ccmat::rho(m)).v;
      auto &eosm = eos(map(mat_id) + phase_id);
      ubulk += rhob * eosm.InternalEnergyFromDensityTemperature(rhom, temp, lambda);
    }
  }
  return ubulk;
}

//----------------------------------------------------------------------------------------
//! \struct RootResidual
//! \brief Residual of the advanced temperature root find
struct RootResidual {
  Real res = 0.0;   // absorption - emission + ubulk - u(T)
  Real emiss = 0.0; // emission term, a lower bound on T |d(res)/dT| (see PolyRoot)
  Real scale = 0.0; // sum of term magnitudes, setting the roundoff floor of res
};

//----------------------------------------------------------------------------------------
//! \fn  RootResidual PolyRoot
//! \brief Constructs polynomial for temperature root find.  The residual is left
//! unnormalized: any energy scale built from ubulk and u(T) depends on the arbitrary zero
//! of the EOS energy (which may also be negative, e.g. in tension).
//! NOTE: Each band emissivity satisfies T d(eps_g)/dT >= eps_g (the Planck function obeys
//! T dB_nu/dT = B_nu x e^x / (e^x - 1) >= B_nu), so for cv >= 0 the emission term bounds
//! T |d(res)/dT| from below.
template <typename V1, typename EOS, typename EOSMAP, typename V2>
KOKKOS_FORCEINLINE_FUNCTION static RootResidual
PolyRoot(const Real tp1, const Real ubulk, const UnitUtils uu, const Real cdt,
         // Radiation
         const int ngroups, const parthenon::ParArray1D<Real> fbnd, const V1 vr,
         // Fluid
         const int nm1, const EOS eos, const EOSMAP map, const V2 vu,
         // Indexing
         const int b, const int k, const int j, const int i) {
  namespace ccrad = cell_variables::cell_averaged::rad;

  Real absr = 0.0;
  Real emis = 0.0;
  EmissivitySweep emissivity(tp1, fbnd, ngroups, uu);
  for (int gg = 0; gg < ngroups; ++gg) {
    const Real cdtsiga = cdt * vr(b, ccrad::aa(gg), k, j, i);
    const Real &aa1 = vr(b, ccrad::s1(gg), k, j, i);
    const Real &aa2 = vr(b, ccrad::s2(gg), k, j, i);
    const Real &aa3 = vr(b, ccrad::s3(gg), k, j, i);
    const Real ee = emissivity.Next();
    absr += cdtsiga * aa2 * aa3;
    emis += ee * cdtsiga * (1.0 - aa1 * aa3);
  }
  const Real cc = InternalEnergy(tp1, nm1, eos, map, vu, b, k, j, i);

  RootResidual rr;
  rr.res = absr - emis + ubulk - cc;
  rr.emiss = std::max(emis, 0.0);
  rr.scale = std::abs(absr) + std::abs(emis) + std::abs(ubulk) + std::abs(cc);
  return rr;
}

//----------------------------------------------------------------------------------------
//! \fn  Real AdvancedTemperature
//! \brief Computes advanced temperature for radiation source term, the root of the
//! energy exchange starting from the coupled internal energy ubase (see CoupledFields)
template <typename V1, typename EOS, typename EOSMAP, typename V2>
KOKKOS_FORCEINLINE_FUNCTION static bool
AdvancedTemperature(Real &temp, const Real ubase, const bool &verbose, const Real &tflr,
                    // Utils and timestep
                    const RootUtils ru, const UnitUtils uu, const Real cdt,
                    // Radiation
                    const int ngroups, const parthenon::ParArray1D<Real> fbnd,
                    const V1 vr,
                    // Fluid
                    const int nm1, const EOS eos, const EOSMAP map, const V2 vu,
                    // Indexing
                    const int b, const int k, const int j, const int i) {
  // Residual at temperature tt
  auto residual = [&](const Real tt) -> RootResidual {
    return PolyRoot(tt, ubase, uu, cdt, ngroups, fbnd, vr, nm1, eos, map, vu, b, k, j, i);
  };

  // Convergence test
  auto converged = [&](const Real tt, const RootResidual &rr, const Real slope) -> bool {
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    const Real dresdt = std::max(rr.emiss / tt, slope);
    return std::abs(rr.res) <= std::max(ru.tol * tt * dresdt, 64.0 * eps * rr.scale);
  };

  // Slope between two evaluations
  auto secant = [](const Real t1, const Real y1, const Real t2, const Real y2) -> Real {
    const Real dt = std::abs(t2 - t1);
    return (dt <= 0.25 * std::min(t1, t2)) ? std::abs(y2 - y1) / dt : 0.0;
  };

  // See if guess itself is within tolerance
  const RootResidual rg = residual(temp);
  if (converged(temp, rg, 0.0)) return true;

  // Accept a converged root if it is physical
  auto accept = [&](const Real troot) -> bool {
    if (troot > tflr) {
      temp = troot;
      return true;
    }
    if (verbose) PARTHENON_WARN("Radiation temperature root unphysical!");
    return false;
  };

  // Attempt to bound the root
  constexpr std::array<Real, 10> tmag = {1.1, 2.0, 1e1, 1e2, 1e3,
                                         1e4, 1e5, 1e6, 1e7, 1e8};
  Real ta = temp, tb = temp;
  Real ya = rg.res, yb = rg.res;
  bool bounded = false;
  for (int side = 0; side < 2 && !bounded; ++side) {
    const bool up = ((rg.res > 0.0) == (side == 0));
    ta = temp;
    ya = rg.res;
    for (std::size_t mag = 0; mag < tmag.size(); ++mag) {
      tb = (up) ? temp * tmag[mag] : temp / tmag[mag];
      const RootResidual rb = residual(tb);
      yb = rb.res;
      if (mag == 0 && converged(temp, rg, secant(temp, rg.res, tb, yb))) return true;
      if (converged(tb, rb, secant(ta, ya, tb, yb))) return accept(tb);
      if ((ya > 0.0) != (yb > 0.0)) {
        bounded = true;
        break;
      }
      ta = tb;
      ya = yb;
    }
  }
  if (!bounded) {
    if (verbose) PARTHENON_WARN("Cannot bound temperature root!");
    return false;
  }

  // Regula falsi
  const Real sign = (ya < 0.0 ? 1.0 : -1.0);
  ya *= sign;
  yb *= sign;
  Real tp = tb, yp = yb;
  int last = 0;
  for (int iter = 0; iter < ru.titer; ++iter) {
    Real tc = (ta * yb - tb * ya) / (yb - ya);
    if (!(tc > std::min(ta, tb) && tc < std::max(ta, tb))) tc = 0.5 * (ta + tb);
    const RootResidual rc = residual(tc);
    const Real yc = sign * rc.res;
    if (converged(tc, rc, secant(tp, yp, tc, yc))) return accept(tc);
    tp = tc;
    yp = yc;
    if (yc > 0.0) {
      tb = tc;
      yb = yc;
      if (last == 1) ya *= 0.5;
      last = 1;
    } else {
      ta = tc;
      ya = yc;
      if (last == -1) yb *= 0.5;
      last = -1;
    }
    if (std::abs(tb - ta) <= ru.tol * 0.5 * (ta + tb)) return accept(0.5 * (ta + tb));
  }
  if (verbose) PARTHENON_WARN("Radiation temperature root find cannot converge!");
  return false;
}

//----------------------------------------------------------------------------------------
//! \fn  Real MaterialEmissivity
//! \brief relaxation mode: the emission of a cell whose materials emit at their own
//! temperatures T_m (ccrad::material_temperature), eps*_g = sum_m sigma_a,m,g eps_g(T_m)
//! / sigma_a,g with sigma_a,m,g the parts of the cell opacity (ccrad::rad_absorption).  A
//! pure cell emits eps_g(T_m).
template <typename V1, typename V2>
KOKKOS_FORCEINLINE_FUNCTION static Real
MaterialEmissivity(const int gg, const parthenon::ParArray1D<Real> fbnd,
                   const int ngroups, const UnitUtils uu, const V1 vr, const int nm1,
                   const V2 vu, const int b, const int k, const int j, const int i) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace ccrad = cell_variables::cell_averaged::rad;

  int n = 0, pure = 0;
  for (int m = 0; m <= nm1; ++m) {
    if (vu(b, ccmat::rho(m), k, j, i) > 0.0) {
      pure = m;
      n++;
    }
  }
  if (n == 1) {
    return Emissivity(gg, vu(b, ccrad::material_temperature(pure), k, j, i), fbnd,
                      ngroups, uu);
  }

  const Real siga = vr(b, ccrad::aa(gg), k, j, i);
  if (!(siga > 0.0)) return 0.0;
  Real esum = 0.0;
  for (int m = 0; m <= nm1; ++m) {
    if (!(vu(b, ccmat::rho(m), k, j, i) > 0.0)) continue;
    const Real sigam = vu(b, ccrad::rad_absorption(ngroups * m + gg), k, j, i);
    esum += sigam * Emissivity(gg, vu(b, ccrad::material_temperature(m), k, j, i), fbnd,
                               ngroups, uu);
  }
  return esum / siga;
}

//----------------------------------------------------------------------------------------
//! \fn  bool AdvancedMaterialTemperatures
//! \brief relaxation mode: the advanced temperatures T_m of the materials of a cell, each
//! absorbing and emitting at its own temperature.  With J_g = (aa1 eps*_g + aa2) aa3 the
//! mean intensity of the local solve (eps*_g as in MaterialEmissivity), material m
//! satisfies
//!   r_m = cdt sum_g sigma_a,m,g (J_g - eps_g(T_m)) + U_m - rhobar_m e_m(rho_m, T_m) = 0,
//! with U_m its energy at the start (Jacobi: ccmat::internal_energy; explicit: at its
//! current temperature).  The materials are coupled only through J_g.  The guess, and on
//! success the result, is ccrad::material_temperature.  A pure cell takes the single root
//! of AdvancedTemperature.  Otherwise the system is solved by Newton's method, halving
//! any step that would take a temperature to or below tflr.  As for the single root,
//! whose test is its Newton step r / (dr/dT), it has converged once the Newton step of
//! the system moves no T_m by more than tol T_m (the step is then taken), or once every
//! r_m is at round-off.  The diagonal estimate r_m / (dr_m/dT_m) is not a test: in an
//! opaque cell the exchange between the materials through J_g is stiff, and a residual
//! along the slow mode (equal temperatures) needs a step far larger than that estimate.
//! For c_v,m > 0 the Jacobian has positive off-diagonal entries and negative column sums
//! (the field returns less than a material emits), so Gaussian elimination needs no
//! pivoting.
template <bool jacobi = true, typename V1, typename EOS, typename EOSMAP, typename V2>
KOKKOS_FORCEINLINE_FUNCTION static bool
AdvancedMaterialTemperatures(const bool &verbose, const Real &tflr,
                             // Utils and timestep
                             const RootUtils ru, const UnitUtils uu, const Real cdt,
                             // Radiation
                             const int ngroups, const parthenon::ParArray1D<Real> fbnd,
                             const V1 vr,
                             // Fluid
                             const int nm1, const EOS eos, const EOSMAP map, const V2 vu,
                             // Indexing
                             const int b, const int k, const int j, const int i) {
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  namespace ccrad = cell_variables::cell_averaged::rad;
  constexpr Real eps = std::numeric_limits<Real>::epsilon();

  // The materials present
  std::array<int, RiotLimits::MAX_MATERIALS> mat;
  int n = 0;
  for (int m = 0; m <= nm1; ++m) {
    if (vu(b, ccmat::rho(m), k, j, i) > 0.0) mat[n++] = m;
  }
  if (n == 0) return false;

  // A pure cell: the single temperature root
  if (n == 1) {
    Real &tm = vu(b, ccrad::material_temperature(mat[0]), k, j, i);
    Real troot = tm;
    Real ubase;
    if constexpr (jacobi) {
      ubase = vu(b, ccmat::internal_energy(mat[0]), k, j, i);
    } else {
      ubase = InternalEnergy(tm, nm1, eos, map, vu, b, k, j, i);
    }
    const bool success =
        AdvancedTemperature(troot, ubase, verbose, tflr, ru, uu, cdt, ngroups, fbnd, vr,
                            nm1, eos, map, vu, b, k, j, i);
    if (success) tm = troot;
    return success;
  }

  // Material states and energies at the start
  std::array<Real, RiotLimits::MAX_MATERIALS> rho, rhob, ubase, temp;
  for (int s = 0; s < n; ++s) {
    const int m = mat[s];
    rho[s] = vu(b, cm::rho(m), k, j, i);
    rhob[s] = vu(b, ccmat::rho(m), k, j, i);
    temp[s] = vu(b, ccrad::material_temperature(m), k, j, i);
    if constexpr (jacobi) {
      ubase[s] = vu(b, ccmat::internal_energy(m), k, j, i);
    } else {
      RiotEOS::LambdaIndexerSingleCoord lambda(vu, b, m, k, j, i);
      auto &eosm = eos(map(vu(b, ccmat::rho(m)).sparse_id) + vu(b, ccmat::rho(m)).v);
      ubase[s] =
          rhob[s] * eosm.InternalEnergyFromDensityTemperature(rho[s], temp[s], lambda);
    }
  }

  // Newton iterations
  std::array<Real, RiotLimits::MAX_MATERIALS> res, diag, scale, sig, emis, demis, dtemp;
  auto physical = [&]() -> bool {
    for (int s = 0; s < n; ++s) {
      if (!(temp[s] > tflr)) return false;
    }
    return true;
  };
  auto accept = [&]() -> bool {
    for (int s = 0; s < n; ++s) {
      vu(b, ccrad::material_temperature(mat[s]), k, j, i) = temp[s];
    }
    return true;
  };
  std::array<Real, RiotLimits::MAX_MATERIALS * RiotLimits::MAX_MATERIALS> jac;
  for (int iter = 0; iter <= ru.titer; ++iter) {
    for (int s = 0; s < n; ++s) {
      res[s] = 0.0;
      diag[s] = 0.0;
      scale[s] = 0.0;
      for (int q = 0; q < n; ++q) {
        jac[s * n + q] = 0.0;
      }
    }

    // Absorption less emission, cdt sigma_a,m,g (J_g - eps_g(T_m)), with
    // aa1 eps*_g = (aa1 / sigma_a,g) sum_q sigma_a,q,g eps_g(T_q)
    for (int gg = 0; gg < ngroups; ++gg) {
      const Real siga = vr(b, ccrad::aa(gg), k, j, i);
      if (!(siga > 0.0)) continue;
      const Real &aa1 = vr(b, ccrad::s1(gg), k, j, i);
      const Real &aa2 = vr(b, ccrad::s2(gg), k, j, i);
      const Real &aa3 = vr(b, ccrad::s3(gg), k, j, i);
      Real esum = 0.0;
      for (int s = 0; s < n; ++s) {
        sig[s] = vu(b, ccrad::rad_absorption(ngroups * mat[s] + gg), k, j, i);
        emis[s] = Emissivity(gg, temp[s], fbnd, ngroups, uu);
        demis[s] = EmissivityDT(gg, temp[s], emis[s], fbnd, ngroups, uu);
        esum += sig[s] * emis[s];
      }
      const Real gam = aa1 * aa3 / siga;
      const Real jj = gam * esum + aa2 * aa3;
      for (int s = 0; s < n; ++s) {
        const Real cs = cdt * sig[s];
        res[s] += cs * (jj - emis[s]);
        scale[s] += cs * (std::abs(jj) + emis[s]);
        diag[s] += cs * demis[s];
        for (int q = 0; q < n; ++q) {
          jac[s * n + q] += cs * gam * sig[q] * demis[q];
        }
      }
    }

    // Energy change
    for (int s = 0; s < n; ++s) {
      // The same EOS (phase) and lambda as InternalEnergy and Closure::DepositEnergy
      RiotEOS::LambdaIndexerSingleCoord lambda(vu, b, mat[s], k, j, i);
      auto &eosm =
          eos(map(vu(b, ccmat::rho(mat[s])).sparse_id) + vu(b, ccmat::rho(mat[s])).v);
      const Real cc =
          rhob[s] * eosm.InternalEnergyFromDensityTemperature(rho[s], temp[s], lambda);
      const Real cv = eosm.SpecificHeatFromDensityTemperature(rho[s], temp[s], lambda);
      res[s] += ubase[s] - cc;
      scale[s] += std::abs(ubase[s]) + std::abs(cc);
      diag[s] += rhob[s] * cv;
      jac[s * n + s] -= diag[s];
    }

    // Every residual at round-off
    bool roundoff = true;
    for (int s = 0; s < n; ++s) {
      roundoff = roundoff && (std::abs(res[s]) <= 64.0 * eps * scale[s]);
    }
    if (roundoff) {
      if (iter == 0 || physical()) return accept();
      if (verbose) PARTHENON_WARN("Radiation material temperatures unphysical!");
      return false;
    }

    // Newton step: Gaussian elimination of jac dtemp = -res without pivoting
    for (int s = 0; s < n; ++s) {
      dtemp[s] = -res[s];
    }
    for (int p = 0; p < n; ++p) {
      const Real piv = jac[p * n + p];
      if (piv == 0.0) {
        if (verbose) PARTHENON_WARN("Radiation material temperatures singular!");
        return false;
      }
      for (int r = p + 1; r < n; ++r) {
        const Real f = jac[r * n + p] / piv;
        for (int c = p + 1; c < n; ++c) {
          jac[r * n + c] -= f * jac[p * n + c];
        }
        dtemp[r] -= f * dtemp[p];
      }
    }
    for (int p = n - 1; p >= 0; --p) {
      for (int c = p + 1; c < n; ++c) {
        dtemp[p] -= jac[p * n + c] * dtemp[c];
      }
      dtemp[p] /= jac[p * n + p];
    }

    // Convergence test on the Newton step, which is then taken
    bool converged = true;
    for (int s = 0; s < n; ++s) {
      converged = converged && (std::abs(dtemp[s]) <= ru.tol * temp[s]);
    }
    if (converged) {
      for (int s = 0; s < n; ++s) {
        temp[s] += dtemp[s];
      }
      if (physical()) return accept();
      if (verbose) PARTHENON_WARN("Radiation material temperatures unphysical!");
      return false;
    }
    if (iter == ru.titer) break;

    // Halve the step until every temperature that falls stays above tflr
    Real lam = 1.0;
    bool admissible = false;
    for (int h = 0; h < 64 && !admissible; ++h, lam *= 0.5) {
      admissible = true;
      for (int s = 0; s < n; ++s) {
        admissible = admissible && (dtemp[s] >= 0.0 || temp[s] + lam * dtemp[s] > tflr);
      }
      if (admissible) {
        for (int s = 0; s < n; ++s) {
          temp[s] += lam * dtemp[s];
        }
      }
    }
    if (!admissible) {
      if (verbose) PARTHENON_WARN("Radiation material temperatures unphysical!");
      return false;
    }
  }
  if (verbose) PARTHENON_WARN("Radiation material temperatures cannot converge!");
  return false;
}

//----------------------------------------------------------------------------------------
//! \fn int GetBoundaryPackDescriptorMap
//! \brief Returns a map of pack descriptors to be used with boundary conditions.
template <class... var_ts>
using map_bc_pack_descriptor_t =
    std::unordered_map<bool, typename SparsePack<var_ts...>::Descriptor>;

template <class... var_ts>
map_bc_pack_descriptor_t<var_ts...>
GetBoundaryPackDescriptorMap(std::shared_ptr<MeshBlockData<Real>> &rc) {
  using namespace parthenon;
  map_bc_pack_descriptor_t<var_ts...> my_map;
  std::vector<parthenon::MetadataFlag> flags{parthenon::Metadata::FillGhost};
  std::set<PDOpt> opts{PDOpt::Coarse};
  my_map.emplace(
      std::make_pair(true, MakePackDescriptor<var_ts...>(rc.get(), flags, opts)));
  my_map.emplace(std::make_pair(false, MakePackDescriptor<var_ts...>(rc.get(), flags)));
  return my_map;
}

//----------------------------------------------------------------------------------------
//! \fn  void SetMomentsMesh
//! \brief
inline void SetMomentsMesh(Mesh *pm, ParameterInput *pin, SimTime &tm) {
  namespace ccrad = cell_variables::cell_averaged::rad;

  auto md = pm->mesh_data.Get().get();
  auto &resolved_pkgs = pm->resolved_packages;
  static auto desc =
      MakePackDescriptor<ccrad::intensity, ccrad::moments>(resolved_pkgs.get());
  auto v = desc.GetPack(md);
  if (v.GetMaxNumberOfVars() == 0) return;

  const auto rad_pkg = GetRadPackage(pm->packages);
  const auto agrid = GetAngularGridArrays(rad_pkg);
  const auto wt = agrid.weights;
  const int ngroups = rad_pkg->Param<int>("ngroups");
  const int nangles = rad_pkg->Param<int>("nangles");

  // Compute moments (currently only the radiation energy density)
  auto idx_space = RiotFlatLoop::GetIndexSpace(IndexDomain::interior, v.GetNBlocks(), md);
  RiotFlatLoop::four_d(
      "SetMoments", idx_space,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        for (int gg = 0; gg < ngroups; ++gg) {
          v(b, ccrad::moments(gg), k, j, i) = 0.0;
          for (int aa = 0; aa < nangles; ++aa) {
            const int n = GAI(nangles, gg, aa);
            v(b, ccrad::moments(gg), k, j, i) +=
                v(b, ccrad::intensity(n), k, j, i) * wt(aa);
          }
        }
      });
}

#endif // RADIATION_TRANSPORT_TRANSPORT_UTILS_TRANSPORT_UTILS_HPP_
