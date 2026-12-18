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
#ifndef HYDRO_MATERIAL_FLUXES_HPP_
#define HYDRO_MATERIAL_FLUXES_HPP_

#include "riot_utils/riot_loops.hpp"

namespace Hydro {

// Upwinded on the mass flux, like the material densities. Volume fractions use a
// normalized upwind state. The energy flux here is purely advective; the closure
// exchange source distributes the work from the mixture flux.
template <parthenon::CoordinateDirection DIR, typename Pack, typename Range,
          typename Delta, typename Material, typename Bulk, typename Scratch>
KOKKOS_INLINE_FUNCTION void
SetMaterialFluxes(const Pack &v, const Range &idx_range, Delta delta, int nmat,
                  const Material &mat_minus, const Material &mat_plus,
                  const Bulk &set_bulk_minus, const Bulk &set_bulk_plus,
                  const Scratch &riemann_vel) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;
  RiotLoop::inner(idx_range, [&](const auto kji) {
    const bool left = riemann_vel(kji) >= 0.0;
    const auto up = left ? kji - delta : kji;
    const auto &mat = left ? mat_plus : mat_minus;
    const auto &bulk = left ? set_bulk_plus : set_bulk_minus;
    const Real ke =
        0.5 * (SQR(bulk(ccbulk::velocity(0), up)) + SQR(bulk(ccbulk::velocity(1), up)) +
               SQR(bulk(ccbulk::velocity(2), up)));
    Real alpha_sum = 0.0;
    for (int m = 0; m < nmat; ++m)
      alpha_sum += mat(ccmat::volume_fraction(), m, up);

    const auto [k, j, i] = idx_range.GetKJI(kji);
    const Real vel = riemann_vel(kji);
    for (int m = 0; m < nmat; ++m) {
      const Real alpha = alpha_sum > 0 ? mat(ccmat::volume_fraction(), m, up) / alpha_sum
                                       : Real(1) / nmat;
      v.flux(idx_range.block, DIR, ccmat::volume_fraction(m), k, j, i) = vel * alpha;
      const Real energy = mat(cm::internal_energy(), m, up) + mat(cm::rho(), m, up) * ke;
      v.flux(idx_range.block, DIR, ccmat::total_material_energy(m), k, j, i) =
          vel * energy;
    }
  });
}

} // namespace Hydro

#endif // HYDRO_MATERIAL_FLUXES_HPP_
