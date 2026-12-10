#ifndef IONIZATION_CONDUCTION_REFINEMENT_HPP_
#define IONIZATION_CONDUCTION_REFINEMENT_HPP_

#include <prolong_restrict/pr_ops.hpp>

namespace Ionization {

struct ProlongateConductionBoundary {
  static constexpr bool OperationRequired(parthenon::TopologicalElement fine,
                                          parthenon::TopologicalElement coarse) {
    return fine == parthenon::TopologicalElement::CC && fine == coarse;
  }

  template <int DIM,
            parthenon::TopologicalElement element = parthenon::TopologicalElement::CC,
            parthenon::TopologicalElement = parthenon::TopologicalElement::CC,
            class Coarse, class Fine>
  KOKKOS_FORCEINLINE_FUNCTION static void
  Do(const int l, const int m, const int n, const int k, const int j, const int i,
     const parthenon::IndexRange &ckb, const parthenon::IndexRange &cjb,
     const parthenon::IndexRange &cib, const parthenon::IndexRange &kb,
     const parthenon::IndexRange &jb, const parthenon::IndexRange &ib,
     const parthenon::Coordinates_t &coords,
     const parthenon::Coordinates_t &coarse_coords, Coarse *pcoarse, Fine *pfine) {
    using namespace parthenon;
    using namespace parthenon::refinement_ops;
    static_assert(element == TopologicalElement::CC);

    auto &coarse = *pcoarse;
    auto &fine = *pfine;
    const int fi = (DIM > 0) ? (i - cib.s) * 2 + ib.s : ib.s;
    const int fj = (DIM > 1) ? (j - cjb.s) * 2 + jb.s : jb.s;
    const int fk = (DIM > 2) ? (k - ckb.s) * 2 + kb.s : kb.s;
    const bool normal_x1 = DIM > 0 && (fi + 1 < ib.s || fi > ib.e);
    const bool normal_x2 = DIM > 1 && (fj + 1 < jb.s || fj > jb.e);
    const bool normal_x3 = DIM > 2 && (fk + 1 < kb.s || fk > kb.e);
    const Real center = coarse(0, l, m, n, k, j, i);

    Real dx1fm = 0.0, dx1fp = 0.0, gx1 = 0.0;
    if constexpr (DIM > 0) {
      Real dxm, dxp, gm, gp;
      util::GetGridSpacings<1, element>(coords, coarse_coords, cib, ib, i, fi, &dxm,
                                        &dxp, &dx1fm, &dx1fp);
      gx1 = normal_x1 ? 0.0
                      : util::GradMinMod(center, coarse(0, l, m, n, k, j, i - 1),
                                         coarse(0, l, m, n, k, j, i + 1), dxm, dxp,
                                         gm, gp);
    }

    Real dx2fm = 0.0, dx2fp = 0.0, gx2 = 0.0;
    if constexpr (DIM > 1) {
      Real dxm, dxp, gm, gp;
      util::GetGridSpacings<2, element>(coords, coarse_coords, cjb, jb, j, fj, &dxm,
                                        &dxp, &dx2fm, &dx2fp);
      gx2 = normal_x2 ? 0.0
                      : util::GradMinMod(center, coarse(0, l, m, n, k, j - 1, i),
                                         coarse(0, l, m, n, k, j + 1, i), dxm, dxp,
                                         gm, gp);
    }

    Real dx3fm = 0.0, dx3fp = 0.0, gx3 = 0.0;
    if constexpr (DIM > 2) {
      Real dxm, dxp, gm, gp;
      util::GetGridSpacings<3, element>(coords, coarse_coords, ckb, kb, k, fk, &dxm,
                                        &dxp, &dx3fm, &dx3fp);
      gx3 = normal_x3 ? 0.0
                      : util::GradMinMod(center, coarse(0, l, m, n, k - 1, j, i),
                                         coarse(0, l, m, n, k + 1, j, i), dxm, dxp,
                                         gm, gp);
    }

    fine(0, l, m, n, fk, fj, fi) =
        center - gx1 * dx1fm - gx2 * dx2fm - gx3 * dx3fm;
    if constexpr (DIM > 0)
      fine(0, l, m, n, fk, fj, fi + 1) =
          center + gx1 * dx1fp - gx2 * dx2fm - gx3 * dx3fm;
    if constexpr (DIM > 1) {
      fine(0, l, m, n, fk, fj + 1, fi) =
          center - gx1 * dx1fm + gx2 * dx2fp - gx3 * dx3fm;
      fine(0, l, m, n, fk, fj + 1, fi + 1) =
          center + gx1 * dx1fp + gx2 * dx2fp - gx3 * dx3fm;
    }
    if constexpr (DIM > 2) {
      fine(0, l, m, n, fk + 1, fj, fi) =
          center - gx1 * dx1fm - gx2 * dx2fm + gx3 * dx3fp;
      fine(0, l, m, n, fk + 1, fj, fi + 1) =
          center + gx1 * dx1fp - gx2 * dx2fm + gx3 * dx3fp;
      fine(0, l, m, n, fk + 1, fj + 1, fi) =
          center - gx1 * dx1fm + gx2 * dx2fp + gx3 * dx3fp;
      fine(0, l, m, n, fk + 1, fj + 1, fi + 1) =
          center + gx1 * dx1fp + gx2 * dx2fp + gx3 * dx3fp;
    }
  }
};

} // namespace Ionization

#endif // IONIZATION_CONDUCTION_REFINEMENT_HPP_
