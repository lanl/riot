# ========================================================================================
#  (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
#  This program was produced under U.S. Government contract 89233218CNA000001 for Los
#  Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
#  for the U.S. Department of Energy/National Nuclear Security Administration. All rights
#  in the program are reserved by Triad National Security, LLC, and the U.S. Department
#  of Energy/National Nuclear Security Administration. The Government is granted for
#  itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
#  license in this material to reproduce, prepare derivative works, distribute copies to
#  the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.

#
# Regression test for the Biermann battery of the generalized Ohm's law in fully ionized
# hydrogen at B = 0 (inputs/mhd/biermann.py):
#  - cross, cross_64: with T_e(x) and n_e(y), the field generated over the steps matches
#    t times the discrete curl of the nodal EMF of the initial state, and converges to
#    t chi k_B grad T_e x grad ln n_e at second order.
#  - affine, uniform_te: with T_e affine in ln n_e, or uniform, no field is generated, to
#    round-off.
# Every run checks that the total and ion energies are unchanged to round-off. Only
# meaningful in a UniformCartesian build; skipped otherwise.

# Modules
import logging
import os
import sys
import numpy as np
import scripts.utils.riot as riot

sys.path.insert(
    0,
    "../external/parthenon/scripts/python/packages/parthenon_tools/parthenon_tools",
)
from phdf import phdf

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
# (problem_id, generator arguments). The first run decides whether the build is
# UniformCartesian.
RUNS = [
    ("biermann_cross", ["--case", "cross"]),
    ("biermann_cross_64", ["--case", "cross", "--nx", "64"]),
    ("biermann_affine", ["--case", "affine"]),
    ("biermann_uniform_te", ["--case", "uniform_te"]),
]
# chi k_B = c k_B / (sqrt(4 pi) e), with the constants of the code
CHI_KB = 2.99792458e10 * 1.3807e-16 / (3.5449077018110318 * 4.8e-10)
# Defaults of the generator
TEMP = 1.0e7
AMP = 0.1
# Max |B_z - discrete prediction| over max |B_z|, measured 1.2e-9 (the prediction is
# of the initial T_e, which the Ohmic heating changes slightly)
MAX_DISCRETE_ERR = 1.0e-6
# Max |B_z - continuum| over max |B_z| at 32^2, measured 1.3e-2 (3.3e-3 at 64^2), and
# the min order of convergence, measured 2.0
MAX_CONTINUUM_ERR = 2.0e-2
MIN_ORDER = 1.8
# Max |B| without generation over the field scale t chi k_B T amp^2 (2 pi)^2, measured
# 6e-13 (affine) and 6e-15 (uniform_te)
MAX_ZERO_FIELD = 1.0e-10
# Max |dE / E| of the total energy, measured 0, and max |du_ion| over the mean ion
# energy, measured 2e-15
MAX_ENERGY_ERR = 1.0e-14
MAX_ION_ERR = 1.0e-13


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/biermann.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(nranks, "mhd/biermann.rin", ["parthenon/job/problem_id=" + problem_id])


def cartesian(problem_id):
    """Whether the build is UniformCartesian, from the first output of problem_id"""
    data = phdf("build/src/" + problem_id + ".out1.00000.phdf")
    return data.Coordinates == "UniformCartesian"


# Run riot
def run(**kwargs):
    for n, (problem_id, generator_args) in enumerate(RUNS):
        run_one(problem_id, generator_args)
        # The coordinates of the first run decide whether the others are meaningful
        if n == 0 and not cartesian(problem_id):
            return


def grid(data, var):
    """var on the global (y, x) grid of the periodic unit square, its components first,
    and the cell width"""
    q = data.Get(var, flatten=False)
    if q.ndim == 4:
        q = q[:, None]
    nx = int(round(1.0 / (data.x[0, 1] - data.x[0, 0])))
    out = np.zeros((q.shape[1], nx, nx))
    for b in range(q.shape[0]):
        i = np.floor(data.x[b] * nx).astype(int)
        j = np.floor(data.y[b] * nx).astype(int)
        out[:, j[:, None], i[None, :]] = q[b, :, 0]
    return out, 1.0 / nx


def discrete_rate(tele, ne, dx):
    """dB_z / dt of the nodal Biermann EMF of the cell T_e and n_e, as the code forms it"""

    def node(f):
        return 0.25 * (
            f
            + np.roll(f, 1, axis=0)
            + np.roll(f, 1, axis=1)
            + np.roll(np.roll(f, 1, axis=0), 1, axis=1)
        )

    tn = node(tele)
    ln = node(np.log(ne))
    # L E on the x edge from node (j, i) to (j, i + 1) and the y edge from (j, i) to
    # (j + 1, i)
    lex = (
        -CHI_KB * 0.5 * (tn + np.roll(tn, -1, axis=1)) * (np.roll(ln, -1, axis=1) - ln)
    )
    ley = (
        -CHI_KB * 0.5 * (tn + np.roll(tn, -1, axis=0)) * (np.roll(ln, -1, axis=0) - ln)
    )
    circ = (np.roll(ley, -1, axis=1) - ley) - (np.roll(lex, -1, axis=0) - lex)
    return -circ / dx**2


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    if not cartesian(RUNS[0][0]):
        logger.warning("Skipping " + __name__ + " outside a UniformCartesian build")
        return True
    analyze_status = True
    continuum = {}
    for problem_id, args in RUNS:
        base = "build/src/" + problem_id + ".out1."
        data0 = phdf(base + "00000.phdf")
        data = phdf(base + "final.phdf")
        hst = riot.history(problem_id)
        if any(np.isnan(c).any() for c in hst.values()):
            logger.warning(problem_id + ": NaN encountered")
            analyze_status = False
            continue

        # Uniform cells, so the totals are the means over the cells
        e0, _ = grid(data0, "c.c.bulk.total_material_energy")
        e1, _ = grid(data, "c.c.bulk.total_material_energy")
        de = abs(e1.mean() - e0.mean()) / e0.mean()
        u0, _ = grid(data0, "c.c.bulk.internal_energy")
        u1, _ = grid(data, "c.c.bulk.internal_energy")
        ue0, _ = grid(data0, "c.c.bulk.electron_internal_energy")
        ue1, _ = grid(data, "c.c.bulk.electron_internal_energy")
        dion = np.abs((u1 - ue1) - (u0 - ue0)).max() / (u0 - ue0).mean()
        logger.debug(
            "{0}: total energy change {1:g}, ion energy change {2:g}".format(
                problem_id, de, dion
            )
        )
        if not de <= MAX_ENERGY_ERR:
            logger.warning("{0}: total energy changed by {1:g}".format(problem_id, de))
            analyze_status = False
        if not dion <= MAX_ION_ERR:
            logger.warning("{0}: ion energy changed by {1:g}".format(problem_id, dion))
            analyze_status = False

        tele, dx = grid(data0, "c.c.bulk.electron_temperature")
        ne, _ = grid(data0, "c.c.bulk.electron_number_density")
        b, _ = grid(data, "c.c.bulk.bfield")
        t = hst["time"][-1] - hst["time"][0]

        if "cross" in problem_id:
            bz = b[2]
            bmax = np.abs(bz).max()
            pred = t * discrete_rate(tele[0], ne[0], dx)
            err = np.abs(bz - pred).max() / bmax
            logger.debug("{0}: discrete field error {1:g}".format(problem_id, err))
            if not err <= MAX_DISCRETE_ERR:
                logger.warning(
                    "{0}: discrete field error {1:g} > {2:g}".format(
                        problem_id, err, MAX_DISCRETE_ERR
                    )
                )
                analyze_status = False
            # t chi k_B dT/dx d ln n / dy at the cell centres
            xc = (np.arange(bz.shape[1]) + 0.5) * dx
            x, y = np.meshgrid(xc, xc)
            k = 2.0 * np.pi
            cont = (
                t
                * CHI_KB
                * TEMP
                * AMP
                * k
                * np.cos(k * x)
                * AMP
                * k
                * np.cos(k * y)
                / (1.0 + AMP * np.sin(k * y))
            )
            continuum[bz.shape[1]] = np.abs(bz - cont).max() / bmax
            logger.debug(
                "{0}: continuum error {1:g}".format(problem_id, continuum[bz.shape[1]])
            )
            if bz.shape[1] == 32 and not continuum[32] <= MAX_CONTINUUM_ERR:
                logger.warning(
                    "{0}: continuum error {1:g} > {2:g}".format(
                        problem_id, continuum[32], MAX_CONTINUUM_ERR
                    )
                )
                analyze_status = False
        else:
            scale = t * CHI_KB * TEMP * AMP**2 * (2.0 * np.pi) ** 2
            field = np.abs(b).max() / scale
            logger.debug("{0}: field {1:g}".format(problem_id, field))
            if not field <= MAX_ZERO_FIELD:
                logger.warning(
                    "{0}: field {1:g} > {2:g}".format(problem_id, field, MAX_ZERO_FIELD)
                )
                analyze_status = False

    if 32 in continuum and 64 in continuum:
        order = np.log2(continuum[32] / continuum[64])
        logger.debug("Order of the field in dx {0:g}".format(order))
        if not order >= MIN_ORDER:
            logger.warning("Order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False
    return analyze_status
