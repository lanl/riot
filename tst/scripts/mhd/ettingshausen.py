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
# Regression test for the Ettingshausen effect of the generalized Ohm's law in fully
# ionized hydrogen (inputs/mhd/ettingshausen.py), the heat flux q = -nu T_e B x J of the
# electron conduction, with nu = (beta_wedge / x_e) k_B tau_e / m_e from the output, in
# B = B0 (1 + delta sin(2 pi x)) z at uniform T_e:
#  - ettingshausen, ettingshausen_64: the electron energy change of a short step matches
#    the divergence of the face mean of the cell flux, reproduced here, up to the
#    conduction of the heated cells, and converges at second order to the continuum
#    rate d_x(T_e nu d_x(B^2 / 2)). The heat flows down the magnetic pressure gradient,
#    so the electrons heat where the field is weakest.
#  - ettingshausen_long: twenty steps of 5e-4, where conduction balances the flux, stay
#    finite and near the initial temperature.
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
    ("ettingshausen", []),
    ("ettingshausen_64", ["--nx", "64"]),
    ("ettingshausen_long", ["--tlim", "1.0e-2", "--nsteps", "20"]),
]
# Defaults of the generator
B0 = 1.5e4
DELTA = 0.5
TEMP = 1.0e7
# Max |dE_e - discrete prediction| over max |dE_e| of the step, measured 1.6e-5 (1.6e-4
# at a ten times longer step), the conduction of the heated cells
MAX_DISCRETE_ERR = 1.0e-4
# Max |dE_e / dt - continuum| over max |continuum| at 32^2, measured 1.4e-2 (3.4e-3 at
# 64^2), and the min order of convergence, measured 2.0
MAX_CONTINUUM_ERR = 2.0e-2
MIN_ORDER = 1.8
# Max |T_e / T - 1| of the long run, measured 4.4e-5
MAX_LONG_CHANGE = 1.0e-3
# Max |dE / E| of the total energy, measured 4e-16, and max |du_ion| over the mean ion
# energy, measured 1e-15
MAX_ENERGY_ERR = 1.0e-14
MAX_ION_ERR = 1.0e-13


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/ettingshausen.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(
        nranks, "mhd/ettingshausen.rin", ["parthenon/job/problem_id=" + problem_id]
    )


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
    dx = data.x[0, 1] - data.x[0, 0]
    nx = int(round(1.0 / dx))
    out = np.zeros((q.shape[1], nx, nx))
    for b in range(q.shape[0]):
        i = np.floor(data.x[b] / dx).astype(int)
        j = np.floor(data.y[b] / dx).astype(int)
        out[:, j[:, None], i[None, :]] = q[b, :, 0]
    return out, dx


def discrete_change(nu, tele, bz, dx, dt):
    """-dt div q of the step, with q_x = -T_e nu B_z d_x B_z on the faces the mean of the
    two cells, from the centred current J_y = -d_x B_z"""
    flux = (
        tele * nu * bz * (np.roll(bz, -1, axis=1) - np.roll(bz, 1, axis=1)) / (2 * dx)
    )
    face = -0.5 * (flux + np.roll(flux, 1, axis=1))
    return -dt * (np.roll(face, -1, axis=1) - face) / dx


def continuum_rate(nu, b_initial, dx):
    """d_x(T nu d_x(B^2 / 2)) of the cells, with nu(B) a smooth fit of the cell values"""
    k = 2.0 * np.pi
    x = (np.arange(nu.shape[1]) + 0.5) * dx
    b = B0 * (1.0 + DELTA * np.sin(k * x))
    db = B0 * DELTA * k * np.cos(k * x)
    d2b = -B0 * DELTA * k * k * np.sin(k * x)
    fit = np.polynomial.Polynomial.fit(np.log(b_initial[0]), np.log(nu[0]), 6)
    nu_c = np.exp(fit(np.log(b)))
    dnu_db = nu_c / b * fit.deriv()(np.log(b))
    return TEMP * (dnu_db * db * b * db + nu_c * (db * db + b * d2b))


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
        ue1, dx = grid(data, "c.c.bulk.electron_internal_energy")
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

        tele, _ = grid(data, "c.c.bulk.electron_temperature")
        if problem_id == "ettingshausen_long":
            change = np.abs(tele / TEMP - 1.0).max()
            logger.debug("{0}: max T_e change {1:g}".format(problem_id, change))
            if not (np.isfinite(tele).all() and change <= MAX_LONG_CHANGE):
                logger.warning("{0}: T_e changed by {1:g}".format(problem_id, change))
                analyze_status = False
            continue

        # The coefficient is set during the step, so from the final output, as is T_e,
        # the iterate of the flux
        nu, _ = grid(data, "c.c.bulk.nernst_coefficient")
        b0, _ = grid(data0, "c.c.bulk.bfield")
        b1, _ = grid(data, "c.c.bulk.bfield")
        dt = hst["time"][1] - hst["time"][0]
        change = ue1[0] - ue0[0]
        pred = discrete_change(nu[0], tele[0], b1[2], dx, dt)
        err = np.abs(change - pred).max() / np.abs(change).max()
        # Heated where the field is weakest, cooled where it is strongest
        weak = np.argmin(b0[2, 0])
        strong = np.argmax(b0[2, 0])
        down = (change[:, weak] > 0.0).all() and (change[:, strong] < 0.0).all()
        rate = change / dt
        cont = continuum_rate(nu[0], b0[2], dx)
        continuum[tele.shape[1]] = np.abs(rate - cont).max() / np.abs(cont).max()
        logger.debug(
            "{0}: discrete error {1:g}, continuum error {2:g}, down the magnetic "
            "pressure gradient {3}".format(
                problem_id, err, continuum[tele.shape[1]], down
            )
        )
        if not err <= MAX_DISCRETE_ERR:
            logger.warning(
                "{0}: discrete error {1:g} > {2:g}".format(
                    problem_id, err, MAX_DISCRETE_ERR
                )
            )
            analyze_status = False
        if not down:
            logger.warning(
                problem_id + ": heat does not flow down the magnetic pressure gradient"
            )
            analyze_status = False
        if tele.shape[1] == 32 and not continuum[32] <= MAX_CONTINUUM_ERR:
            logger.warning(
                "{0}: continuum error {1:g} > {2:g}".format(
                    problem_id, continuum[32], MAX_CONTINUUM_ERR
                )
            )
            analyze_status = False

    if 32 in continuum and 64 in continuum:
        order = np.log2(continuum[32] / continuum[64])
        logger.debug("Order of the rate in dx {0:g}".format(order))
        if not order >= MIN_ORDER:
            logger.warning("Order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False
    return analyze_status
