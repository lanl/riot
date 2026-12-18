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
# Regression test for the Righi-Leduc effect of the generalized Ohm's law in fully
# ionized hydrogen (inputs/mhd/righi_leduc.py), the heat flux -kappa_wedge bhat x grad
# T_e of the braginskii electron conduction, in B = B0 (1 + delta sin(2 pi x)) z at
# T = T0 (1 + epsilon sin(2 pi y)). Its divergence is that of the advective flux T_e u of
# u = -curl(kappa_wedge bhat), upwinded, with righi_leduc = kappa_wedge bhat from the
# output:
#  - righi_leduc, righi_leduc_64: the electron energy change of a short step, less that
#    of a control run without the flux, matches the divergence of the upwinded flux,
#    reproduced here, up to the conduction of the change, and converges at first order
#    to the continuum rate -d_x kappa_wedge d_y T.
#  - righi_leduc_long: steps at the timestep of the package, which is the Righi-Leduc
#    limit cfl 2 V rho c_ve / sum_f |u_f| A_f, keep T_e within its initial range, as do
#    those of righi_leduc_smr_long with static refinement.
#  - righi_leduc_smr_uniform: a uniform T_e with static refinement is unchanged, since
#    the edge w is corrected at fine-coarse boundaries.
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
# A static refinement of the centre, with a multigrid level below the root grid
SMR = [
    "parthenon/meshblock/nx1=8",
    "parthenon/meshblock/nx2=8",
    "parthenon/mesh/refinement=static",
    "parthenon/static_refinement0/x1min=0.3",
    "parthenon/static_refinement0/x1max=0.6",
    "parthenon/static_refinement0/x2min=0.3",
    "parthenon/static_refinement0/x2max=0.6",
    "parthenon/static_refinement0/level=1",
    "parthenon/mesh/base_block_coarsenings=1",
]
# (problem_id, generator arguments, input overrides). The first run decides whether the
# build is UniformCartesian.
LONG = ["--nsteps", "0", "--tlim", "2.0e-8"]
RUNS = [
    ("righi_leduc", [], []),
    ("righi_leduc_control", ["--no_righi_leduc"], []),
    ("righi_leduc_64", ["--nx", "64"], []),
    ("righi_leduc_64_control", ["--nx", "64", "--no_righi_leduc"], []),
    ("righi_leduc_long", LONG, []),
    ("righi_leduc_smr_long", LONG, SMR),
    ("righi_leduc_smr_uniform", ["--epsilon", "0"], SMR),
]
# Defaults of the generator
B0 = 1.5e4
DELTA = 0.5
TEMP = 1.0e7
EPSILON = 1.0e-3
RHO = 1.0e-3
CFL = 0.4
# Boltzmann constant and atomic mass unit (cgs)
KB = 1.380649e-16
AMU = 1.66053906660e-24
# Max |dE_e - discrete prediction| over max |dE_e| of the step, measured 4.2e-5, the
# conduction of the change
MAX_DISCRETE_ERR = 2.0e-4
# Max |dE_e / dt - continuum| over max |continuum| at 32^2, measured 9.9e-2 (4.9e-2 at
# 64^2, the first order error of the upwinding, dx k / 2), and the min order of
# convergence, measured 1.0
MAX_CONTINUUM_ERR = 0.12
MIN_ORDER = 0.9
# Max |dt / (cfl advection time) - 1| of the first step of the long run, measured 7e-8
MAX_DT_ERR = 1.0e-3
# Max overshoot of T_e beyond its initial range, over the range, of the long runs,
# measured < 0 (a monotone upwind scheme)
MAX_OVERSHOOT = 1.0e-12
# Max |T_e / T - 1| of a uniform T_e with mesh refinement, measured 0 (7e-7 without the
# correction of the edge w at fine-coarse boundaries)
MAX_UNIFORM_CHANGE = 1.0e-14
# Max |dE / E| of the total energy, measured 0, and max |du_ion| over the mean ion
# energy, measured 3e-15
MAX_ENERGY_ERR = 1.0e-14
MAX_ION_ERR = 1.0e-13


def run_one(problem_id, generator_args, overrides):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/righi_leduc.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(
        nranks,
        "mhd/righi_leduc.rin",
        ["parthenon/job/problem_id=" + problem_id] + overrides,
    )


def cartesian(problem_id):
    """Whether the build is UniformCartesian, from the first output of problem_id"""
    data = phdf("build/src/" + problem_id + ".out1.00000.phdf")
    return data.Coordinates == "UniformCartesian"


# Run riot
def run(**kwargs):
    for n, (problem_id, generator_args, overrides) in enumerate(RUNS):
        run_one(problem_id, generator_args, overrides)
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


def total(data, var):
    """The volume integral of var over the unit square, of any mesh"""
    q = data.Get(var, flatten=False)
    vol = (data.x[:, 1] - data.x[:, 0]) * (data.y[:, 1] - data.y[:, 0])
    return (q.reshape(q.shape[0], -1).sum(axis=1) * vol).sum()


def face_velocity(wz, dx):
    """u = -curl w on the x and y faces (low side of each cell) from the z component of
    w in the cells, with w on the z edges the mean of the four cells sharing them"""
    w = 0.25 * (
        wz + np.roll(wz, 1, axis=0) + np.roll(wz, 1, axis=1) + np.roll(wz, 1, (0, 1))
    )
    ux = -(np.roll(w, -1, axis=0) - w) / dx
    uy = (np.roll(w, -1, axis=1) - w) / dx
    return ux, uy


def discrete_change(wz, tele, dx, dt):
    """-dt div(T_e u) of the step, with T_e upwind of the faces"""
    ux, uy = face_velocity(dt * wz, dx)
    fx = ux * np.where(ux > 0.0, np.roll(tele, 1, axis=1), tele)
    fy = uy * np.where(uy > 0.0, np.roll(tele, 1, axis=0), tele)
    return -((np.roll(fx, -1, axis=1) - fx) + (np.roll(fy, -1, axis=0) - fy)) / dx


def continuum_rate(wz, b_cell, dx):
    """-d_x kappa_wedge d_y T, with kappa_wedge(B) at T0 a smooth fit of the column means
    of the cell values, which are those at T0 up to O(epsilon^2)"""
    k = 2.0 * np.pi
    x = (np.arange(wz.shape[1]) + 0.5) * dx
    b = B0 * (1.0 + DELTA * np.sin(k * x))
    db = B0 * DELTA * k * np.cos(k * x)
    fit = np.polynomial.Polynomial.fit(
        np.log(b_cell.mean(axis=0)), np.log(wz.mean(axis=0)), 6
    )
    dkappa = np.exp(fit(np.log(b))) / b * fit.deriv()(np.log(b)) * db
    dtemp = TEMP * EPSILON * k * np.cos(k * x)
    return -dkappa[None, :] * dtemp[:, None]


def advection_time(wz, dx):
    """min of 2 V rho c_ve / sum_f |u_f| A_f, with rho c_ve = 3/2 k_B n_e of hydrogen of
    the unit mean atomic mass of the deck"""
    ux, uy = face_velocity(wz, dx)
    out = (
        np.abs(ux)
        + np.abs(np.roll(ux, -1, axis=1))
        + np.abs(uy)
        + np.abs(np.roll(uy, -1, axis=0))
    )
    return (2.0 * dx * 1.5 * KB * RHO / AMU / out).min()


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    if not cartesian(RUNS[0][0]):
        logger.warning("Skipping " + __name__ + " outside a UniformCartesian build")
        return True
    analyze_status = True
    continuum = {}
    for problem_id, args, overrides in RUNS:
        base = "build/src/" + problem_id + ".out1."
        data0 = phdf(base + "00000.phdf")
        data = phdf(base + "final.phdf")
        hst = riot.history(problem_id)
        if any(np.isnan(c).any() for c in hst.values()):
            logger.warning(problem_id + ": NaN encountered")
            analyze_status = False
            continue

        e0 = total(data0, "c.c.bulk.total_material_energy")
        de = abs(total(data, "c.c.bulk.total_material_energy") - e0) / e0
        ion0 = data0.Get("c.c.bulk.internal_energy") - data0.Get(
            "c.c.bulk.electron_internal_energy"
        )
        ion1 = data.Get("c.c.bulk.internal_energy") - data.Get(
            "c.c.bulk.electron_internal_energy"
        )
        dion = np.abs(ion1 - ion0).max() / ion0.mean()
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

        tele0 = data0.Get("c.c.bulk.electron_temperature")
        tele = data.Get("c.c.bulk.electron_temperature")
        if problem_id == "righi_leduc_smr_uniform":
            change = np.abs(tele / TEMP - 1.0).max()
            logger.debug("{0}: max T_e change {1:g}".format(problem_id, change))
            if not change <= MAX_UNIFORM_CHANGE:
                logger.warning("{0}: T_e changed by {1:g}".format(problem_id, change))
                analyze_status = False
            continue
        if problem_id.endswith("_long"):
            span = tele0.max() - tele0.min()
            over = max(tele.max() - tele0.max(), tele0.min() - tele.min()) / span
            logger.debug(
                "{0}: {1} steps, T_e beyond its range by {2:g}".format(
                    problem_id, len(hst["dt"]) - 1, over
                )
            )
            if not (np.isfinite(tele).all() and over <= MAX_OVERSHOOT):
                logger.warning(
                    "{0}: T_e leaves its initial range by {1:g}".format(
                        problem_id, over
                    )
                )
                analyze_status = False
        if problem_id == "righi_leduc_long":
            # The coefficient of the initial state, at unit timestep, from the estimate
            # of the first step
            w0, dx = grid(data0, "gol.righi_leduc")
            dt_err = abs(hst["dt"][0] / (CFL * advection_time(w0[2], dx)) - 1.0)
            logger.debug("{0}: dt error {1:g}".format(problem_id, dt_err))
            if not dt_err <= MAX_DT_ERR:
                logger.warning(
                    "{0}: dt differs from the Righi-Leduc limit by {1:g}".format(
                        problem_id, dt_err
                    )
                )
                analyze_status = False
        if problem_id.endswith("_control") or problem_id.endswith("_long"):
            continue

        # The change of the flux, less that of the control. The coefficient in the
        # output is at unit timestep, from the estimate after the step.
        control = phdf("build/src/" + problem_id + "_control.out1.final.phdf")
        uec, _ = grid(control, "c.c.bulk.electron_internal_energy")
        ue1, dx = grid(data, "c.c.bulk.electron_internal_energy")
        tele0, _ = grid(data0, "c.c.bulk.electron_temperature")
        w, _ = grid(data, "gol.righi_leduc")
        b1, _ = grid(data, "c.c.bulk.bfield")
        dt = hst["time"][1] - hst["time"][0]
        change = ue1[0] - uec[0]
        pred = discrete_change(w[2], tele0[0], dx, dt)
        err = np.abs(change - pred).max() / np.abs(change).max()
        cont = continuum_rate(w[2], b1[2], dx)
        continuum[w.shape[2]] = np.abs(change / dt - cont).max() / np.abs(cont).max()
        logger.debug(
            "{0}: discrete error {1:g}, continuum error {2:g}".format(
                problem_id, err, continuum[w.shape[2]]
            )
        )
        if not err <= MAX_DISCRETE_ERR:
            logger.warning(
                "{0}: discrete error {1:g} > {2:g}".format(
                    problem_id, err, MAX_DISCRETE_ERR
                )
            )
            analyze_status = False
        if w.shape[2] == 32 and not continuum[32] <= MAX_CONTINUUM_ERR:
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
