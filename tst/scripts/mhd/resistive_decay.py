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
# Regression test based on the resistive decay of a periodic force-free (curl B = B)
# field. The flow stays at rest and the magnetic energy decays as exp(-2 eta t). Checks
# the decay against the exact rate, its convergence under refinement, a run with mesh
# refinement (resistive EMF flux correction at fine/coarse boundaries), and that div B
# stays at round-off. The periodic runs also check that the total energy, with its
# resistive Poynting flux, is conserved to round-off. Only meaningful in a UniformCartesian build; skipped otherwise.
#
# The implicit (backward Euler) step is checked at the same eta against the explicit
# run, and at eta dt / dx^2 ~ 20 against the backward Euler decay of the discrete
# field, prod_n (1 + eta lam dt_n)^-2 with lam = (sin(dx / 2) / (dx / 2))^2 the
# eigenvalue of the discrete curl curl. Those runs also bound the iterations of the
# solver, uniform and with mesh refinement, with and without base block coarsening.

# Modules
import logging
import os
import numpy as np
import scripts.utils.riot as riot
from phdf import phdf

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
TLIM = 2.0
ETA = 0.05
# (problem_id, generator arguments, max |ME/ME0 - exact|). Measured errors are 1.8e-3
# (32^2), 1.2e-4 (64^2) and 9.6e-4 (32^2 in 8^2 blocks, 12 of 16 refined once).
# The AMR run uses 8^2 blocks: with 16^2 blocks every block refines, giving a uniform
# 64^2 mesh without fine/coarse boundaries.
RUNS = [
    ("resistive_decay_32", ["--nx", "32"], 4.0e-3),
    ("resistive_decay_64", ["--nx", "64"], 3.0e-4),
    ("resistive_decay_amr", ["--nx", "32", "--nblock", "8", "--amr"], 2.0e-3),
]
# Measured order between 32^2 and 64^2 is 3.9
MIN_ORDER = 2.0

# The implicit run at ETA differs from the explicit one by the backward Euler error
# t eta^2 dt, measured 4.4e-5
IMPLICIT = ("resistive_decay_implicit_32", ["--nx", "32", "--implicit"])
MAX_IMPLICIT_DIFF = 1.0e-4
STIFF_ETA = 50.0
STIFF_TLIM = 0.05
# (problem_id, generator arguments, max solver iterations). Measured maxima are 4, 6 and
# 9. The history is written every cycle to get each dt.
STIFF_RUNS = [
    ("resistive_decay_stiff_64", ["--nx", "64"], 6),
    (
        "resistive_decay_stiff_amr",
        ["--nx", "32", "--nblock", "8", "--amr", "--base_block_coarsenings", "1"],
        8,
    ),
    ("resistive_decay_stiff_amr_bbc0", ["--nx", "32", "--nblock", "8", "--amr"], 12),
]
# Measured |E/E0 - 1| of the total energy is at most 4.4e-16, and 1e-4 when the
# Poynting flux was written to the wrong flux elements
MAX_ENERGY_ERR = 1.0e-13
# Measured |ME/ME0 / backward Euler - 1| on the uniform grid is 3.3e-6. With mesh
# refinement the decay lies between the predictions for dx of the coarse and fine cells.
MAX_STIFF_ERR = 1.0e-4


def run_one(problem_id, generator_args, arguments=[]):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/resistive_decay.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    arguments = ["parthenon/job/problem_id=" + problem_id] + arguments
    riot.mpirun(nranks, "mhd/resistive_decay.rin", arguments)


# Run riot
def run(**kwargs):
    decay = ["--eta", str(ETA), "--tlim", str(TLIM)]
    for problem_id, generator_args, _ in RUNS + [IMPLICIT + (None,)]:
        run_one(problem_id, generator_args + decay)
    stiff = ["--implicit", "--eta", str(STIFF_ETA), "--tlim", str(STIFF_TLIM)]
    every_cycle = ["parthenon/output0/dt=-1", "parthenon/output0/dn=1"]
    for problem_id, generator_args, _ in STIFF_RUNS:
        run_one(problem_id, generator_args + stiff, every_cycle)


def total_energy(path):
    data = phdf(path)
    energy = data.Get("c.c.bulk.total_material_energy", flatten=False)
    vol = (
        np.diff(data.xf)[:, None, None, :]
        * np.diff(data.yf)[:, None, :, None]
        * np.diff(data.zf)[:, :, None, None]
    )
    return np.sum(energy.reshape(vol.shape) * vol)


def backward_euler_decay(time, eta, nx):
    dx = 2.0 * np.pi / nx
    lam = (np.sin(0.5 * dx) / (0.5 * dx)) ** 2
    return np.prod((1.0 + eta * lam * np.diff(time)) ** -2.0)


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    data0 = phdf("build/src/" + RUNS[0][0] + ".out1.00000.phdf")
    if data0.Coordinates != "UniformCartesian":
        logger.warning("Skipping " + __name__ + " in a " + data0.Coordinates + " build")
        return True
    analyze_status = True
    errors = {}
    for problem_id, _, max_err in RUNS:
        # time, dt, cycle, nbtotal, ME, max_divB_dx
        hst = np.loadtxt("build/src/" + problem_id + ".out0.hst", ndmin=2)
        if np.isnan(hst).any():
            logger.warning(problem_id + ": NaN encountered")
            analyze_status = False
            continue
        time, nblocks, me, divb = hst[:, 0], hst[:, 3], hst[:, 4], hst[:, 5]
        if abs(time[-1] - TLIM) > 1.0e-2:
            logger.warning(
                "{0}: final history time {1:g} != {2:g}".format(
                    problem_id, time[-1], TLIM
                )
            )
            analyze_status = False
        if divb.max() > 1.0e-12:
            logger.warning(
                "{0}: max div B dx too large: {1:g}".format(problem_id, divb.max())
            )
            analyze_status = False
        err = abs(me[-1] / me[0] - np.exp(-2.0 * ETA * time[-1]))
        errors[problem_id] = err
        if err > max_err:
            logger.warning(
                "{0}: magnetic energy decay error {1:g} > {2:g}".format(
                    problem_id, err, max_err
                )
            )
            analyze_status = False
        # 32^2 in 8^2 blocks is 16 root blocks, or 64 blocks if all are refined
        if "amr" in problem_id and not (16 < nblocks.max() < 64):
            logger.warning(
                "{0}: {1:g} blocks; expected partial refinement".format(
                    problem_id, nblocks.max()
                )
            )
            analyze_status = False
    if RUNS[0][0] in errors and RUNS[1][0] in errors:
        order = np.log2(errors[RUNS[0][0]] / errors[RUNS[1][0]])
        if order < MIN_ORDER:
            logger.warning("Convergence order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False

    # time, dt, cycle, nbtotal, ME, max_divB_dx, resistivity_iterations
    hst_exp = np.loadtxt("build/src/" + RUNS[0][0] + ".out0.hst", ndmin=2)
    hst_imp = np.loadtxt("build/src/" + IMPLICIT[0] + ".out0.hst", ndmin=2)
    diff = abs(
        (hst_imp[-1, 4] / hst_imp[0, 4]) / (hst_exp[-1, 4] / hst_exp[0, 4]) - 1.0
    )
    if not diff <= MAX_IMPLICIT_DIFF:
        logger.warning(
            "Implicit and explicit decay differ by {0:g} > {1:g}".format(
                diff, MAX_IMPLICIT_DIFF
            )
        )
        analyze_status = False

    for problem_id, _, _ in RUNS + [IMPLICIT + (None,)] + STIFF_RUNS:
        base = "build/src/" + problem_id + ".out1."
        err = abs(
            total_energy(base + "final.phdf") / total_energy(base + "00000.phdf") - 1
        )
        if not err <= MAX_ENERGY_ERR:
            logger.warning(
                "{0}: total energy changed by {1:g} > {2:g}".format(
                    problem_id, err, MAX_ENERGY_ERR
                )
            )
            analyze_status = False

    for problem_id, _, max_iters in STIFF_RUNS:
        hst = np.loadtxt("build/src/" + problem_id + ".out0.hst", ndmin=2)
        time, nblocks, me, divb, iters = (hst[:, c] for c in (0, 3, 4, 5, 6))
        ratio = me[-1] / me[0]
        if abs(time[-1] - STIFF_TLIM) > 1.0e-6 or np.isnan(ratio):
            logger.warning(problem_id + ": did not reach the final time")
            analyze_status = False
            continue
        if divb.max() > 1.0e-12:
            logger.warning(
                "{0}: max div B dx too large: {1:g}".format(problem_id, divb.max())
            )
            analyze_status = False
        if "amr" in problem_id:
            lo = backward_euler_decay(time, STIFF_ETA, 64) * (1.0 - MAX_STIFF_ERR)
            hi = backward_euler_decay(time, STIFF_ETA, 32) * (1.0 + MAX_STIFF_ERR)
            if not (16 < nblocks.max() < 64 and lo <= ratio <= hi):
                logger.warning(
                    "{0}: {1:g} blocks, ME/ME0 = {2:g} not in [{3:g}, {4:g}]".format(
                        problem_id, nblocks.max(), ratio, lo, hi
                    )
                )
                analyze_status = False
        else:
            err = abs(ratio / backward_euler_decay(time, STIFF_ETA, 64) - 1.0)
            if not err <= MAX_STIFF_ERR:
                logger.warning(
                    "{0}: backward Euler decay error {1:g} > {2:g}".format(
                        problem_id, err, MAX_STIFF_ERR
                    )
                )
                analyze_status = False
        if iters[1:].max() > max_iters:
            logger.warning(
                "{0}: {1:g} solver iterations > {2:d}".format(
                    problem_id, iters[1:].max(), max_iters
                )
            )
            analyze_status = False
    return analyze_status
