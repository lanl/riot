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
# Regression test based on the resistive decay of an azimuthal field
# B_phi = B0 r sin(2 pi z) in cylindrical (r, z) coordinates, an exact mode that decays
# as exp(-4 pi^2 eta t). Checks B_phi against the exact solution away from the outer
# (outflow) boundary, its convergence under refinement, and that div B stays at
# round-off, which exercises the cylindrical edge lengths and control volumes of the
# resistive EMF including the axis. Only meaningful in a
# PARTHENON_COORDINATES=UniformCylindrical build; skipped otherwise.
#
# A stiff implicit (backward Euler) run of the poloidal mode, with B_r odd and B_z
# nonzero on the axis, checks that B(t) = B(0) prod_n (1 + eta lam dt_n)^-1 with
# lam = (sin(k dz / 2) / (dz / 2))^2, comparing with the initial discrete field.
#
# A field soaking into a conductor whose power law resistivity is 1e3 times below that
# of the surrounding near vacuum checks B_z in the core against the Bessel series of the
# deck, with the backward Euler decay of each mode, and that B_phi stays at round-off.

# Modules
import logging
import os
import sys
import numpy as np
import scripts.utils.riot as riot
from phdf import phdf

# The soak solution comes from the deck, which imports the riot input module
sys.path[:0] = [riot.riot_input_path, riot.singularity_path, "../inputs/mhd"]
from resistive_rz import soak_field, A_CORE

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
TLIM = 1.0
ETA = 0.02
B0 = 1.0e-2
R_MAX = 1.0
# (problem_id, number of cells in r, max L1 error of B_phi / B0 for r <= R_MAX).
# Measured errors are 6.9e-4 (nr = 64) and 1.9e-4 (nr = 128).
RUNS = [
    ("resistive_rz_64", 64, 1.5e-3),
    ("resistive_rz_128", 128, 4.0e-4),
]
# Measured order between nr = 64 and 128 is 1.8
MIN_ORDER = 1.5

# eta dt / dr^2 ~ 5. Measured L1 error of B / B0 is 1.3e-5 in 4 solver iterations. The
# history is written every cycle to get each dt.
STIFF = "resistive_rz_poloidal_stiff_64"
STIFF_ETA = 1.0
STIFF_TLIM = 0.05
MAX_STIFF_ERR = 1.0e-4
MAX_STIFF_ITERS = 6

# 50 steps to t = 1.25. Measured max error of B_z / B0 in the core is 1.2e-3 (1.1e-3 at
# contrast 1e4, 2.4e-4 at contrast 1e4 and nr = 128) in 7 solver iterations.
SOAK = "resistive_rz_soak_64"
SOAK_TLIM = 1.25
MAX_SOAK_ERR = 2.0e-3
MAX_SOAK_ITERS = 10


# Run riot
def run(**kwargs):
    stiff = ["--poloidal", "--implicit", "--eta", str(STIFF_ETA)]
    stiff += ["--tlim", str(STIFF_TLIM)]
    every_cycle = ["parthenon/output0/dt=-1", "parthenon/output0/dn=1"]
    for problem_id, generator_args, arguments in [
        (problem_id, ["--nr", str(nr), "--eta", str(ETA), "--tlim", str(TLIM)], [])
        for problem_id, nr, _ in RUNS
    ] + [
        (STIFF, ["--nr", "64"] + stiff, every_cycle),
        (SOAK, ["--nr", "64", "--soak", "--tlim", str(SOAK_TLIM)], every_cycle),
    ]:
        logger.debug("Generating input " + __name__ + " " + problem_id)
        riot.generate("mhd/resistive_rz.py", generator_args)
        # Parthenon appends to an existing history file, so remove one left by a
        # previous run in a reused build directory
        hst = "build/src/" + problem_id + ".out0.hst"
        if os.path.exists(hst):
            os.remove(hst)
        logger.debug("Runnning test " + __name__ + " " + problem_id)
        arguments = ["parthenon/job/problem_id=" + problem_id] + arguments
        riot.mpirun(nranks, "mhd/resistive_rz.rin", arguments)


# L1 error of B_phi / B0 against the exact mode over r <= R_MAX
def bphi_error(data):
    b = data.Get("c.c.bulk.bfield", flatten=False)
    err, n = 0.0, 0
    for blk, (xf, yf) in enumerate(zip(data.xf, data.yf)):
        rc = 0.5 * (xf[1:] + xf[:-1])
        zc = 0.5 * (yf[1:] + yf[:-1])
        z, r = np.meshgrid(zc, rc, indexing="ij")
        exact = (
            B0 * r * np.sin(2.0 * np.pi * z) * np.exp(-4.0 * np.pi**2 * ETA * data.Time)
        )
        mask = r <= R_MAX
        err += np.abs(b[blk, 2, 0] - exact)[mask].sum()
        n += mask.sum()
    return err / n / B0


# L1 error of B / B0 against fac B(0) over r <= R_MAX
def decay_error(data0, data, fac):
    b0 = data0.Get("c.c.bulk.bfield", flatten=False)
    b = data.Get("c.c.bulk.bfield", flatten=False)
    err, n = 0.0, 0
    for blk, xf in enumerate(data.xf):
        rc = 0.5 * (xf[1:] + xf[:-1])
        mask = np.broadcast_to(rc <= R_MAX, b[blk, 0, 0].shape)
        err += np.abs(b[blk, :, 0] - fac * b0[blk, :, 0])[:, mask].sum()
        n += mask.sum()
    return err / n / B0


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    data0 = phdf("build/src/" + RUNS[0][0] + ".out1.00000.phdf")
    if data0.Coordinates != "UniformCylindrical":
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
        if hst[:, 5].max() > 1.0e-12:
            logger.warning(
                "{0}: max div B dx too large: {1:g}".format(problem_id, hst[:, 5].max())
            )
            analyze_status = False
        data = phdf("build/src/" + problem_id + ".out1.final.phdf")
        if abs(data.Time - TLIM) > 1.0e-2:
            logger.warning(
                "{0}: final time {1:g} != {2:g}".format(problem_id, data.Time, TLIM)
            )
            analyze_status = False
        err = bphi_error(data)
        errors[problem_id] = err
        if err > max_err:
            logger.warning(
                "{0}: B_phi L1 error {1:g} > {2:g}".format(problem_id, err, max_err)
            )
            analyze_status = False
    if len(errors) == len(RUNS):
        order = np.log2(errors[RUNS[0][0]] / errors[RUNS[1][0]])
        if order < MIN_ORDER:
            logger.warning("Convergence order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False

    # time, dt, cycle, nbtotal, ME, max_divB_dx, resistivity_iterations
    hst = np.loadtxt("build/src/" + STIFF + ".out0.hst", ndmin=2)
    data0 = phdf("build/src/" + STIFF + ".out1.00000.phdf")
    data = phdf("build/src/" + STIFF + ".out1.final.phdf")
    if abs(data.Time - STIFF_TLIM) > 1.0e-6 or abs(hst[-1, 0] - STIFF_TLIM) > 1.0e-6:
        logger.warning(STIFF + ": did not reach the final time")
        return False
    dz = data.yf[0][1] - data.yf[0][0]
    lam = (np.sin(np.pi * dz) / (0.5 * dz)) ** 2
    fac = np.prod(1.0 / (1.0 + STIFF_ETA * lam * np.diff(hst[:, 0])))
    err = decay_error(data0, data, fac)
    if not err <= MAX_STIFF_ERR:
        logger.warning(
            "{0}: backward Euler decay error {1:g} > {2:g}".format(
                STIFF, err, MAX_STIFF_ERR
            )
        )
        analyze_status = False
    if hst[:, 5].max() > 1.0e-12:
        logger.warning(
            "{0}: max div B dx too large: {1:g}".format(STIFF, hst[:, 5].max())
        )
        analyze_status = False
    if hst[1:, 6].max() > MAX_STIFF_ITERS:
        logger.warning(
            "{0}: {1:g} solver iterations > {2:d}".format(
                STIFF, hst[1:, 6].max(), MAX_STIFF_ITERS
            )
        )
        analyze_status = False

    hst = np.loadtxt("build/src/" + SOAK + ".out0.hst", ndmin=2)
    data = phdf("build/src/" + SOAK + ".out1.final.phdf")
    if abs(data.Time - SOAK_TLIM) > 1.0e-6 or np.isnan(hst).any():
        logger.warning(SOAK + ": NaN or did not reach the final time")
        return False
    b = data.Get("c.c.bulk.bfield", flatten=False)
    err = 0.0
    for blk, xf in enumerate(data.xf):
        rc = 0.5 * (xf[1:] + xf[:-1])
        core = rc < A_CORE
        if not core.any():
            continue
        exact = soak_field(rc[core], data.Time, ETA, nsteps=len(hst) - 1)
        err = max(err, np.abs(b[blk, 1, 0][:, core] - exact).max() / B0)
    if not err <= MAX_SOAK_ERR:
        logger.warning("{0}: B_z error {1:g} > {2:g}".format(SOAK, err, MAX_SOAK_ERR))
        analyze_status = False
    if np.abs(b[:, 2]).max() > 1.0e-12 * B0 or hst[:, 5].max() > 1.0e-12:
        logger.warning(
            "{0}: max |B_phi| {1:g}, max div B dx {2:g}".format(
                SOAK, np.abs(b[:, 2]).max(), hst[:, 5].max()
            )
        )
        analyze_status = False
    if hst[1:, 6].max() > MAX_SOAK_ITERS:
        logger.warning(
            "{0}: {1:g} solver iterations > {2:d}".format(
                SOAK, hst[1:, 6].max(), MAX_SOAK_ITERS
            )
        )
        analyze_status = False
    return analyze_status
