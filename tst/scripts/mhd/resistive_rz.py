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
# round-off, which exercises the cylindrical edge lengths and dual volumes of the
# resistive EMF including the axis. Only meaningful in a
# PARTHENON_COORDINATES=UniformCylindrical build; skipped otherwise.

# Modules
import logging
import os
import numpy as np
import scripts.utils.riot as riot
from phdf import phdf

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


# Run riot
def run(**kwargs):
    for problem_id, nr, _ in RUNS:
        logger.debug("Generating input " + __name__ + " " + problem_id)
        riot.generate(
            "mhd/resistive_rz.py",
            ["--nr", str(nr), "--eta", str(ETA), "--tlim", str(TLIM)],
        )
        # Parthenon appends to an existing history file, so remove one left by a
        # previous run in a reused build directory
        hst = "build/src/" + problem_id + ".out0.hst"
        if os.path.exists(hst):
            os.remove(hst)
        logger.debug("Runnning test " + __name__ + " " + problem_id)
        arguments = ["parthenon/job/problem_id=" + problem_id]
        riot.mpirun(nranks, "mhd/resistive_rz.rin", arguments)


# L1 error of B_phi / B0 against the exact mode over r <= R_MAX
def bphi_error(data):
    b = data.Get("c.c.bulk.bcc", flatten=False)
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
    return analyze_status
