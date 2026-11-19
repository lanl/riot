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
# stays at round-off. Only meaningful in a UniformCartesian build; skipped otherwise.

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


# Run riot
def run(**kwargs):
    for problem_id, generator_args, _ in RUNS:
        logger.debug("Generating input " + __name__ + " " + problem_id)
        riot.generate(
            "mhd/resistive_decay.py",
            generator_args + ["--eta", str(ETA), "--tlim", str(TLIM)],
        )
        # Parthenon appends to an existing history file, so remove one left by a
        # previous run in a reused build directory
        hst = "build/src/" + problem_id + ".out0.hst"
        if os.path.exists(hst):
            os.remove(hst)
        logger.debug("Runnning test " + __name__ + " " + problem_id)
        arguments = ["parthenon/job/problem_id=" + problem_id]
        riot.mpirun(nranks, "mhd/resistive_decay.rin", arguments)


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
    return analyze_status
