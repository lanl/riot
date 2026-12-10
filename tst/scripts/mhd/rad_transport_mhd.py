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
# Regression test for SN radiation transport with MHD: a Marshak wave into a fixed
# medium threaded by a uniform transverse field. The field is passive, so the
# temperature must match the run without a field even though B^2/2 dominates the total
# energy, and B must be unchanged with div B at round-off. Uses the Jacobi algorithm,
# since explicit SN would take ~1e8 light-limited steps to reach the final time.

# Modules
import logging
import numpy as np
import scripts.utils.riot as riot
from phdf import phdf

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
# B^2/2 ~ 1e15, about 30 times the cold internal energy density
B0 = 4.5e7
PROBLEM_ID = "rad_transport_mhd"
# Measured max |T / T(B = 0) - 1| is 0: the runs agree bitwise
MAX_T_DIFF = 1.0e-12
# The Marshak front must have heated part of the medium
MIN_T_MAX = 1.0e6


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/rad_transport_mhd.py", generator_args)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(
        nranks, "mhd/rad_transport_mhd.rin", ["parthenon/job/problem_id=" + problem_id]
    )


# Run riot
def run(**kwargs):
    run_one(PROBLEM_ID + "_b0", [])
    run_one(PROBLEM_ID, ["--b0", str(B0)])


def load(problem_id):
    data = phdf("build/src/" + problem_id + ".out1.final.phdf")
    temp = data.Get("c.c.bulk.temperature", False)
    bfield = data.Get("c.c.bulk.bfield", False)
    divb = data.Get("c.c.bulk.divb", False)
    return temp, bfield, divb


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    analyze_status = True
    temp0, _, _ = load(PROBLEM_ID + "_b0")
    temp, bfield, divb = load(PROBLEM_ID)
    if not temp0.max() > MIN_T_MAX:
        logger.warning(
            "{0}: max T {1:g} < {2:g}; no Marshak wave".format(
                PROBLEM_ID, temp0.max(), MIN_T_MAX
            )
        )
        analyze_status = False
    diff = np.abs(temp / temp0 - 1.0).max()
    if not diff <= MAX_T_DIFF:
        logger.warning(
            "{0}: T differs from the run without a field by {1:g} > {2:g}".format(
                PROBLEM_ID, diff, MAX_T_DIFF
            )
        )
        analyze_status = False
    bexact = np.zeros_like(bfield)
    bexact[:, 1] = B0
    berr = np.abs(bfield - bexact).max() / B0
    if not berr <= 1.0e-14:
        logger.warning(
            "{0}: B changed by {1:g} relative to B0".format(PROBLEM_ID, berr)
        )
        analyze_status = False
    if not np.abs(divb).max() <= 1.0e-12 * B0:
        logger.warning(
            "{0}: max |div B| {1:g} too large".format(PROBLEM_ID, np.abs(divb).max())
        )
        analyze_status = False
    return analyze_status
