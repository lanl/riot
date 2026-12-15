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
# Regression test for a spatially varying resistivity: a field B_y(x) decaying through
# two layers whose power law resistivities differ by a factor of up to 1e6. B_y starts
# as the slowest eigenvector of the discrete operator (with the harmonic mean of the
# cell resistivities on the edges), so the field keeps its shape and decays by exactly
# 1 / (1 + lam dt) per implicit step, and by the RK2 amplification factor per explicit
# step. Checks the final field against these, the solver iterations against the
# contrast, and that div B stays at round-off. Only meaningful in a UniformCartesian
# build; skipped otherwise.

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

# The exact discrete mode comes from the deck, which imports the riot input module
sys.path[:0] = [riot.riot_input_path, riot.singularity_path, "../inputs/mhd"]
from resistive_layers import layer_mode

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
NX = 128
NSTEPS = 20
# (problem_id, contrast, generator arguments, max |B / B_exact - 1|, max iterations).
# Measured errors are 4.2e-9, 4.9e-10, 4.7e-8 and 4.5e-8, and maximum iterations 4, 6,
# 10 and 13 (dt lam_max ~ 5e7 at contrast 1e6).
IMPLICIT_RUNS = [
    ("resistive_layers_1e2", 1.0e2, [], 1.0e-6, 6),
    ("resistive_layers_1e4", 1.0e4, [], 1.0e-6, 8),
    ("resistive_layers_1e6", 1.0e6, [], 1.0e-6, 13),
    ("resistive_layers_1e6_2d", 1.0e6, ["--ny", "16"], 1.0e-6, 16),
]
# The explicit run moves with the gas (which stays at rest) and takes the resistive dt.
# Measured error against the RK2 amplification is 2.6e-7.
EXPLICIT = ("resistive_layers_explicit", 10.0, ["--nx", "64", "--decay", "0.5"], 1.0e-5)


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/resistive_layers.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(
        nranks, "mhd/resistive_layers.rin", ["parthenon/job/problem_id=" + problem_id]
    )


# Run riot
def run(**kwargs):
    for problem_id, contrast, args, _, _ in IMPLICIT_RUNS:
        implicit = ["--implicit", "--fixed_fluid", "--nsteps", str(NSTEPS)]
        run_one(
            problem_id, ["--nx", str(NX), "--contrast", str(contrast)] + implicit + args
        )
    problem_id, contrast, args, _ = EXPLICIT
    run_one(problem_id, ["--contrast", str(contrast)] + args)


def field_error(problem_id, nx, contrast, amplification):
    """Max |B_y - B_exact| / max |B_exact| at the final time, and the data"""
    data = phdf("build/src/" + problem_id + ".out1.final.phdf")
    lam, mode = layer_mode(nx, 1.0, contrast)
    gain = amplification(lam, data.Time)
    by = data.Get("c.c.bulk.bfield", flatten=False)
    # B_y along x in the first row of cells
    x = np.concatenate([data.x[b] for b in range(data.NumBlocks)])
    b = np.concatenate([by[n, 1, 0, 0, :] for n in range(data.NumBlocks)])
    b = b[np.argsort(x)]
    exact = 1.0e-3 * gain * mode
    return np.abs(b - exact).max() / np.abs(exact).max(), data


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    data0 = phdf("build/src/" + IMPLICIT_RUNS[0][0] + ".out1.00000.phdf")
    if data0.Coordinates != "UniformCartesian":
        logger.warning("Skipping " + __name__ + " in a " + data0.Coordinates + " build")
        return True
    analyze_status = True

    for problem_id, contrast, _, max_err, max_iters in IMPLICIT_RUNS:
        hst = riot.history(problem_id)
        divb, iters = hst["max_divB_dx"], hst["resistivity_iterations"]
        ncycles = len(divb) - 1

        # NSTEPS steps of tlim / NSTEPS, and possibly a round-off sized last step (the
        # history times have too few digits to give the steps)
        def backward_euler(lam, tlim):
            dts = np.full(NSTEPS, tlim / NSTEPS)
            if ncycles > NSTEPS:
                dts = np.append(dts, tlim - dts.sum())
            return np.prod(1.0 / (1.0 + lam * dts))

        nan = any(np.isnan(c).any() for c in hst.values())
        if nan or not NSTEPS <= ncycles <= NSTEPS + 1:
            logger.warning("{0}: NaN or {1:d} cycles".format(problem_id, ncycles))
            analyze_status = False
            continue
        err, _ = field_error(problem_id, NX, contrast, backward_euler)
        if not err <= max_err:
            logger.warning(
                "{0}: field error {1:g} > {2:g}".format(problem_id, err, max_err)
            )
            analyze_status = False
        if divb.max() > 1.0e-12:
            logger.warning(
                "{0}: max div B dx too large: {1:g}".format(problem_id, divb.max())
            )
            analyze_status = False
        if iters[1:].max() > max_iters:
            logger.warning(
                "{0}: {1:g} solver iterations > {2:d}".format(
                    problem_id, iters[1:].max(), max_iters
                )
            )
            analyze_status = False

    problem_id, contrast, _, max_err = EXPLICIT
    hst = riot.history(problem_id)
    dts = np.diff(hst["time"])

    def rk2(lam, tlim):
        return np.prod(1.0 - lam * dts + 0.5 * (lam * dts) ** 2)

    if any(np.isnan(c).any() for c in hst.values()):
        logger.warning(problem_id + ": NaN encountered")
        return False
    err, _ = field_error(problem_id, 64, contrast, rk2)
    if not err <= max_err:
        logger.warning(
            "{0}: field error {1:g} > {2:g}".format(problem_id, err, max_err)
        )
        analyze_status = False
    if hst["max_divB_dx"].max() > 1.0e-12:
        logger.warning(
            "{0}: max div B dx too large: {1:g}".format(
                problem_id, hst["max_divB_dx"].max()
            )
        )
        analyze_status = False
    return analyze_status
