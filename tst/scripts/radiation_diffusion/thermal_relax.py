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

# Regression test: radiation_transport/thermal_relax with radiation diffusion, against
# the same references and tolerances.

import logging
import scripts.radiation_transport.thermal_relax as relax

logger = logging.getLogger("riot" + __name__[7:])

file_id = "radiation_diffusion/thermal_relax"

# (name, deck options, riot overrides)
CASES = [
    ("one", ["--nmat", "1"], []),
    ("two_pte", ["--nmat", "2"], []),
    ("two_sep", ["--nmat", "2"], relax.SEPARATE),
]


def problem_id(name):
    return "thermal_relax_diffusion_" + name


# Run riot
def run(**kwargs):
    import scripts.utils.riot as riot

    for name, deck, args in CASES:
        logger.debug(f"Generating input {file_id} {' '.join(deck)}")
        riot.generate(file_id + ".py", deck)
        logger.debug(f"Running {name}")
        args = [f"parthenon/job/problem_id={problem_id(name)}"] + args
        riot.mpirun(1, file_id + ".rin", args)


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    status = True
    print(
        f"  {'case':10s} {'error':>10s} {'bound':>10s} {'energy':>10s} {'T-Teq':>10s} {'spread':>10s}"
    )
    for name, _, _ in CASES:
        out = relax.load(problem_id(name))
        err, drift, end, spread = relax.check(out)
        bound = 0.25 * out["c"] * out["sigma"].sum() * relax.DT
        # The global solve leaves round-off differences between the cells
        ok = err <= bound and drift <= 1e-11 and end <= 1e-6 and spread <= 1e-12
        print(
            f"  {name:10s} {err:10.3e} {bound:10.3e} {drift:10.3e} {end:10.3e} {spread:10.3e} {'' if ok else 'FAIL'}"
        )
        if not ok:
            logger.warning(f"thermal_relax: diffusion {name} exceeds its tolerance")
            status = False
    return status
