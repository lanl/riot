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

# Regression test: conduction conserves energy when ionization changes the heat capacity.

import logging

import numpy as np
import scripts.utils.riot as riot

file_id = "ionization/conduction_energy_conservation"
logger = logging.getLogger("riot" + __name__[7:])
energy_tol = 1.0e-12


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(file_id + ".py")
    riot.mpirun(2, file_id + ".rin", [])


def analyze():
    logger.debug("Analyzing test " + __name__)
    electron_error, total_error = np.loadtxt(
        "build/src/conduction_energy_conservation-errs.dat",
        dtype=np.float64,
        usecols=[5, 6],
    ).T
    electron_error = np.atleast_1d(electron_error)[-1]
    total_error = np.atleast_1d(total_error)[-1]

    analyze_status = True
    if electron_error > energy_tol:
        logger.warning(
            "electron energy conservation tolerance exceeded; "
            f"err = {electron_error:23.15e}"
        )
        analyze_status = False
    if total_error > energy_tol:
        logger.warning(
            "total energy conservation tolerance exceeded; "
            f"err = {total_error:23.15e}"
        )
        analyze_status = False
    return analyze_status
