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

import logging
import os

import numpy as np
from phdf import phdf
import scripts.utils.riot as riot

file_id = "ionization/conduction_cylindrical_constant"
problem_id = "conduction_cylindrical_constant"
logger = logging.getLogger("riot" + __name__[7:])


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(file_id + ".py")
    error_file = "build/src/" + problem_id + "-errs.dat"
    if os.path.exists(error_file):
        os.remove(error_file)
    riot.mpirun(4, file_id + ".rin", [])


def analyze():
    data = phdf("build/src/" + problem_id + ".out1.final.phdf")
    if data.Coordinates != "UniformCylindrical":
        logger.warning("Skipping " + __name__ + " in a " + data.Coordinates + " build")
        return True

    temperature = data.Get("c.c.bulk.electron_temperature", flatten=False)
    max_temperature_error = np.max(np.abs(temperature - 1.0))
    te_l1, electron_error, total_error = np.loadtxt(
        "build/src/" + problem_id + "-errs.dat",
        usecols=[4, 5, 6],
        ndmin=2,
    )[-1]
    tolerance = 1.0e-13
    errors = np.array([max_temperature_error, te_l1, electron_error, total_error])
    if not np.all(np.isfinite(errors)) or np.max(errors) > tolerance:
        logger.warning(
            "constant cylindrical conduction state changed: "
            f"max dT={max_temperature_error:.15e}, L1={te_l1:.15e}, "
            f"electron dE={electron_error:.15e}, total dE={total_error:.15e}"
        )
        return False
    return True
