# ========================================================================================
#  (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
#  This program was produced under U.S. Government contract 89233218CNA000001 for Los
#  Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
#  for the U.S. Department of Energy/National Nuclear Security Administration. All rights
#  in the program are reserved by Triad National Security, LLC. The Government is granted
#  for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable
#  worldwide license in this material.
# ========================================================================================

import logging
import os

import numpy as np
import scripts.utils.riot as riot

file_id = "ionization/conduction_energy_conservation"
problem_id = "conduction_energy_conservation_jfnk"
logger = logging.getLogger("riot" + __name__[7:])
energy_tol = 1.0e-12


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(file_id + ".py")
    error_file = "build/src/" + problem_id + "-errs.dat"
    if os.path.exists(error_file):
        os.remove(error_file)
    riot.mpirun(
        2,
        file_id + ".rin",
        [
            "parthenon/job/problem_id=" + problem_id,
            "ionization/conduction_linearization=jacobian_free",
            "ionization/conduction_pseudo_transient=true",
            "ionization/linear_solver_params/preconditioner=Diagonal",
        ],
    )


def analyze():
    electron_error, total_error = np.loadtxt(
        "build/src/" + problem_id + "-errs.dat",
        dtype=np.float64,
        usecols=[5, 6],
        ndmin=2,
    )[-1]
    errors = np.array([electron_error, total_error])
    if not np.all(np.isfinite(errors)) or np.max(errors) > energy_tol:
        logger.warning(
            "JFNK conduction failed energy conservation: "
            f"electron={electron_error:.15e}, total={total_error:.15e}"
        )
        return False
    return True
