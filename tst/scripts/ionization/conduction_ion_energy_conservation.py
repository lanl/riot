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

# Regression test: nonlinear (Braginskii) ion thermal conduction conserves energy in a
# uniformly moving fluid. Conduction is Galilean invariant, so the kinetic energy must not
# enter the conduction solve; a nonlinear (temperature dependent) conductivity makes the
# solve fail to converge if it does.

import logging
import os

import numpy as np
import scripts.utils.riot as riot

file_id = "ionization/conduction_energy_conservation"
problem_id = "conduction_ion_energy_conservation"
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
            "conduction_analytic/species=ion",
            "conduction_analytic/velocity=2000.0",
            "ionization/electron_thermal_conduction=false",
            "ionization/ion_thermal_conduction=true",
            "ionization/ion_conductivity_model=braginskii",
            "parthenon/time/dt_force=2.0e-7",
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
            "ion conduction failed energy conservation: "
            f"electron={electron_error:.15e}, total={total_error:.15e}"
        )
        return False
    return True
