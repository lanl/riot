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

# Regression test: decay of a 3D Fourier mode of the ion temperature by ion thermal
# conduction with a constant conductivity (the electron analytic test with the ions as
# the conducting species), on a mesh with a statically refined region.

import logging

import scripts.utils.conduction as conduction

file_id = "ionization/conduction_analytic"
problem_id = "conduction_ion_analytic"
logger = logging.getLogger("riot" + __name__[7:])

# See conduction_analytic.py for the choice of tolerance.
relative_tolerance = 0.05


def run(**kwargs):
    logger.debug("Runnning test " + __name__)
    conduction.run(
        file_id,
        problem_id,
        8,
        conduction.FOURIER_MODE_3D_ARGUMENTS
        + [
            "parthenon/time/tlim=1.0e-4",
            "parthenon/time/dt_force=1.0e-6",
            "conduction_analytic/species=ion",
            "ionization/electron_thermal_conduction=false",
            "ionization/ion_thermal_conduction=true",
            "ionization/ion_conductivity_model=constant",
            "ionization/ion_conductivity=5.0",
        ],
    )


def analyze():
    logger.debug("Analyzing test " + __name__)
    errors = conduction.last_errors(problem_id)
    accurate = conduction.check_decay(logger, errors, relative_tolerance)
    conserved = conduction.check_energy(logger, errors)
    return accurate and conserved
