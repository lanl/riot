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

# Regression test: nonlinear (Braginskii) ion thermal conduction conserves energy in a
# uniformly moving fluid. Conduction is Galilean invariant, so the kinetic energy must not
# be conducted: only the ion internal energy (total internal energy less the electron
# internal energy) is.

import logging

import scripts.utils.conduction as conduction

file_id = "ionization/conduction_energy_conservation"
problem_id = "conduction_ion_energy_conservation"
logger = logging.getLogger("riot" + __name__[7:])


def run(**kwargs):
    logger.debug("Runnning test " + __name__)
    conduction.run(
        file_id,
        problem_id,
        2,
        [
            "conduction_analytic/species=ion",
            "conduction_analytic/velocity=2000.0",
            "ionization/electron_thermal_conduction=false",
            "ionization/ion_thermal_conduction=true",
            "ionization/ion_conductivity_model=braginskii",
            "parthenon/time/dt_force=2.0e-7",
        ],
    )


def analyze():
    logger.debug("Analyzing test " + __name__)
    return conduction.check_energy(logger, conduction.last_errors(problem_id))
