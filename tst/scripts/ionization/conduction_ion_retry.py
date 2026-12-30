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

# Regression test of retry substepping for ion conduction. A large Braginskii (strongly
# nonlinear) ion temperature mode is advanced with the Newton iterations capped so that
# full steps fail and are retried as substeps. It is compared with a run at half the
# timestep, which needs no retries, and with one at the full timestep without the cap.
# The substepped run must be accurate, clearly closer to the half-step reference than the
# full-step run (so substeps were taken), and conserve energy. Each substep must start
# from the energy left by the previous one, not from the start of the step (the
# conductively heated energy is not rederived between substeps), or the retries fail or
# heat twice.

import logging

import numpy as np
from phdf import phdf

import scripts.utils.conduction as conduction

file_id = "ionization/conduction_analytic"
problem_id = "conduction_ion_retry"
logger = logging.getLogger("riot" + __name__[7:])
# the substepped run takes some full steps where the reference takes two half steps, so
# the two differ by a fraction of the first-order time error (~3% for full steps)
tolerance = 1.5e-2

arguments = [
    "parthenon/time/tlim=1.0e-2",
    "parthenon/output1/dt=1.0",
    "parthenon/output1/variables=c.c.bulk.temperature",
    "conduction_analytic/species=ion",
    "conduction_analytic/amplitude=0.9",
    "ionization/electron_thermal_conduction=false",
    "ionization/ion_thermal_conduction=true",
    "ionization/ion_conductivity_model=braginskii",
    "ionization/conduction_nonlinear_tolerance=1.0e-10",
]


def run(**kwargs):
    logger.debug("Runnning test " + __name__)
    conduction.run(
        file_id,
        problem_id + "_reference",
        1,
        arguments + ["parthenon/time/dt_force=5.0e-4"],
    )
    conduction.run(
        file_id,
        problem_id + "_full_step",
        1,
        arguments + ["parthenon/time/dt_force=1.0e-3"],
    )
    conduction.run(
        file_id,
        problem_id,
        1,
        arguments
        + [
            "parthenon/time/dt_force=1.0e-3",
            "ionization/conduction_nonlinear_max_iterations=4",
        ],
    )


def temperature(run_id):
    data = phdf("build/src/" + run_id + ".out1.final.phdf")
    return data.Get("c.c.bulk.temperature", flatten=True)


def analyze():
    logger.debug("Analyzing test " + __name__)
    reference = temperature(problem_id + "_reference")
    change = np.max(np.abs(reference - 1.0))
    error = np.max(np.abs(temperature(problem_id) - reference)) / change
    full_step_error = (
        np.max(np.abs(temperature(problem_id + "_full_step") - reference)) / change
    )
    accurate = conduction.within(
        logger, "max |T - T_reference| / max |T_reference - 1|", error, tolerance
    )
    substepped = conduction.within(
        logger, "error / full-step error", error / full_step_error, 0.5
    )
    conserved = conduction.check_energy(logger, conduction.last_errors(problem_id))
    return accurate and substepped and conserved
